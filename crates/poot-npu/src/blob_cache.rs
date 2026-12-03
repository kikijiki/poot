//! [`BlobCache`]: compiled graphs kept on disk, so a region the vendor compiler already built loads without
//! compiling again.
//!
//! A blob is only valid for the exact region and compiler that produced it, so a cache entry is keyed by the
//! full identity (POOT-ADR-0112 decision 8):
//!
//! - the region: the target part, and the digests of its OpenVINO text and constants (which carry every shape
//!   and dtype). They are what poot emitted, so another build of poot that emits anything else misses.
//! - the compiler's option string.
//! - the [`BlobOrigin`]: the compiler's interface version, the device it builds for (PCI id, revision, tiles),
//!   and the name and content digest of every file of the user-mode stack the device builds with (the driver,
//!   the compiler's loader and the compiler beside it). The interface version alone is kept by a new compiler
//!   build.
//!
//! One input of a compile is not in the key. A driver built with `ENABLE_COMPILATION_FLAGS_OVERRIDE` appends
//! `ZE_INTEL_NPU_COMPILER_EXTRA_BUILD_FLAGS` to every graph's build flags
//! (`umd/level_zero_driver/source/ext/graph.cpp` of `intel/linux-npu-driver` at v1.38.0, retrieved 2026-12-03;
//! external text, used for the variable's name and effect only). Nothing the driver reports says whether it was
//! built so, and poot's libraries read no environment. The pinned release driver is not (a device row holds it).
//!
//! The key is stored inside the entry, and a lookup compares it whole, so a hash collision is a miss and never
//! a wrong blob. A digest of the blob is stored beside it and checked on every lookup: the driver does not
//! validate a native blob, so a truncated or corrupted file must be a miss before it reaches the device. The
//! digest is no defence against a writer, who states it too. So the cache works in a directory that was the
//! running user's alone when it was opened, through the handle it was judged on ([`PrivateDir`]), and loads
//! from it only a file that nobody else can have written, judged as opened.
//!
//! The key names the stack's files as they were read when the device opened, and the compiler is loaded only at
//! the first compile. So a blob is stored only while its [`BlobOrigin`] still builds: the files that compiled it
//! are those, each is as it was read, and the compiler read is the one the process has loaded. Otherwise (a
//! file replaced or renamed under a running process, as by a package upgrade) the blob is not filed under a key
//! that does not name what built it ([`Put::Withheld`]).
//!
//! A new compiler or a poot that emits other IR leaves its predecessor's entries unused, so an entry nothing has
//! loaded or written for [`UNUSED_AFTER`] is removed as a cache opens ([`prune`]). Its modification time records
//! its last use. A cache left alone that long is emptied, and the next start compiles again.

use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use poot_l0_runtime::{CompilerDevice, L0Error};
use poot_npu_artifacts::VpuGraphArtifact;
use poot_runtime_common::{PrivateDir, PrivateDirError, PrivateFile};
use poot_target::VendorCompilerId;

use crate::vpu::VpuError;

/// The magic that opens every cache file; a different layout would change it.
const MAGIC: &[u8] = b"poot-vpu-blob-v2\n";

/// The length of the blake3 digest stored between the key and the blob.
const DIGEST_LEN: usize = blake3::OUT_LEN;

/// The hex digits of a key's digest that name its entry.
const NAME_DIGITS: usize = 32;
/// What follows them in an entry's file name.
const ENTRY_SUFFIX: &str = ".blob";
/// The name the temporary of the write probe is made for.
const PROBE: &str = "probe";
/// What ends a temporary file's name.
const TEMPORARY_SUFFIX: &str = "tmp";

const DAY: Duration = Duration::from_secs(24 * 60 * 60);
/// An entry nothing has loaded or written for this long is removed.
const UNUSED_AFTER: Duration = DAY.saturating_mul(30);
/// How old an entry's record of its last use gets before a hit writes it again.
const USE_RECORDED_AFTER: Duration = DAY;
/// A temporary file untouched this long was left by a process that died: one is written in seconds.
const ABANDONED_AFTER: Duration = Duration::from_secs(60 * 60);

/// What compiles a region, beyond the region and the options: a blob is the work of all of it.
#[derive(Debug)]
pub(crate) struct BlobOrigin {
    /// The origin as a key holds it.
    text: String,
    /// The files digested into `text`, in the order given, each as it stood when it was read.
    files: Vec<(PathBuf, FileStamp)>,
}

impl BlobOrigin {
    /// The origin of what `compiler` builds for `device`, `libraries` being the files that do the building.
    /// Each file is read whole: its name and content are the build's identity, wherever it is installed.
    pub(crate) fn new(
        compiler: VendorCompilerId,
        device: CompilerDevice,
        libraries: &[PathBuf],
    ) -> io::Result<Self> {
        let mut text = format!(
            "{}\ndevice={:#06x} revision={} tiles={}\n",
            compiler.canonical(),
            device.device_id,
            device.revision,
            device.tiles,
        );
        let mut files = Vec::with_capacity(libraries.len());
        for library in libraries {
            let name = library.file_name().unwrap_or_default().to_string_lossy();
            let (stamp, digest) = read_file(library).map_err(|error| {
                io::Error::new(error.kind(), format!("{}: {error}", library.display()))
            })?;
            text.push_str(&format!("library={name} {}\n", digest.to_hex()));
            files.push((library.clone(), stamp));
        }
        Ok(Self { text, files })
    }

    /// Whether what built is what the origin was made from: `stack`, the files the process compiled with, are the
    /// files read, and each of them is still as it was.
    fn still_builds(&self, stack: Result<Vec<PathBuf>, L0Error>) -> Result<(), OriginChanged> {
        let now = stack.map_err(OriginChanged::Unnamed)?;
        if !now.iter().eq(self.files.iter().map(|(path, _)| path)) {
            return Err(OriginChanged::OtherFiles {
                read: self.files.iter().map(|(path, _)| path.clone()).collect(),
                now,
            });
        }
        match self.files.iter().find(|(path, read)| {
            !fs::metadata(path).is_ok_and(|metadata| FileStamp::of(&metadata) == *read)
        }) {
            Some((path, _)) => Err(OriginChanged::Replaced(path.clone())),
            None => Ok(()),
        }
    }
}

/// What a replacement or a rewrite of a file changes: which file is at the path (its device and inode), its
/// length, and when its inode last changed. Every write moves that time, and unlike the modification time no
/// caller can set it back.
#[derive(Debug, PartialEq, Eq)]
struct FileStamp {
    device: u64,
    inode: u64,
    length: u64,
    changed: (i64, i64),
}

impl FileStamp {
    fn of(metadata: &fs::Metadata) -> Self {
        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            length: metadata.len(),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }
}

/// The file at `path` through one handle: how it stood as it was opened, and the digest of what was then read.
fn read_file(path: &Path) -> io::Result<(FileStamp, blake3::Hash)> {
    let file = fs::File::open(path)?;
    let stamp = FileStamp::of(&file.metadata()?);
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(file)?;
    Ok((stamp, hasher.finalize()))
}

/// Why the files that built a blob may not be the files its key names.
#[derive(Debug, thiserror::Error)]
pub(crate) enum OriginChanged {
    /// The files the process compiled with cannot be named, as when one was replaced after it was loaded or the
    /// compiler it has loaded is no longer the file at the compiler's path.
    #[error("the files the process compiled with cannot be named: {0}")]
    Unnamed(#[source] L0Error),
    /// The process compiled with other files than were read.
    #[error("the process compiled with {now:?}, and the key was made from {read:?}")]
    OtherFiles {
        /// The files the key was made from.
        read: Vec<PathBuf>,
        /// The files the process compiled with.
        now: Vec<PathBuf>,
    },
    /// A file is not as it was read: replaced, rewritten or removed.
    #[error("{} is no longer the file the key was made from", .0.display())]
    Replaced(PathBuf),
}

/// What [`BlobCache::put`] did with a compiled blob.
#[derive(Debug)]
#[must_use]
pub(crate) enum Put {
    /// The blob is in the cache.
    Stored,
    /// Nothing was written: what built the blob may not be what its key names.
    Withheld(OriginChanged),
}

/// The identity of a compiled region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlobKey {
    text: String,
}

impl BlobKey {
    /// The identity of compiling `artifact` under `options` by `origin`.
    fn new(artifact: &VpuGraphArtifact, origin: &BlobOrigin, options: &str) -> Self {
        let digest = |bytes: &[u8]| blake3::hash(bytes).to_hex();
        let text = format!(
            "{}\n{}options={options}\nxml={}\nweights={}\n",
            artifact.target().canonical(),
            origin.text,
            digest(artifact.xml()),
            digest(artifact.weights()),
        );
        Self { text }
    }

    fn file_name(&self) -> String {
        format!(
            "{}{ENTRY_SUFFIX}",
            &blake3::hash(self.text.as_bytes()).to_hex()[..NAME_DIGITS]
        )
    }
}

/// A directory of compiled blobs, as one origin reads and writes it.
pub(crate) struct BlobCache {
    /// The directory's path as it was given, which names it in what is said of it.
    path: PathBuf,
    /// The directory itself, as it was opened and judged.
    dir: PrivateDir,
    origin: BlobOrigin,
}

impl BlobCache {
    /// The cache of `origin`'s blobs in the directory at `path`. It holds code the device runs, so it must be
    /// the running user's alone: it is created so if absent, and one that is there is refused otherwise, never
    /// changed ([`PrivateDir::open`]). It must also take a new file: a directory that does not is refused here,
    /// before anything is compiled for it. Entries long unused are removed ([`prune`]).
    pub(crate) fn open(path: PathBuf, origin: BlobOrigin) -> Result<Self, VpuError> {
        let dir = PrivateDir::open(&path).map_err(|source| VpuError::CacheDirectory {
            dir: path.clone(),
            source,
        })?;
        let cache = Self { path, dir, origin };
        cache
            .temporary(PROBE)
            .and_then(|(probe, _)| fs::remove_file(cache.dir.path_of(&probe)))
            .map_err(|source| cache.unusable(source))?;
        prune(&cache.dir, &cache.path, SystemTime::now());
        Ok(cache)
    }

    /// The key of `artifact` compiled under `options` by this cache's origin.
    pub(crate) fn key(&self, artifact: &VpuGraphArtifact, options: &str) -> BlobKey {
        BlobKey::new(artifact, &self.origin, options)
    }

    /// The blob compiled for exactly `key`, if the cache holds one that nobody else can have written
    /// ([`PrivateDir::open_file`]); a hit records the entry's use.
    pub(crate) fn get(&self, key: &BlobKey) -> Result<Option<Vec<u8>>, VpuError> {
        let name = key.file_name();
        let opened = self.dir.open_file(&name);
        let mut file = match opened.map_err(|source| self.unusable(source))? {
            PrivateFile::Open(file) => file,
            PrivateFile::Absent => return Ok(None),
            PrivateFile::Refused(refused) => {
                tracing::warn!(path = ?self.path.join(&name), %refused, "not loading a cached blob");
                return Ok(None);
            }
        };
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|source| self.unusable(source))?;
        let Some(blob) = decode(key, &bytes) else {
            return Ok(None);
        };
        // The blob is whole whether or not its use is recorded; an unrecorded one only ages.
        if let Err(error) = record_use(&file, SystemTime::now()) {
            tracing::warn!(path = ?self.path.join(&name), %error, "could not record the use of a cached blob");
        }
        Ok(Some(blob.to_vec()))
    }

    /// Keep `blob` as the compile of `key`, if the origin still builds: `stack` is the files the process compiled
    /// it with, asked after that compile.
    pub(crate) fn put(
        &self,
        key: &BlobKey,
        blob: &[u8],
        stack: Result<Vec<PathBuf>, L0Error>,
    ) -> Result<Put, VpuError> {
        if let Err(changed) = self.origin.still_builds(stack) {
            return Ok(Put::Withheld(changed));
        }
        self.write(key, blob)
            .map_err(|source| self.unusable(source))?;
        Ok(Put::Stored)
    }

    /// Write the entry whole under a temporary name and rename it into place, so a reader never sees half of one.
    fn write(&self, key: &BlobKey, blob: &[u8]) -> io::Result<()> {
        let name = key.file_name();
        let (temporary, mut file) = self.temporary(&name)?;
        let temporary = self.dir.path_of(&temporary);
        let written = (|| {
            file.write_all(MAGIC)?;
            file.write_all(&(key.text.len() as u64).to_le_bytes())?;
            file.write_all(key.text.as_bytes())?;
            file.write_all(blake3::hash(blob).as_bytes())?;
            file.write_all(blob)?;
            file.sync_all()?;
            fs::rename(&temporary, self.dir.path_of(&name))
        })();
        if written.is_err() {
            // A failed write leaves no half entry behind; the original error is the one reported.
            let _ = fs::remove_file(&temporary);
        }
        written
    }

    /// A new temporary file for `name` in the directory, and its own name. No other writer has it: two devices of
    /// one process writing the same key never share one, and a name already taken, as by a killed process that
    /// had this one's id, is passed over.
    fn temporary(&self, name: &str) -> io::Result<(String, fs::File)> {
        static FILES: AtomicU64 = AtomicU64::new(0);
        loop {
            let temporary = format!(
                "{name}.{}.{}.{TEMPORARY_SUFFIX}",
                std::process::id(),
                FILES.fetch_add(1, Ordering::Relaxed)
            );
            match self.dir.create_file(&temporary) {
                Ok(file) => return Ok((temporary, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    fn unusable(&self, source: io::Error) -> VpuError {
        VpuError::CacheDirectory {
            dir: self.path.clone(),
            source: PrivateDirError::Io(source),
        }
    }
}

/// How long before `now` `then` was; nothing where it is later.
fn age(now: SystemTime, then: SystemTime) -> Duration {
    now.duration_since(then).unwrap_or_default()
}

/// Record that the entry in `file` is used `now`, as its modification time, once the record is
/// [`USE_RECORDED_AFTER`] old.
fn record_use(file: &fs::File, now: SystemTime) -> io::Result<()> {
    if age(now, file.metadata()?.modified()?) >= USE_RECORDED_AFTER {
        file.set_modified(now)?;
    }
    Ok(())
}

/// Whether `name` is an entry's file name.
fn is_entry(name: &str) -> bool {
    name.strip_suffix(ENTRY_SUFFIX).is_some_and(|digest| {
        digest.len() == NAME_DIGITS
            && digest
                .bytes()
                .all(|digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f'))
    })
}

/// Whether `name` is a temporary file's name ([`BlobCache::temporary`]).
fn is_temporary(name: &str) -> bool {
    let number = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    let mut parts = name.rsplitn(4, '.');
    parts.next() == Some(TEMPORARY_SUFFIX)
        && parts.next().is_some_and(number)
        && parts.next().is_some_and(number)
        && parts
            .next()
            .is_some_and(|made_for| made_for == PROBE || is_entry(made_for))
}

/// Remove from the cache directory `dir`, at `path`, the entries nothing has loaded or written for
/// [`UNUSED_AFTER`] before `now`, and the temporaries dead processes left, [`ABANDONED_AFTER`] their last write.
/// Each file is aged by its own record alone, so a start after a longer pause than that finds its entries gone
/// and compiles again. Only regular files under the names the cache gives are touched.
///
/// A removal that fails is logged and otherwise ignored: an entry that stays costs only its space.
fn prune(dir: &PrivateDir, path: &Path, now: SystemTime) {
    let listed = match dir.entries() {
        Ok(listed) => listed,
        Err(error) => {
            tracing::warn!(?path, %error, "cannot list the blob cache to prune it");
            return;
        }
    };
    let mut removed = 0usize;
    for file in listed.flatten() {
        let name = file.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let kept_for = if is_entry(name) {
            UNUSED_AFTER
        } else if is_temporary(name) {
            ABANDONED_AFTER
        } else {
            continue;
        };
        // `DirEntry::metadata` does not follow a symlink.
        let stale = file
            .metadata()
            .ok()
            .filter(fs::Metadata::is_file)
            .and_then(|metadata| metadata.modified().ok())
            .is_some_and(|written| age(now, written) >= kept_for);
        if !stale {
            continue;
        }
        match fs::remove_file(file.path()) {
            Ok(()) => removed += 1,
            // Another process pruned it.
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(path = ?path.join(name), %error, "cannot remove a stale blob cache file");
            }
        }
    }
    if removed > 0 {
        tracing::info!(?path, removed, "pruned the blob cache");
    }
}

/// The blob inside a cache file, when the file is whole, its stored key is `key` and the blob matches its digest.
fn decode<'a>(key: &BlobKey, bytes: &'a [u8]) -> Option<&'a [u8]> {
    let rest = bytes.strip_prefix(MAGIC)?;
    let (len, rest) = rest.split_first_chunk::<8>()?;
    let len = usize::try_from(u64::from_le_bytes(*len)).ok()?;
    let stored = rest.get(..len)?;
    if stored != key.text.as_bytes() {
        return None;
    }
    let (digest, blob) = rest[len..].split_first_chunk::<DIGEST_LEN>()?;
    (blake3::hash(blob).as_bytes() == digest).then_some(blob)
}

#[cfg(test)]
mod tests {
    use poot_npu_artifacts::{VpuBinding, VpuLayer};
    use poot_target::{BufferStorage, VpuTargetId};

    use super::*;

    const COMPILER: VendorCompilerId = VendorCompilerId { major: 8, minor: 3 };
    const DEVICE: CompilerDevice = CompilerDevice {
        device_id: 0x643e,
        revision: 4,
        tiles: 6,
    };

    fn artifact(xml: &str, weights: &[u8]) -> VpuGraphArtifact {
        VpuGraphArtifact::new(
            VpuTargetId::Npu4,
            xml.as_bytes().to_vec(),
            weights.to_vec(),
            vec![VpuBinding::new("a", BufferStorage::f16(), vec![4])],
            vec![VpuBinding::new("v1", BufferStorage::f16(), vec![4])],
            vec![VpuLayer::new("v1", 1)],
        )
        .unwrap()
    }

    fn origin() -> BlobOrigin {
        BlobOrigin::new(COMPILER, DEVICE, &[]).unwrap()
    }

    fn cache_in(dir: &Path) -> BlobCache {
        BlobCache::open(dir.to_owned(), origin()).unwrap()
    }

    /// A put while the process still builds with the files of [`origin`], which has none.
    fn put(cache: &BlobCache, key: &BlobKey, blob: &[u8]) -> Result<Put, VpuError> {
        cache.put(key, blob, Ok(Vec::new()))
    }

    fn key() -> BlobKey {
        BlobKey::new(&artifact("<net/>", &[]), &origin(), "")
    }

    /// Every input of a blob is in its key: the region's IR and constants, the option string, the compiler's
    /// interface version, the device it builds for, and the name and content of each file of the user-mode
    /// stack. A stack installed elsewhere is the same origin.
    ///
    /// Mutations, each red: leave `compiler`, `device` or a `library=` line out of `BlobOrigin::new`; digest a
    /// library's path instead of its contents (the moved stack misses, the rebuilt one hits).
    #[test]
    fn the_blob_key_covers_the_region_the_options_the_device_and_the_compiler_build() {
        let root = std::env::temp_dir().join(format!("poot-blob-origin-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let library = |dir: &str, name: &str, content: &[u8]| {
            let dir = root.join(dir);
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join(name);
            fs::write(&path, content).unwrap();
            path
        };
        let stack = [library("a", "libcompiler.so", b"build one")];
        let origin =
            |compiler, device, stack: &[PathBuf]| BlobOrigin::new(compiler, device, stack).unwrap();
        let key = |artifact: &VpuGraphArtifact, origin: &BlobOrigin, options: &str| {
            BlobKey::new(artifact, origin, options)
        };
        let region = artifact("<net/>", &[1]);
        let built = origin(COMPILER, DEVICE, &stack);
        let base = key(&region, &built, "--opts");

        let moved = [library("b", "libcompiler.so", b"build one")];
        assert_eq!(
            base,
            key(&region, &origin(COMPILER, DEVICE, &moved), "--opts")
        );

        for other in [artifact("<net />", &[1]), artifact("<net/>", &[2])] {
            assert_ne!(base, key(&other, &built, "--opts"));
        }
        assert_ne!(base, key(&region, &built, "--other"));

        let rebuilt = [library("c", "libcompiler.so", b"build two")];
        let renamed = [library("d", "libcompiler.so.2", b"build one")];
        let grown = [stack[0].clone(), library("a", "libdriver.so", b"a driver")];
        for (what, other) in [
            (
                "the compiler's interface version",
                origin(VendorCompilerId { major: 8, minor: 4 }, DEVICE, &stack),
            ),
            (
                "the device",
                origin(
                    COMPILER,
                    CompilerDevice {
                        device_id: 0xb03e,
                        ..DEVICE
                    },
                    &stack,
                ),
            ),
            (
                "the revision",
                origin(
                    COMPILER,
                    CompilerDevice {
                        revision: 5,
                        ..DEVICE
                    },
                    &stack,
                ),
            ),
            (
                "the tiles",
                origin(COMPILER, CompilerDevice { tiles: 5, ..DEVICE }, &stack),
            ),
            ("a rebuilt library", origin(COMPILER, DEVICE, &rebuilt)),
            ("a renamed library", origin(COMPILER, DEVICE, &renamed)),
            ("another library", origin(COMPILER, DEVICE, &grown)),
        ] {
            assert_ne!(base, key(&region, &other, "--opts"), "{what}");
        }

        let gone = [root.join("a").join("not there")];
        let error = BlobOrigin::new(COMPILER, DEVICE, &gone).unwrap_err();
        assert!(error.to_string().contains("not there"), "{error}");
        let _ = fs::remove_dir_all(&root);
    }

    fn files(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// A cache under `dir` of the origin of a two-file stack there; `change` is made to the files and says what
    /// the process then builds with. Returns what a put does, how many entries the cache holds, and the stack.
    fn put_after(
        dir: &Path,
        change: impl FnOnce(&[PathBuf]) -> Result<Vec<PathBuf>, L0Error>,
    ) -> (Put, usize, [PathBuf; 2]) {
        fs::create_dir_all(dir).unwrap();
        let stack = [dir.join("compiler"), dir.join("driver")];
        fs::write(&stack[0], b"a compiler").unwrap();
        fs::write(&stack[1], b"a driver").unwrap();
        let origin = BlobOrigin::new(COMPILER, DEVICE, &stack).unwrap();
        let cache = BlobCache::open(dir.join("cache"), origin).unwrap();
        let done = cache.put(&key(), b"a blob", change(&stack)).unwrap();
        (done, files(&dir.join("cache")).len(), stack)
    }

    /// A blob is stored only while its origin still builds: the process builds with the files that were read,
    /// and each is as it was. A file renamed over, grown, rewritten in place at its length with its modification
    /// time put back, or removed, another file in the stack, a file of the same name and content elsewhere in
    /// it, or a stack that cannot be named withholds the blob, saying why, and writes nothing.
    ///
    /// Mutations, each red: store without asking `still_builds`; compare the list of files but not each file with
    /// how it was read (the renamed, grown, rewritten and removed files are stored); stamp a file without the
    /// time its inode changed (the rewritten file is stored); do not compare the list (the added file and the
    /// one elsewhere are stored); compare the list's file names alone (the one elsewhere is stored); take a stack
    /// that cannot be named for an unchanged one.
    #[test]
    fn a_blob_is_stored_only_while_the_files_its_key_names_are_the_ones_read() {
        let root = std::env::temp_dir().join(format!("poot-blob-withheld-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        let (done, entries, _) = put_after(&root.join("unchanged"), |stack| Ok(stack.to_vec()));
        assert!(matches!(done, Put::Stored), "{done:?}");
        assert_eq!(entries, 1);

        type Change = fn(&Path);
        let changes: [(&str, Change); 4] = [
            ("renamed over", |file| {
                let new = file.with_extension("new");
                fs::write(&new, b"a compiler").unwrap();
                fs::rename(&new, file).unwrap();
            }),
            ("grown", |file| {
                let mut file = fs::OpenOptions::new().append(true).open(file).unwrap();
                file.write_all(b"!").unwrap();
            }),
            ("rewritten", |file| {
                let read = fs::metadata(file).unwrap();
                // A coarse file system stamps two changes within one of its ticks alike.
                std::thread::sleep(Duration::from_millis(20));
                fs::write(file, b"A COMPILER").unwrap();
                aged_to(file, read.modified().unwrap());
                let now = fs::metadata(file).unwrap();
                assert_eq!(
                    (now.ino(), now.len(), now.modified().unwrap()),
                    (read.ino(), read.len(), read.modified().unwrap()),
                    "only the contents and the inode's change time moved"
                );
            }),
            ("removed", |file| fs::remove_file(file).unwrap()),
        ];
        for (case, change) in changes {
            let (done, entries, stack) = put_after(&root.join(case), |stack| {
                change(&stack[0]);
                Ok(stack.to_vec())
            });
            assert!(
                matches!(&done, Put::Withheld(OriginChanged::Replaced(path)) if *path == stack[0]),
                "{case}: {done:?}"
            );
            assert_eq!(entries, 0, "{case}");
        }

        type Elsewhere = fn(&[PathBuf]) -> Vec<PathBuf>;
        let others: [(&str, Elsewhere); 2] = [
            ("another file", |stack| {
                [stack, &[stack[0].with_extension("other")]].concat()
            }),
            // A link or a loader that leads elsewhere: the files read are untouched.
            ("a file elsewhere", |stack| {
                let elsewhere = stack[0].with_file_name("elsewhere");
                fs::create_dir_all(&elsewhere).unwrap();
                let compiler = elsewhere.join(stack[0].file_name().unwrap());
                fs::copy(&stack[0], &compiler).unwrap();
                vec![compiler, stack[1].clone()]
            }),
        ];
        for (case, other) in others {
            let (done, entries, _) = put_after(&root.join(case), |stack| Ok(other(stack)));
            assert!(
                matches!(done, Put::Withheld(OriginChanged::OtherFiles { .. })),
                "{case}: {done:?}"
            );
            assert_eq!(entries, 0, "{case}");
        }
        let (done, entries, _) = put_after(&root.join("unnamed"), |stack| {
            Err(L0Error::StackReplaced {
                path: stack[1].clone(),
            })
        });
        assert!(
            matches!(done, Put::Withheld(OriginChanged::Unnamed(_))),
            "{done:?}"
        );
        assert_eq!(entries, 0);
        let _ = fs::remove_dir_all(&root);
    }

    /// A directory that cannot take a new file is refused as the cache opens, by its path: one that cannot be
    /// created (a file is in the way) and one without write permission. One that can is created and left empty.
    ///
    /// Mutation: open without the write probe; the refused directories are accepted.
    #[test]
    fn a_directory_that_takes_no_file_is_refused_by_its_path() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("poot-blob-refused-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let file = root.join("file");
        fs::write(&file, b"").unwrap();
        let read_only = root.join("read-only");
        fs::create_dir(&read_only).unwrap();
        fs::set_permissions(&read_only, fs::Permissions::from_mode(0o500)).unwrap();
        for dir in [file.join("cache"), read_only.clone()] {
            let Err(refused) = BlobCache::open(dir.clone(), origin()).map(drop) else {
                panic!("{} was accepted", dir.display());
            };
            assert!(
                matches!(&refused, VpuError::CacheDirectory { dir: named, .. } if *named == dir),
                "{refused}"
            );
            assert!(
                refused.to_string().contains(dir.to_str().unwrap()),
                "{refused}"
            );
        }
        let fresh = root.join("new").join("cache");
        drop(cache_in(&fresh));
        assert_eq!(files(&fresh), [""; 0]);
        fs::set_permissions(&read_only, fs::Permissions::from_mode(0o700)).unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    /// The cache's directory is its user's alone, as the kernel cache's are: one that is absent is created
    /// `0700`, under parents that are created too. One that others can use (read is enough), a symlink to a
    /// private one (with a trailing slash too) and another user's are refused by path, and left as they were:
    /// what others could write there is not run, and the operator's directory is not changed for them.
    ///
    /// Mutations, each red: create the directory with `create_dir_all`; take a directory others can use, or
    /// tighten it; look through a symlink (`metadata` for `symlink_metadata`, or the path with its trailing
    /// slash); do not compare the owner.
    #[test]
    fn a_directory_that_is_not_its_users_alone_is_refused_by_its_path() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("poot-blob-private-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let mode = |dir: &Path| fs::metadata(dir).unwrap().permissions().mode() & 0o7777;
        let created = root.join("new").join("cache");
        drop(cache_in(&created));
        assert_eq!(mode(&created), 0o700);
        drop(cache_in(&created));

        let private = root.join("private");
        drop(cache_in(&private));
        let link = root.join("link");
        std::os::unix::fs::symlink(&private, &link).unwrap();
        let mut refused = vec![link.clone(), link.join(""), PathBuf::from("/")];
        for shared in [0o755, 0o750, 0o701, 0o777] {
            let dir = root.join(format!("{shared:o}"));
            fs::create_dir(&dir).unwrap();
            fs::set_permissions(&dir, fs::Permissions::from_mode(shared)).unwrap();
            refused.push(dir);
        }
        for dir in refused {
            let before = mode(&dir);
            let Err(error) = BlobCache::open(dir.clone(), origin()).map(drop) else {
                panic!("{} was accepted", dir.display());
            };
            let VpuError::CacheDirectory { dir: named, source } = &error else {
                panic!("{error}");
            };
            assert_eq!(*named, dir);
            assert_eq!(
                matches!(source, PrivateDirError::OtherOwner { .. }),
                dir == Path::new("/"),
                "{error}"
            );
            assert_eq!(mode(&dir), before, "{} is left as it was", dir.display());
        }
        let _ = fs::remove_dir_all(&root);
    }

    /// The file at `path`, created if absent, last modified at `time`.
    fn aged_to(path: &Path, time: SystemTime) {
        fs::File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .unwrap()
            .set_modified(time)
            .unwrap();
    }

    /// The file at `path`, created if absent, last modified `ago`.
    fn aged(path: &Path, ago: Duration) {
        aged_to(path, SystemTime::now() - ago);
    }

    /// An entry nothing has loaded or written for thirty days is removed as the cache next opens, and a temporary
    /// file a dead process left is removed once it is an hour old. A younger entry, a young temporary, and every
    /// file the cache does not name stay.
    ///
    /// Mutations, each red: open without pruning; remove every old file, or every old `.tmp`.
    #[test]
    fn opening_a_cache_removes_unused_entries_and_abandoned_temporaries() {
        let dir = std::env::temp_dir().join(format!("poot-blob-pruned-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        drop(cache_in(&dir));
        let entry = |digit: &str| format!("{}.blob", digit.repeat(32));
        let (used, recent, unused) = (entry("a"), entry("b"), entry("c"));
        let abandoned = [format!("{used}.41.0.tmp"), "probe.41.7.tmp".to_owned()];
        let young = format!("{used}.42.0.tmp");
        let foreign = [
            "notes.blob".to_owned(),
            "weights.1.2.tmp".to_owned(),
            format!("{}.blob", "A".repeat(32)),
        ];
        aged(&dir.join(&used), Duration::ZERO);
        aged(&dir.join(&recent), 29 * DAY);
        aged(&dir.join(&unused), 31 * DAY);
        for name in &abandoned {
            aged(&dir.join(name), Duration::from_secs(61 * 60));
        }
        aged(&dir.join(&young), Duration::from_secs(59 * 60));
        for name in &foreign {
            aged(&dir.join(name), 400 * DAY);
        }
        drop(cache_in(&dir));
        let mut kept = [vec![used, recent, young], foreign.to_vec()].concat();
        kept.sort();
        assert_eq!(files(&dir), kept);
        let _ = fs::remove_dir_all(&dir);
    }

    /// An entry's age is its own, counted from now, whatever the others' are: a cache left alone past thirty days
    /// is emptied by the next open, and that start compiles again. A file dated ahead of the clock is not old, and
    /// makes no other file old.
    ///
    /// Mutations, each red: count age from the newest entry's last use (the idle cache keeps entries); take a
    /// time ahead of the clock for an old one.
    #[test]
    fn an_entry_ages_from_now_so_a_long_pause_empties_the_cache() {
        let dir = std::env::temp_dir().join(format!("poot-blob-idle-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        drop(cache_in(&dir));
        let entry = |digit: &str| format!("{}.blob", digit.repeat(32));
        aged(&dir.join(entry("a")), 365 * DAY);
        aged(&dir.join(entry("b")), 380 * DAY);
        drop(cache_in(&dir));
        assert_eq!(files(&dir), [""; 0]);

        let (ahead, fresh, old) = (entry("c"), entry("d"), entry("e"));
        aged_to(&dir.join(&ahead), SystemTime::now() + 365 * DAY);
        aged(&dir.join(&fresh), Duration::ZERO);
        aged(&dir.join(&old), 31 * DAY);
        drop(cache_in(&dir));
        assert_eq!(files(&dir), [ahead, fresh]);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Pruning touches regular files alone: a symlink or a directory under an entry's or a temporary's name stays,
    /// however old, and nothing a symlink leads to is touched. The clock is asked forty days ahead, so that all
    /// that is here is old.
    ///
    /// Mutation: prune whatever has a name of the cache's, without asking whether it is a regular file.
    #[test]
    fn pruning_touches_regular_files_alone() {
        let root = std::env::temp_dir().join(format!("poot-blob-kinds-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("cache");
        let cache = cache_in(&dir);
        let entry = |digit: &str| format!("{}.blob", digit.repeat(32));
        let target = root.join("target");
        fs::write(&target, b"elsewhere").unwrap();
        let links = [entry("a"), format!("{}.7.0.tmp", entry("a"))];
        for link in &links {
            std::os::unix::fs::symlink(&target, dir.join(link)).unwrap();
        }
        let directory = entry("b");
        fs::create_dir(dir.join(&directory)).unwrap();
        aged(&dir.join(entry("c")), Duration::ZERO);
        prune(&cache.dir, &dir, SystemTime::now() + 40 * DAY);
        let mut kept = [links.to_vec(), vec![directory]].concat();
        kept.sort();
        assert_eq!(files(&dir), kept);
        assert_eq!(fs::read(&target).unwrap(), b"elsewhere");
        let _ = fs::remove_dir_all(&root);
    }

    /// A hit records the use: an entry a lookup returned is as recent as one just written, once its record is a
    /// day old. A younger record is left, as is the record of an entry that is not the key's blob.
    ///
    /// Mutations, each red: record no use; record one on every hit; record one for a miss.
    #[test]
    fn a_hit_records_the_entrys_use() {
        let dir = std::env::temp_dir().join(format!("poot-blob-used-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = cache_in(&dir);
        let key = key();
        assert!(matches!(put(&cache, &key, b"blob").unwrap(), Put::Stored));
        let path = dir.join(key.file_name());
        let age = || {
            SystemTime::now()
                .duration_since(fs::metadata(&path).unwrap().modified().unwrap())
                .unwrap_or_default()
        };
        aged(&path, 20 * DAY);
        assert!(cache.get(&key).unwrap().is_some());
        assert!(age() < DAY, "{:?}", age());
        aged(&path, DAY / 2);
        assert!(cache.get(&key).unwrap().is_some());
        assert!(age() >= DAY / 2, "{:?}", age());
        fs::write(&path, b"not an entry").unwrap();
        aged(&path, 20 * DAY);
        assert_eq!(cache.get(&key).unwrap(), None);
        assert!(age() >= 20 * DAY, "{:?}", age());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A temporary file left by a killed process under this process's id does not refuse the directory, and a
    /// put does not write into one.
    ///
    /// Mutations, each red: give up on the first temporary name that is taken; open a temporary that exists.
    #[test]
    fn temporaries_left_under_this_process_id_are_passed_over() {
        let dir = std::env::temp_dir().join(format!("poot-blob-leftover-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        drop(cache_in(&dir));
        let key = key();
        let left: Vec<_> = (0..64)
            .flat_map(|n| {
                ["probe".to_owned(), key.file_name()]
                    .map(|name| format!("{name}.{}.{n}.tmp", std::process::id()))
            })
            .collect();
        for name in &left {
            fs::write(dir.join(name), b"left").unwrap();
        }
        let cache = cache_in(&dir);
        assert!(matches!(put(&cache, &key, b"blob").unwrap(), Put::Stored));
        for name in &left {
            assert_eq!(fs::read(dir.join(name)).unwrap(), b"left", "{name}");
        }
        assert_eq!(files(&dir).len(), left.len() + 1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The cache works in the directory it opened and judged, not in whatever is at its path since: with that
    /// directory renamed away and another put in its place, one others can write and that holds a whole entry
    /// under the key's name, a lookup returns the cache's own blob, a put replaces that one, and the directory at
    /// the path is neither read nor written.
    ///
    /// Mutation: open or write entries by the configured path.
    #[test]
    fn a_directory_swapped_in_after_the_open_is_neither_read_nor_written() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("poot-blob-swapped-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (at, moved, planted) = (root.join("cache"), root.join("moved"), root.join("planted"));
        let cache = cache_in(&at);
        let key = key();
        assert!(matches!(put(&cache, &key, b"own").unwrap(), Put::Stored));
        assert!(matches!(
            put(&cache_in(&planted), &key, b"planted").unwrap(),
            Put::Stored
        ));
        fs::set_permissions(&planted, fs::Permissions::from_mode(0o777)).unwrap();
        fs::rename(&at, &moved).unwrap();
        fs::rename(&planted, &at).unwrap();
        let there = fs::read(at.join(key.file_name())).unwrap();

        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&b"own"[..]));
        assert!(matches!(put(&cache, &key, b"again").unwrap(), Put::Stored));
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&b"again"[..]));
        fs::remove_file(moved.join(key.file_name())).unwrap();
        assert_eq!(cache.get(&key).unwrap(), None);
        assert_eq!(files(&at), [key.file_name()]);
        assert_eq!(fs::read(at.join(key.file_name())).unwrap(), there);
        let _ = fs::remove_dir_all(&root);
    }

    /// A directory removed after the open takes no entry: a put fails naming the directory, nothing is made at
    /// its path, and a lookup finds nothing.
    ///
    /// Mutation: make the directory again for a put (`create_dir_all` of the configured path, writing there).
    #[test]
    fn a_directory_removed_after_the_open_takes_no_entry() {
        let dir = std::env::temp_dir().join(format!("poot-blob-removed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = cache_in(&dir);
        let key = key();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(cache.get(&key).unwrap(), None);
        let refused = put(&cache, &key, b"blob").unwrap_err();
        assert!(
            matches!(&refused, VpuError::CacheDirectory { dir: named, .. } if *named == dir),
            "{refused}"
        );
        assert!(!dir.exists());
    }

    /// An entry is loaded only if it is a regular file of the user's that nobody else can write, judged as it is
    /// opened: one the group or others can write, a symlink to a whole entry and a directory under its name are
    /// misses, however right their bytes. A put replaces the first two. One others can only read is loaded.
    ///
    /// Mutations, each red: load an entry without judging the opened file; follow a symlink to it.
    #[test]
    fn an_entry_others_could_have_written_is_not_loaded() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("poot-blob-entry-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("cache");
        let cache = cache_in(&dir);
        let key = key();
        let path = dir.join(key.file_name());
        let whole = || assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&b"blob"[..]));
        let stored = || assert!(matches!(put(&cache, &key, b"blob").unwrap(), Put::Stored));
        stored();
        let mode = |mode| fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        for writable in [0o620, 0o602, 0o666] {
            mode(writable);
            assert_eq!(cache.get(&key).unwrap(), None, "{writable:o}");
            stored();
            whole();
        }
        mode(0o644);
        whole();

        let elsewhere = root.join("elsewhere");
        fs::rename(&path, &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &path).unwrap();
        assert_eq!(cache.get(&key).unwrap(), None, "a symlink");
        let target = fs::read(&elsewhere).unwrap();
        stored();
        whole();
        assert!(fs::symlink_metadata(&path).unwrap().is_file());
        assert_eq!(fs::read(&elsewhere).unwrap(), target);

        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert_eq!(cache.get(&key).unwrap(), None, "a directory");
        let _ = fs::remove_dir_all(&root);
    }

    /// A failed write leaves no temporary file behind and reports the failure: here the entry's final name is
    /// taken by a directory, so the rename fails after the data was written.
    ///
    /// Mutation: drop the `remove_file` of the temporary in `put`; the `.tmp` stays in the directory.
    #[test]
    fn a_failed_put_removes_its_temporary_file() {
        let dir = std::env::temp_dir().join(format!("poot-blob-put-fail-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = cache_in(&dir);
        let key = key();
        fs::create_dir_all(dir.join(key.file_name())).unwrap();
        assert!(put(&cache, &key, b"blob").is_err());
        assert_eq!(
            files(&dir),
            [key.file_name()],
            "only the blocking directory remains"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// Concurrent writers of one key never share a temporary file: eight threads put different whole payloads
    /// under the same key and every put succeeds; the cache then holds exactly one entry, and it is one writer's
    /// payload whole, never a mixture.
    ///
    /// Mutation: make the temporary name constant in `put`; writers truncate each other's file or rename a
    /// file another writer already moved, and a put fails or the entry is mixed.
    #[test]
    fn concurrent_puts_of_one_key_leave_one_whole_entry() {
        let dir = std::env::temp_dir().join(format!("poot-blob-put-ok-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = cache_in(&dir);
        let key = key();
        std::thread::scope(|scope| {
            for writer in 0..8u8 {
                let (cache, key) = (&cache, &key);
                scope.spawn(move || {
                    for _ in 0..25 {
                        let done = put(cache, key, &vec![writer; 1 << 20]).expect("a put succeeds");
                        assert!(matches!(done, Put::Stored), "{done:?}");
                    }
                });
            }
        });
        assert_eq!(files(&dir), [key.file_name()]);
        let blob = cache.get(&key).unwrap().expect("the entry is whole");
        assert_eq!(blob.len(), 1 << 20);
        assert!(
            blob.iter().all(|&b| b == blob[0]),
            "one writer's payload, not a mixture"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A flipped byte in the blob, or a file cut short, is a miss: the driver does not validate a native blob.
    ///
    /// Mutation: return the blob without comparing its digest in `decode`; the corrupted entry is returned.
    #[test]
    fn a_corrupted_or_truncated_blob_is_a_miss() {
        let dir = std::env::temp_dir().join(format!("poot-blob-corrupt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = cache_in(&dir);
        let key = key();
        assert!(matches!(
            put(&cache, &key, b"a whole blob").unwrap(),
            Put::Stored
        ));
        assert_eq!(
            cache.get(&key).unwrap().as_deref(),
            Some(&b"a whole blob"[..])
        );
        let path = dir.join(key.file_name());
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(cache.get(&key).unwrap(), None, "a flipped byte is a miss");
        bytes.truncate(bytes.len() - 6);
        fs::write(&path, &bytes).unwrap();
        assert_eq!(cache.get(&key).unwrap(), None, "a truncated blob is a miss");
        let _ = fs::remove_dir_all(&dir);
    }
}
