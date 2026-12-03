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
//! The key is stored inside the entry, and a lookup compares it whole, so a hash collision is a miss and never
//! a wrong blob. A digest of the blob is stored beside it and checked on every lookup: the driver does not
//! validate a native blob, so a truncated or corrupted file must be a miss before it reaches the device.
//!
//! The key names the stack's files as they were read when the device opened, and the compiler is loaded only at
//! the first compile. So a blob is stored only while its [`BlobOrigin`] still builds: the process still builds
//! with those files, and each is the one that was read. Otherwise (a file replaced under a running process, as
//! by a package upgrade) the blob is not filed under a key that does not name what built it ([`Put::Withheld`]).

use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use poot_l0_runtime::{CompilerDevice, L0Error};
use poot_npu_artifacts::VpuGraphArtifact;
use poot_target::VendorCompilerId;

use crate::vpu::VpuError;

/// The magic that opens every cache file; a different layout would change it.
const MAGIC: &[u8] = b"poot-vpu-blob-v2\n";

/// The length of the blake3 digest stored between the key and the blob.
const DIGEST_LEN: usize = blake3::OUT_LEN;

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

    /// Whether what builds now is what the origin was made from: `stack`, the files the process builds with now,
    /// are the files read, and each of them is still as it was.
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
/// length, and when its content and its inode last changed.
#[derive(Debug, PartialEq, Eq)]
struct FileStamp {
    device: u64,
    inode: u64,
    length: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl FileStamp {
    fn of(metadata: &fs::Metadata) -> Self {
        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            length: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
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
    /// The files the process builds with cannot be named, as when one was replaced after it was loaded.
    #[error("the files the process builds with cannot be named: {0}")]
    Unnamed(#[source] L0Error),
    /// The process builds with other files than were read.
    #[error("the process builds with {now:?}, and the key was made from {read:?}")]
    OtherFiles {
        /// The files the key was made from.
        read: Vec<PathBuf>,
        /// The files the process builds with now.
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
            "{}.blob",
            &blake3::hash(self.text.as_bytes()).to_hex()[..32]
        )
    }
}

/// A directory of compiled blobs, as one origin reads and writes it.
pub(crate) struct BlobCache {
    dir: PathBuf,
    origin: BlobOrigin,
}

impl BlobCache {
    /// The cache of `origin`'s blobs under `dir`, which is created if absent and must take a new file: a
    /// directory that does not is refused here, before anything is compiled for it.
    pub(crate) fn open(dir: PathBuf, origin: BlobOrigin) -> Result<Self, VpuError> {
        let cache = Self { dir, origin };
        let probe = cache.temporary("probe");
        fs::create_dir_all(&cache.dir)
            .and_then(|()| fs::File::create_new(&probe).map(drop))
            .and_then(|()| fs::remove_file(&probe))
            .map_err(|source| cache.unusable(source))?;
        Ok(cache)
    }

    /// The key of `artifact` compiled under `options` by this cache's origin.
    pub(crate) fn key(&self, artifact: &VpuGraphArtifact, options: &str) -> BlobKey {
        BlobKey::new(artifact, &self.origin, options)
    }

    /// The blob compiled for exactly `key`, if the cache holds one.
    pub(crate) fn get(&self, key: &BlobKey) -> Result<Option<Vec<u8>>, VpuError> {
        let bytes = match fs::read(self.dir.join(key.file_name())) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(self.unusable(error)),
        };
        Ok(decode(key, &bytes).map(<[u8]>::to_vec))
    }

    /// Keep `blob` as the compile of `key`, if the origin still builds: `stack` is the files the process builds
    /// with, asked after the compile that made `blob`.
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
        fs::create_dir_all(&self.dir)?;
        let name = key.file_name();
        let temp = self.temporary(&name);
        let written = (|| {
            let mut file = fs::File::create(&temp)?;
            file.write_all(MAGIC)?;
            file.write_all(&(key.text.len() as u64).to_le_bytes())?;
            file.write_all(key.text.as_bytes())?;
            file.write_all(blake3::hash(blob).as_bytes())?;
            file.write_all(blob)?;
            file.sync_all()?;
            fs::rename(&temp, self.dir.join(name))
        })();
        if written.is_err() {
            // A failed write leaves no half entry behind; the original error is the one reported.
            let _ = fs::remove_file(&temp);
        }
        written
    }

    /// A temporary file of `name` in the directory, unique per call: two devices of one process writing the
    /// same key never share one.
    fn temporary(&self, name: &str) -> PathBuf {
        static FILES: AtomicU64 = AtomicU64::new(0);
        self.dir.join(format!(
            "{name}.{}.{}.tmp",
            std::process::id(),
            FILES.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn unusable(&self, source: io::Error) -> VpuError {
        VpuError::CacheDirectory {
            dir: self.dir.clone(),
            source,
        }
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
    /// and each is as it was. A file renamed over, rewritten or removed, another file in the stack, or a stack
    /// that cannot be named withholds the blob, saying why, and writes nothing.
    ///
    /// Mutations, each red: store without asking `still_builds`; compare the list of files but not each file with
    /// how it was read (the renamed, rewritten and removed files are stored); do not compare the list (the added
    /// file is stored); take a stack that cannot be named for an unchanged one.
    #[test]
    fn a_blob_is_stored_only_while_the_files_its_key_names_are_the_ones_read() {
        let root = std::env::temp_dir().join(format!("poot-blob-withheld-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        let (done, entries, _) = put_after(&root.join("unchanged"), |stack| Ok(stack.to_vec()));
        assert!(matches!(done, Put::Stored), "{done:?}");
        assert_eq!(entries, 1);

        type Change = fn(&Path);
        let changes: [(&str, Change); 3] = [
            ("renamed over", |file| {
                let new = file.with_extension("new");
                fs::write(&new, b"a compiler").unwrap();
                fs::rename(&new, file).unwrap();
            }),
            ("rewritten", |file| {
                let mut file = fs::OpenOptions::new().append(true).open(file).unwrap();
                file.write_all(b"!").unwrap();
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

        let (done, entries, _) = put_after(&root.join("another file"), |stack| {
            Ok([stack, &[stack[0].with_extension("other")]].concat())
        });
        assert!(
            matches!(done, Put::Withheld(OriginChanged::OtherFiles { .. })),
            "{done:?}"
        );
        assert_eq!(entries, 0);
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
