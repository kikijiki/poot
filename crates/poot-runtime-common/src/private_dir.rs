//! [`PrivateDir`]: a directory of the running user's alone, held open. Both caches of device code (the kernel
//! cache and the Intel NPU's blob cache) require such a directory and work through the held handle, since what
//! another user could write there would be run.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The permission bits by which others than a directory's owner can use it.
const OTHERS: u32 = 0o077;
/// The permission bits by which others than a file's owner can write it.
const OTHERS_WRITE: u32 = 0o022;
/// What ends a temporary file's name ([`PrivateDir::create_temporary`]).
const TEMPORARY_SUFFIX: &str = "tmp";

/// Why a directory is not the running user's alone.
#[derive(Debug, thiserror::Error)]
pub enum PrivateDirError {
    /// It, or a parent of it, cannot be created or opened, or the filesystem failed within it.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// The path is not a directory itself: a file, or a symlink, wherever it leads.
    #[error("{} is not a real directory", .0.display())]
    NotADirectory(PathBuf),
    /// Another user owns it.
    #[error("{} is owned by user {owner}, not by user {user}", path.display())]
    OtherOwner {
        /// The directory.
        path: PathBuf,
        /// The user id that owns it.
        owner: u32,
        /// The user id asked about.
        user: u32,
    },
    /// Its permissions let others than its owner use it. This one the owner can mend.
    #[error("others than its owner can use {} (mode {mode:04o}, not 0700)", path.display())]
    Shared {
        /// The directory.
        path: PathBuf,
        /// Its permission bits.
        mode: u32,
    },
}

/// Why a file of a [`PrivateDir`] is not one to read: someone else may have written what is in it.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum FileRefusal {
    /// A symlink, a directory or another thing than a regular file has its name.
    #[error("it is not a regular file")]
    NotAFile,
    /// The user may not read it.
    #[error("this user may not read it")]
    Unreadable,
    /// Another user owns it.
    #[error("it is owned by user {owner}, not by user {user}")]
    OtherOwner {
        /// The user id that owns it.
        owner: u32,
        /// The user id of the directory.
        user: u32,
    },
    /// Its permissions let others than its owner write it.
    #[error("others than its owner can write it (mode {mode:04o})")]
    WritableByOthers {
        /// Its permission bits.
        mode: u32,
    },
}

/// What [`PrivateDir::open_file`] found under a name.
#[derive(Debug)]
pub enum PrivateFile {
    /// Nothing has the name.
    Absent,
    /// What has the name is not to be read.
    Refused(FileRefusal),
    /// A regular file of the user's that nobody else can write, open for reading.
    Open(File),
}

/// A directory only the running user can use, held open. [`PrivateDir::open`] judges the directory its handle
/// holds, and every name is looked up through that handle: nothing that comes to be at the path afterwards is
/// read or written. A directory removed after it was opened holds nothing and takes nothing, and is not made
/// again.
///
/// A name given to a method is one file name: a name that would lead out of the directory is refused.
#[derive(Debug)]
pub struct PrivateDir {
    handle: File,
    /// The user it belongs to.
    user: u32,
    /// The path it was opened by, which names it in an error. Nothing is looked up by it.
    path: PathBuf,
}

impl PrivateDir {
    /// The directory at `path`, which only the running (effective) user can use: created when absent, with any
    /// missing parents, all with mode `0700`; when present, a directory and no symlink, owned by that user, with
    /// no permission for anyone else. Nothing that is there is changed.
    ///
    /// # Errors
    ///
    /// [`PrivateDirError`], by what the directory is instead. The checks are made in the order of its variants,
    /// so [`PrivateDirError::Shared`] is a directory of the user's own.
    pub fn open(path: &Path) -> Result<Self, PrivateDirError> {
        Self::open_as(path, effective_user())
    }

    /// The directory at `path`, if one is there, required to be what [`Self::open`] requires; unlike
    /// [`Self::open`], an absent path is `Ok(None)` and nothing is created.
    ///
    /// # Errors
    ///
    /// As [`Self::open`].
    pub fn open_existing(path: &Path) -> Result<Option<Self>, PrivateDirError> {
        let path: PathBuf = path.components().collect();
        Self::judge_existing(&path, path.clone(), effective_user())
    }

    /// [`Self::open`] for `user`.
    fn open_as(path: &Path, user: u32) -> Result<Self, PrivateDirError> {
        // Without a trailing slash, which would follow a symlink.
        let path: PathBuf = path.components().collect();
        if let Some(parent) = path.parent() {
            DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(parent)?;
        }
        Self::create_and_judge(&path, path.clone(), user)
    }

    /// The directory `name` in the held directory, held in turn and required to be what [`Self::open`] requires:
    /// created when absent.
    ///
    /// # Errors
    ///
    /// As [`Self::open`]; [`PrivateDirError::Io`] also where the held directory was removed.
    pub fn open_dir(&self, name: &str) -> Result<Self, PrivateDirError> {
        Self::create_and_judge(&self.path_of(name)?, self.path.join(name), self.user)
    }

    /// The directory `name` in the held directory, if one is there, held in turn and required to be what
    /// [`Self::open`] requires. Unlike [`Self::open_dir`], an absent name is `Ok(None)` and nothing is created.
    ///
    /// # Errors
    ///
    /// As [`Self::open`].
    pub fn open_existing_dir(&self, name: &str) -> Result<Option<Self>, PrivateDirError> {
        Self::judge_existing(&self.path_of(name)?, self.path.join(name), self.user)
    }

    /// The directory looked up at `at`, named `path` in an error: created when absent, then opened and judged for
    /// `user`.
    fn create_and_judge(at: &Path, path: PathBuf, user: u32) -> Result<Self, PrivateDirError> {
        match DirBuilder::new().mode(0o700).create(at) {
            Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error.into()),
            _ => {}
        }
        Self::judge_existing(at, path.clone(), user)?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{} disappeared", path.display()),
            )
            .into()
        })
    }

    /// The directory already at `at`, named `path` in an error: opened without following a symlink and judged for
    /// `user`, or `Ok(None)` when nothing is at `at`.
    fn judge_existing(
        at: &Path,
        path: PathBuf,
        user: u32,
    ) -> Result<Option<Self>, PrivateDirError> {
        let handle = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(at)
        {
            Ok(handle) => handle,
            Err(error) => {
                return match error.raw_os_error() {
                    Some(libc::ENOENT) => Ok(None),
                    Some(libc::ENOTDIR | libc::ELOOP) => Err(PrivateDirError::NotADirectory(path)),
                    _ => Err(error.into()),
                };
            }
        };
        // What the handle holds is judged, whatever is at the path by now.
        let held = handle.metadata()?;
        if held.uid() != user {
            return Err(PrivateDirError::OtherOwner {
                owner: held.uid(),
                user,
                path,
            });
        }
        let mode = held.mode() & 0o7777;
        if mode & OTHERS != 0 {
            return Err(PrivateDirError::Shared { path, mode });
        }
        Ok(Some(Self { handle, user, path }))
    }

    /// The entries of the held directory. The path of one leads to it through the handle, so it holds while
    /// `self` lives, and in this process alone.
    ///
    /// # Errors
    ///
    /// What the filesystem reports.
    pub fn entries(&self) -> io::Result<fs::ReadDir> {
        fs::read_dir(self.through_the_handle())
    }

    fn through_the_handle(&self) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.handle.as_raw_fd()))
    }

    /// A path to `name` in the held directory, which holds as [`Self::through_the_handle`] does.
    fn path_of(&self, name: &str) -> io::Result<PathBuf> {
        let mut parts = Path::new(name).components();
        match (parts.next(), parts.next()) {
            (Some(Component::Normal(only)), None) if only == name => {
                Ok(self.through_the_handle().join(name))
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name:?} is not a file name"),
            )),
        }
    }

    /// The file `name`, opened for reading, if only the user can have written it: judged on the handle that is
    /// returned, never by its name, and no symlink is followed.
    ///
    /// # Errors
    ///
    /// What the filesystem reports where it fails.
    pub fn open_file(&self, name: &str) -> io::Result<PrivateFile> {
        let opened = OpenOptions::new()
            .read(true)
            // Without blocking: a pipe under the name has no writer to wait for.
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.path_of(name)?);
        let file = match opened {
            Ok(file) => file,
            Err(error) => {
                let refused = match error.raw_os_error() {
                    Some(libc::ENOENT) => return Ok(PrivateFile::Absent),
                    // A symlink, and a socket.
                    Some(libc::ELOOP | libc::ENXIO) => FileRefusal::NotAFile,
                    Some(libc::EACCES) => FileRefusal::Unreadable,
                    _ => return Err(error),
                };
                return Ok(PrivateFile::Refused(refused));
            }
        };
        Ok(match refusal(&file.metadata()?, self.user) {
            Some(refused) => PrivateFile::Refused(refused),
            None => PrivateFile::Open(file),
        })
    }

    /// A new file `name`, open for writing, which only its owner can read or write.
    fn create_file(&self, name: &str) -> io::Result<File> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(self.path_of(name)?)
    }

    /// A new temporary file made for `name`, open for writing as the user's alone, and its own name,
    /// which [`Self::temporary_for`] recognizes. No other writer has it: two threads or processes writing for
    /// one name never share one, and a name already taken, as by a killed process that had this one's id, is
    /// passed over.
    ///
    /// # Errors
    ///
    /// What the filesystem reports.
    pub fn create_temporary(&self, name: &str) -> io::Result<(String, File)> {
        static FILES: AtomicU64 = AtomicU64::new(0);
        loop {
            let temporary = format!(
                "{name}.{}.{}.{TEMPORARY_SUFFIX}",
                std::process::id(),
                FILES.fetch_add(1, Ordering::Relaxed)
            );
            match self.create_file(&temporary) {
                Ok(file) => return Ok((temporary, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    /// The name the temporary file `file` was made for, if `file` is the name [`Self::create_temporary`] gives
    /// one.
    pub fn temporary_for(file: &str) -> Option<&str> {
        let number = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
        let mut parts = file.rsplitn(4, '.');
        let (suffix, count, process, made_for) =
            (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        (suffix == TEMPORARY_SUFFIX && number(count) && number(process) && !made_for.is_empty())
            .then_some(made_for)
    }

    /// Make the file `name` hold what `write` writes, replacing a file or a symlink that has the name: `write`
    /// fills a new temporary ([`Self::create_temporary`]) that is then renamed onto `name`, so a reader never
    /// sees part of it. A failure leaves no temporary behind and `name` as it was.
    ///
    /// # Errors
    ///
    /// What `write` or the filesystem reports; [`io::ErrorKind::NotFound`] where the held directory was removed.
    pub fn publish(
        &self,
        name: &str,
        write: impl FnOnce(&mut File) -> io::Result<()>,
    ) -> io::Result<()> {
        let (temporary, mut file) = self.create_temporary(name)?;
        let published = write(&mut file)
            .and_then(|()| fs::rename(self.path_of(&temporary)?, self.path_of(name)?));
        if published.is_err() {
            // The original error is the one reported.
            let _ = self.remove_file(&temporary);
        }
        published
    }

    /// Remove the file or symlink `name`.
    ///
    /// # Errors
    ///
    /// What the filesystem reports.
    pub fn remove_file(&self, name: &str) -> io::Result<()> {
        fs::remove_file(self.path_of(name)?)
    }
}

/// The user this process acts as, who owns the files it creates.
fn effective_user() -> u32 {
    // SAFETY: `geteuid` takes nothing, touches no memory and cannot fail.
    unsafe { libc::geteuid() }
}

/// Why the file `found` describes is not one only `user` can have written, if it is not.
fn refusal(found: &fs::Metadata, user: u32) -> Option<FileRefusal> {
    let mode = found.mode() & 0o7777;
    if !found.is_file() {
        Some(FileRefusal::NotAFile)
    } else if found.uid() != user {
        Some(FileRefusal::OtherOwner {
            owner: found.uid(),
            user,
        })
    } else if mode & OTHERS_WRITE != 0 {
        Some(FileRefusal::WritableByOthers { mode })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::io::{Read, Write};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    /// A fresh path for one row.
    fn scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("poot-private-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        root
    }

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().mode() & 0o7777
    }

    fn set_mode(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    /// A private directory is created `0700` with its parents, and one that is there passes only as it would
    /// have been created: a real directory of the asked user's, usable by no one else. Each other kind is
    /// refused by name and left as it was.
    ///
    /// Mutations, each red: create the parents with the default mode; open without `O_NOFOLLOW`, or keep the
    /// trailing slash; skip the owner or the mode.
    #[test]
    fn only_a_real_directory_that_no_other_user_can_use_passes() {
        let root = scratch("dir");
        let user = effective_user();
        let dir = root.join("parent").join("private");
        PrivateDir::open(&dir).unwrap();
        for created in [&dir, &root.join("parent"), &root] {
            assert_eq!(mode(created), 0o700, "{}", created.display());
        }
        PrivateDir::open(&dir).unwrap();

        let refused = PrivateDir::open_as(&dir, user + 1).unwrap_err();
        assert!(
            matches!(refused, PrivateDirError::OtherOwner { owner, user: asked, .. }
                if owner == user && asked == user + 1),
            "{refused}"
        );
        let link = root.join("link");
        symlink(&dir, &link).unwrap();
        let file = root.join("file");
        fs::write(&file, b"").unwrap();
        for other in [link.clone(), link.join(""), file] {
            let refused = PrivateDir::open(&other).unwrap_err();
            assert!(
                matches!(refused, PrivateDirError::NotADirectory(_)),
                "{}: {refused}",
                other.display()
            );
        }
        for shared in [0o755, 0o710, 0o701, 0o770, 0o707] {
            set_mode(&dir, shared);
            let refused = PrivateDir::open(&dir).unwrap_err();
            assert!(
                matches!(refused, PrivateDirError::Shared { mode, .. } if mode == shared),
                "{shared:o}: {refused}"
            );
            assert_eq!(mode(&dir), shared, "left as it was");
        }
        let blocked = PrivateDir::open(&root.join("file").join("under")).unwrap_err();
        assert!(matches!(blocked, PrivateDirError::Io(_)), "{blocked}");
        let _ = fs::remove_dir_all(&root);
    }

    /// The names of a held directory lead into it after it is renamed away and another takes its path.
    ///
    /// Mutation: keep the path in `PrivateDir` and join names to that.
    #[test]
    fn a_held_directory_is_the_one_that_was_judged() {
        let root = scratch("held");
        let (at, moved) = (root.join("at"), root.join("moved"));
        let held = PrivateDir::open(&at).unwrap();
        held.create_file("mine").unwrap().write_all(b"own").unwrap();
        assert_eq!(mode(&at.join("mine")), 0o600);
        fs::rename(&at, &moved).unwrap();
        fs::create_dir(&at).unwrap();
        fs::write(at.join("mine"), b"planted").unwrap();
        fs::write(at.join("theirs"), b"planted").unwrap();

        let PrivateFile::Open(mut file) = held.open_file("mine").unwrap() else {
            panic!("the held directory's file");
        };
        let mut read = String::new();
        file.read_to_string(&mut read).unwrap();
        assert_eq!(read, "own");
        assert!(matches!(
            held.open_file("theirs").unwrap(),
            PrivateFile::Absent
        ));
        assert_eq!(held.entries().unwrap().count(), 1);
        held.create_file("more").unwrap();
        assert!(moved.join("more").exists() && !at.join("more").exists());
        let _ = fs::remove_dir_all(&root);
    }

    /// A directory in a held one is looked up through the handle and required to be as private: it is created
    /// `0700`, one that others can use and a symlink are refused, naming the path they are at, and in a held
    /// directory that was removed none is made.
    ///
    /// Mutations, each red: look the child up by the parent's path; return a child without judging it.
    #[test]
    fn a_directory_in_a_held_one_is_judged_through_the_handle() {
        let root = scratch("child");
        let (at, moved) = (root.join("at"), root.join("moved"));
        let held = PrivateDir::open(&at).unwrap();
        held.open_dir("child").unwrap();
        assert_eq!(mode(&at.join("child")), 0o700);

        set_mode(&at.join("child"), 0o750);
        let refused = held.open_dir("child").unwrap_err();
        assert!(
            matches!(&refused, PrivateDirError::Shared { path, mode: 0o750 } if *path == at.join("child")),
            "{refused}"
        );
        assert_eq!(mode(&at.join("child")), 0o750, "left as it was");
        symlink(at.join("child"), at.join("link")).unwrap();
        let refused = held.open_dir("link").unwrap_err();
        assert!(
            matches!(&refused, PrivateDirError::NotADirectory(path) if *path == at.join("link")),
            "{refused}"
        );

        fs::rename(&at, &moved).unwrap();
        fs::create_dir(&at).unwrap();
        held.open_dir("later").unwrap();
        assert!(moved.join("later").is_dir() && !at.join("later").exists());

        fs::remove_dir_all(&moved).unwrap();
        let refused = held.open_dir("gone").unwrap_err();
        assert!(
            matches!(&refused, PrivateDirError::Io(error) if error.kind() == io::ErrorKind::NotFound),
            "{refused}"
        );
        assert!(!moved.exists());
        let _ = fs::remove_dir_all(&root);
    }

    /// A name that would lead out of the held directory reaches nothing.
    ///
    /// Mutation: join any name to the handle's path.
    #[test]
    fn a_name_that_leads_out_of_the_directory_is_refused() {
        let root = scratch("names");
        let held = PrivateDir::open(&root.join("held")).unwrap();
        let outside = root.join("outside");
        fs::write(&outside, b"outside").unwrap();
        let absolute = outside.to_str().unwrap();
        for name in ["../outside", absolute, "..", ".", "", "held/", "a/b"] {
            let kinds = [
                held.open_file(name).map(drop),
                held.remove_file(name),
                held.publish(name, |_| Ok(())),
            ]
            .map(|result| result.map_err(|error| error.kind()));
            assert_eq!(kinds, [Err(io::ErrorKind::InvalidInput); 3], "{name:?}");
            let refused = held.open_dir(name).unwrap_err();
            assert!(
                matches!(&refused, PrivateDirError::Io(error) if error.kind() == io::ErrorKind::InvalidInput),
                "{name:?}: {refused}"
            );
        }
        assert_eq!(fs::read(&outside).unwrap(), b"outside");
        assert_eq!(held.entries().unwrap().count(), 0, "no temporary is left");
        let _ = fs::remove_dir_all(&root);
    }

    /// A published file replaces what had its name only once it is whole: a write that fails leaves the old file
    /// and no temporary, and a directory that was removed takes nothing and is not made again.
    ///
    /// Mutations, each red: write into the final name; keep the temporary of a failed write.
    #[test]
    fn a_publish_replaces_a_file_whole_or_not_at_all() {
        let root = scratch("publish");
        let held = PrivateDir::open(&root).unwrap();
        let path = root.join("entry");
        held.publish("entry", |file| file.write_all(b"first"))
            .unwrap();
        assert_eq!(mode(&path), 0o600);

        let failed = held
            .publish("entry", |file| {
                file.write_all(b"half")?;
                assert_eq!(fs::read(&path).unwrap(), b"first", "not yet replaced");
                let temporaries: Vec<String> = held
                    .entries()
                    .unwrap()
                    .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                    .filter(|name| name != "entry")
                    .collect();
                assert_eq!(temporaries.len(), 1, "{temporaries:?}");
                assert_eq!(PrivateDir::temporary_for(&temporaries[0]), Some("entry"));
                Err(io::Error::other("the write failed"))
            })
            .unwrap_err();
        assert_eq!(failed.to_string(), "the write failed");
        assert_eq!(fs::read(&path).unwrap(), b"first");
        assert_eq!(held.entries().unwrap().count(), 1, "no temporary is left");

        held.publish("entry", |file| file.write_all(b"second"))
            .unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"second");
        for other in [
            "entry",
            "entry.tmp",
            "entry.1.tmp",
            "entry.a.1.tmp",
            ".1.2.tmp",
        ] {
            assert_eq!(PrivateDir::temporary_for(other), None, "{other}");
        }

        fs::remove_dir_all(&root).unwrap();
        let refused = held
            .publish("entry", |file| file.write_all(b"third"))
            .unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::NotFound);
        assert!(!root.exists());
    }

    /// A file is read only if nobody but the user can have written it: one the group or others can write, a
    /// symlink to a good one, a directory, a pipe (without waiting for its writer), one the user may not read
    /// and another user's are each refused for what they are.
    ///
    /// Mutations, each red: return the file unjudged; skip the owner; open without `O_NOFOLLOW`, or without
    /// `O_NONBLOCK`.
    #[test]
    fn only_a_file_no_other_user_can_have_written_is_opened() {
        let root = scratch("file");
        let user = effective_user();
        let held = PrivateDir::open(&root).unwrap();
        let path = root.join("file");
        held.create_file("file").unwrap();
        let refused = |name: &str| match held.open_file(name).unwrap() {
            PrivateFile::Refused(refused) => refused,
            other => panic!("{name}: {other:?}"),
        };
        for writable in [0o620, 0o602, 0o666] {
            set_mode(&path, writable);
            assert_eq!(
                refused("file"),
                FileRefusal::WritableByOthers { mode: writable }
            );
        }
        // Root reads any file.
        if user != 0 {
            set_mode(&path, 0o000);
            assert_eq!(refused("file"), FileRefusal::Unreadable);
        }
        set_mode(&path, 0o644);
        assert!(matches!(
            held.open_file("file").unwrap(),
            PrivateFile::Open(_)
        ));
        // A second user cannot be had here: the judgement of this file is asked for another's id.
        let other = user + 1;
        assert_eq!(
            refusal(&fs::metadata(&path).unwrap(), other),
            Some(FileRefusal::OtherOwner {
                owner: user,
                user: other
            })
        );

        symlink(&path, root.join("link")).unwrap();
        assert_eq!(refused("link"), FileRefusal::NotAFile);
        fs::create_dir(root.join("dir")).unwrap();
        assert_eq!(refused("dir"), FileRefusal::NotAFile);
        let pipe = CString::new(root.join("pipe").as_os_str().as_bytes()).unwrap();
        // SAFETY: `pipe` is a NUL-terminated path that outlives the call.
        assert_eq!(unsafe { libc::mkfifo(pipe.as_ptr(), 0o600) }, 0);
        let (opened, result) = mpsc::channel();
        let dir = root.clone();
        std::thread::spawn(move || {
            let held = PrivateDir::open(&dir).unwrap();
            let _ = opened.send(held.open_file("pipe").unwrap());
        });
        let found = result
            .recv_timeout(Duration::from_secs(20))
            .expect("a pipe is judged without waiting for a writer");
        assert!(
            matches!(found, PrivateFile::Refused(FileRefusal::NotAFile)),
            "{found:?}"
        );
        assert!(matches!(
            held.open_file("absent").unwrap(),
            PrivateFile::Absent
        ));
        let _ = fs::remove_dir_all(&root);
    }

    /// Opening an existing child directory returns `Ok(None)` and creates nothing when absent, opens a private
    /// child directory when present, and refuses symlinks, regular files and shared directories.
    #[test]
    fn open_existing_dir_creates_nothing_and_judges_what_is_there() {
        let root = scratch("existing-dir");
        assert!(PrivateDir::open_existing(&root).unwrap().is_none());
        assert!(!root.exists());
        let held = PrivateDir::open(&root).unwrap();
        assert!(PrivateDir::open_existing(&root).unwrap().is_some());
        assert!(held.open_existing_dir("missing").unwrap().is_none());
        assert!(!root.join("missing").exists());

        let child = held.open_dir("present").unwrap();
        child.create_file("inside").unwrap();
        let reopened = held.open_existing_dir("present").unwrap().unwrap();
        assert!(matches!(
            reopened.open_file("inside").unwrap(),
            PrivateFile::Open(_)
        ));

        let outside = scratch("existing-outside");
        PrivateDir::open(&outside).unwrap();
        symlink(&outside, root.join("link")).unwrap();
        assert!(matches!(
            held.open_existing_dir("link"),
            Err(PrivateDirError::NotADirectory(_))
        ));
        assert!(matches!(
            PrivateDir::open_existing(&root.join("link")),
            Err(PrivateDirError::NotADirectory(_))
        ));
        held.create_file("plain").unwrap();
        assert!(matches!(
            held.open_existing_dir("plain"),
            Err(PrivateDirError::NotADirectory(_))
        ));
        assert!(matches!(
            PrivateDir::open_existing(&root.join("plain")),
            Err(PrivateDirError::NotADirectory(_))
        ));
        set_mode(&root.join("present"), 0o755);
        assert!(matches!(
            held.open_existing_dir("present"),
            Err(PrivateDirError::Shared { mode: 0o755, .. })
        ));
        assert!(matches!(
            PrivateDir::open_existing(&root.join("present")),
            Err(PrivateDirError::Shared { mode: 0o755, .. })
        ));
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
    }
}
