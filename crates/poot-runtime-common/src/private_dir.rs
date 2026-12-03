//! [`PrivateDir`]: a directory of the running user's alone, held open. Both caches of device code require such a
//! directory, since what another user could write there would be run; only the Intel NPU's blob cache works through
//! the held handle.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// The permission bits by which others than a directory's owner can use it.
const OTHERS: u32 = 0o077;
/// The permission bits by which others than a file's owner can write it.
const OTHERS_WRITE: u32 = 0o022;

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
/// read or written.
#[derive(Debug)]
pub struct PrivateDir {
    handle: File,
    /// The user it belongs to.
    user: u32,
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

    /// [`Self::open`] for `user`.
    fn open_as(path: &Path, user: u32) -> Result<Self, PrivateDirError> {
        // Without a trailing slash, which would follow a symlink.
        let path: PathBuf = path.components().collect();
        let mut private = DirBuilder::new();
        private.mode(0o700);
        if let Some(parent) = path.parent() {
            private.recursive(true).create(parent)?;
        }
        match private.recursive(false).create(&path) {
            Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error.into()),
            _ => {}
        }
        let handle = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(&path)
            .map_err(|error| match error.raw_os_error() {
                Some(libc::ENOTDIR | libc::ELOOP) => PrivateDirError::NotADirectory(path.clone()),
                _ => error.into(),
            })?;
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
        Ok(Self { handle, user })
    }

    /// A path to `name` in the held directory, whatever has become of the path it was opened by. It leads there
    /// through the handle, so it holds while `self` lives, and in this process alone.
    pub fn path_of(&self, name: &str) -> PathBuf {
        self.through_the_handle().join(name)
    }

    /// The entries of the held directory.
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
            .open(self.path_of(name));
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
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::AlreadyExists`] when something has the name, else what the filesystem reports.
    pub fn create_file(&self, name: &str) -> io::Result<File> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(self.path_of(name))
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
}
