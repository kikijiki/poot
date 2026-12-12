//! The one `dlopen` wrapper the runtimes that resolve a vendor library at run time share (ROCm's HSA
//! runtime, Level Zero's loader), so a crate builds without the vendor stack installed.

use std::ffi::{CStr, c_void};
use std::fmt;
use std::ptr::NonNull;

/// Whether the symbols of a loaded library become visible to libraries loaded after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadScope {
    /// The library's symbols resolve only through its own handle.
    Local,
    /// The library's symbols are also available to libraries loaded later (`RTLD_GLOBAL`), which the HSA
    /// runtime's own plugins need.
    Global,
}

impl LoadScope {
    fn flags(self) -> libc::c_int {
        match self {
            LoadScope::Local => libc::RTLD_NOW,
            LoadScope::Global => libc::RTLD_NOW | libc::RTLD_GLOBAL,
        }
    }
}

/// Why a library could not be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DlError {
    /// The OS loader refused one library; `loader` is its own text (for example
    /// "libhsa-runtime64.so.1: cannot open shared object file: No such file or directory").
    Loader {
        /// The soname the loader tried.
        soname: String,
        /// The loader's own message.
        loader: String,
    },
    /// No library name was given at all.
    NoName,
}

impl fmt::Display for DlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DlError::Loader { soname, loader } => write!(f, "cannot load {soname:?}: {loader}"),
            DlError::NoName => f.write_str("no library name given"),
        }
    }
}

impl std::error::Error for DlError {}

/// A `dlopen`ed shared library, closed on drop. Closing it invalidates every address resolved from it, so
/// whoever holds a resolved function pointer keeps the `Library` alive for as long as the pointer is.
pub struct Library(NonNull<c_void>);

// SAFETY: the handle is an opaque token for a process-wide loaded library. `dlsym` and `dlclose` are
// thread-safe, `dlclose` runs once (in `Drop`, with exclusive access), and no method mutates the handle.
unsafe impl Send for Library {}
// SAFETY: as for `Send`: the only shared-reference method, `symbol`, calls the thread-safe `dlsym`.
unsafe impl Sync for Library {}

impl Library {
    /// `dlopen` `soname` (a soname the loader walks `LD_LIBRARY_PATH` for, or an absolute path).
    ///
    /// # Safety
    ///
    /// Loading a library runs its initializers; `soname` must name a library whose initializers are sound
    /// to run in this process.
    pub unsafe fn open(soname: &CStr, scope: LoadScope) -> Result<Self, DlError> {
        // SAFETY: `soname` is NUL-terminated and outlives the call; the caller vouches for the library.
        let handle = unsafe { libc::dlopen(soname.as_ptr(), scope.flags()) };
        NonNull::new(handle).map(Library).ok_or_else(|| {
            // SAFETY: `dlerror` returns null or a NUL-terminated thread-local string valid until the next
            // `dl*` call on this thread; it is copied out before any.
            let message = unsafe { libc::dlerror() };
            DlError::Loader {
                soname: soname.to_string_lossy().into_owned(),
                loader: if message.is_null() {
                    "dlopen failed without a dlerror message".to_string()
                } else {
                    // SAFETY: non-null and NUL-terminated, per `dlerror`.
                    unsafe { CStr::from_ptr(message) }
                        .to_string_lossy()
                        .into_owned()
                },
            }
        })
    }

    /// The first of `sonames` that loads, or the last loader message when none does.
    ///
    /// # Safety
    ///
    /// As for [`Library::open`], for every name in `sonames`.
    pub unsafe fn open_first(sonames: &[&CStr], scope: LoadScope) -> Result<Self, DlError> {
        let mut last = DlError::NoName;
        for soname in sonames {
            // SAFETY: the caller vouches for every name in `sonames`.
            match unsafe { Self::open(soname, scope) } {
                Ok(library) => return Ok(library),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    /// `name` as a function pointer of type `T`, or `None` when the library does not export it. The pointer is
    /// valid only while this `Library` is.
    ///
    /// # Panics
    ///
    /// When `T` is not pointer-sized, so not a function pointer.
    ///
    /// # Safety
    ///
    /// `T` must be the `unsafe extern "C" fn` type of the symbol's C declaration in this library.
    pub unsafe fn symbol_fn<T: Copy>(&self, name: &CStr) -> Option<T> {
        assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*mut c_void>(),
            "a resolved symbol must be a function pointer"
        );
        let address = self.symbol(name)?;
        // SAFETY: `address` is the non-null address of the function `name`, and `T` is a function-pointer
        // type (same size as a data pointer, checked above) matching its declaration (caller contract).
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
    }

    /// The address of `name`, or `None` when the library does not export it. Using the address is the
    /// caller's concern, and it is valid only while this `Library` is.
    pub fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        // SAFETY: `self.0` is a live `dlopen` handle (closed only in `Drop`) and `name` is NUL-terminated
        // and outlives the call.
        let address = unsafe { libc::dlsym(self.0.as_ptr(), name.as_ptr()) };
        (!address.is_null()).then_some(address)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the handle came from a successful `dlopen` and is closed exactly once, here.
        unsafe {
            libc::dlclose(self.0.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_reports_the_loader_message() {
        // SAFETY: the name resolves to no file, so nothing is loaded and no initializer runs.
        let error = unsafe {
            Library::open(c"libpoot-no-such-library.so.0", LoadScope::Local)
                .err()
                .expect("no such library")
        };
        assert!(
            error.to_string().contains("libpoot-no-such-library"),
            "{error}"
        );
    }

    #[test]
    fn open_first_skips_a_missing_name_and_resolves_a_symbol() {
        // SAFETY: libc is already loaded in every process, and its initializers are sound to run again.
        let library = unsafe {
            Library::open_first(
                &[c"libpoot-no-such-library.so.0", c"libc.so.6"],
                LoadScope::Local,
            )
        }
        .expect("libc.so.6 loads");
        assert!(library.symbol(c"getpid").is_some());
        assert!(library.symbol(c"poot_no_such_symbol").is_none());
    }

    #[test]
    fn open_first_reports_the_last_loader_message_when_none_loads() {
        // SAFETY: neither name resolves to a file.
        let error = unsafe {
            Library::open_first(
                &[c"libpoot-first-missing.so.0", c"libpoot-last-missing.so.0"],
                LoadScope::Global,
            )
            .err()
            .expect("neither loads")
        };
        assert!(
            error.to_string().contains("libpoot-last-missing"),
            "{error}"
        );
    }

    /// `symbol_fn` hands back a callable function pointer of the declared type.
    ///
    /// Mutation: resolve `c"getppid"` instead of `name` in `symbol_fn`; the pointer answers the parent's pid and
    /// this row sees it differ from the process's own.
    #[test]
    fn symbol_fn_resolves_a_callable_function_pointer() {
        // SAFETY: libc is already loaded in every process, and its initializers are sound to run again.
        let library =
            unsafe { Library::open(c"libc.so.6", LoadScope::Local) }.expect("libc.so.6 loads");
        // SAFETY: `getpid` is declared `pid_t getpid(void)`.
        let getpid =
            unsafe { library.symbol_fn::<unsafe extern "C" fn() -> libc::pid_t>(c"getpid") }
                .expect("libc exports getpid");
        // SAFETY: `getpid` has no preconditions.
        assert_eq!(unsafe { getpid() } as u32, std::process::id());
        // SAFETY: the type is only named, never called.
        let missing =
            unsafe { library.symbol_fn::<unsafe extern "C" fn()>(c"poot_no_such_symbol") };
        assert!(missing.is_none());
    }

    /// A type that is not pointer-sized is no function pointer: `symbol_fn` refuses it before reading anything.
    ///
    /// Mutation: delete the size assertion in `symbol_fn`; the call reads a byte of the address and returns, and
    /// this row sees no panic.
    #[test]
    #[should_panic(expected = "must be a function pointer")]
    fn symbol_fn_refuses_a_type_that_is_not_pointer_sized() {
        // SAFETY: libc is already loaded in every process, and its initializers are sound to run again.
        let library =
            unsafe { Library::open(c"libc.so.6", LoadScope::Local) }.expect("libc.so.6 loads");
        // SAFETY: the call panics on the size check before the type is used.
        let _ = unsafe { library.symbol_fn::<u8>(c"getpid") };
    }
}
