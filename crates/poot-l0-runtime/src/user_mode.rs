//! The files of the NPU's user-mode stack that this process builds graphs with: the Level Zero driver, the
//! library the driver reaches the graph compiler through, and the compiler.
//!
//! Level Zero names the compiler only by its interface version (`vclGetVersion`'s major and minor, which a new
//! compiler build keeps) and the compiler's build id is behind no Level Zero entry point. A caller that keeps
//! what the compiler produced identifies the compiler by the contents of these files.
//!
//! The driver and the compiler's loader are found among the process's mapped files. The compiler is not mapped
//! until the first compile: the loader then loads it from its own directory
//! (`src/vpux_driver_compiler/src/vpux_compiler_l0/vcl_compiler_loader.cpp` of `openvinotoolkit/npu_compiler`
//! at the revision driver 1.38.0 builds, retrieved 2026-12-03; external text, used for the lookup only), so
//! that is the file it is: where the name there is a link, the file it leads to, which is what the mappings
//! name once it is loaded.

use std::path::{Path, PathBuf};

use crate::context::L0Context;
use crate::error::L0Error;

/// How the file name of the Intel NPU's Level Zero driver starts.
const DRIVER: &str = "libze_intel_npu.so";
/// The file name of the library the driver loads the compiler through.
const COMPILER_LOADER: &str = "libopenvino_intel_npu_compiler_loader.so";
/// The file name of the graph compiler, beside its loader.
const COMPILER: &str = "libopenvino_intel_npu_compiler.so";

/// What the kernel appends to the path of a mapped file that is no longer at it.
const DELETED: &str = " (deleted)";

impl L0Context {
    /// The files of the NPU user-mode stack this process builds graphs with, each once, ordered by file name:
    /// the mapped driver and compiler loader, the compiler beside the loader (resolved through links), and any
    /// compiler already mapped. The compiler beside the loader may be missing from disk; reading it then fails.
    ///
    /// # Errors
    ///
    /// [`L0Error::ProcessMaps`] when the process's mappings cannot be read, [`L0Error::StackNotMapped`] when the
    /// driver or the compiler's loader is not among them under the name the pinned stack ships it by, and
    /// [`L0Error::StackReplaced`] when a file of the stack was replaced on disk after it was loaded.
    pub fn user_mode_libraries(&self) -> Result<Vec<PathBuf>, L0Error> {
        // The driver loads the compiler's loader on the first question about the compiler.
        self.graph_device_properties()?;
        let maps = std::fs::read_to_string("/proc/self/maps").map_err(L0Error::ProcessMaps)?;
        user_mode_libraries_of(&maps)
    }
}

/// [`L0Context::user_mode_libraries`] over the text of a `/proc/<pid>/maps`.
fn user_mode_libraries_of(maps: &str) -> Result<Vec<PathBuf>, L0Error> {
    let mut libraries = Vec::new();
    for path in maps.lines().filter_map(mapped_path) {
        let (path, deleted) = match path.strip_suffix(DELETED) {
            Some(path) => (Path::new(path), true),
            None => (Path::new(path), false),
        };
        let name = file_name(path);
        if !name.starts_with(DRIVER) && name != COMPILER && name != COMPILER_LOADER {
            continue;
        }
        if deleted {
            return Err(L0Error::StackReplaced {
                path: path.to_owned(),
            });
        }
        libraries.push(path.to_owned());
    }
    if !libraries
        .iter()
        .any(|path| file_name(path).starts_with(DRIVER))
    {
        return Err(L0Error::StackNotMapped { library: DRIVER });
    }
    let loader = libraries
        .iter()
        .find(|path| file_name(path) == COMPILER_LOADER)
        .ok_or(L0Error::StackNotMapped {
            library: COMPILER_LOADER,
        })?;
    // A compiler that cannot be resolved (it is not there) stays as named, and reading it fails.
    let beside = loader.with_file_name(COMPILER);
    libraries.push(beside.canonicalize().unwrap_or(beside));
    libraries.sort_by(|a, b| (file_name(a), a).cmp(&(file_name(b), b)));
    libraries.dedup();
    Ok(libraries)
}

fn file_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
}

/// The file a line of `/proc/<pid>/maps` maps: what follows the address, permissions, offset, device and inode.
fn mapped_path(line: &str) -> Option<&str> {
    let mut rest = line;
    for _ in 0..5 {
        rest = rest.trim_start().split_once(' ')?.1;
    }
    let path = rest.trim_start();
    path.starts_with('/').then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(path: &str) -> String {
        format!("7f0000000000-7f0000001000 r-xp 00000000 fd:01 1234567                    {path}\n")
    }

    fn maps(paths: &[&str]) -> String {
        paths.iter().map(|path| line(path)).collect()
    }

    const DRIVER_PATH: &str = "/opt/npu dir/lib/libze_intel_npu.so.1.38.0";
    const COMPILER_PATH: &str = "/opt/npu dir/lib/libopenvino_intel_npu_compiler.so";
    const LOADER_PATH: &str = "/opt/npu dir/lib/libopenvino_intel_npu_compiler_loader.so";

    /// The stack is the mapped driver and compiler loader and the compiler beside the loader, each once however
    /// often it is mapped, with a path that holds a space whole, whether the compiler is mapped yet or not;
    /// other mappings (the Level Zero loader, the Intel GPU's compiler, a heap) are not of it.
    ///
    /// Mutations: split the line's path at its first space, drop the `dedup`, or leave out the compiler beside
    /// the loader (a stack not yet compiled with has no compiler in it).
    #[test]
    fn the_user_mode_stack_is_the_npu_driver_the_compiler_loader_and_the_compiler_beside_it() {
        let mut text = maps(&[
            LOADER_PATH,
            DRIVER_PATH,
            "/usr/lib/libze_loader.so.1.28.5",
            DRIVER_PATH,
            "/usr/lib/libigc.so.2",
        ]);
        text.push_str(
            "7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0                          [stack]\n",
        );
        text.push_str("7f0000002000-7f0000003000 rw-p 00000000 00:00 0 \n");
        let stack = [COMPILER_PATH, LOADER_PATH, DRIVER_PATH].map(PathBuf::from);
        assert_eq!(user_mode_libraries_of(&text).unwrap(), stack);
        text.push_str(&maps(&[COMPILER_PATH, COMPILER_PATH]));
        assert_eq!(user_mode_libraries_of(&text).unwrap(), stack);
    }

    /// A compiler mapped from elsewhere than beside the loader is part of the stack too, beside the one there.
    ///
    /// Mutation: keep only the compiler beside the loader.
    #[test]
    fn a_compiler_mapped_from_elsewhere_is_part_of_the_stack_too() {
        const ELSEWHERE: &str = "/srv/libopenvino_intel_npu_compiler.so";
        let text = maps(&[LOADER_PATH, DRIVER_PATH, ELSEWHERE]);
        assert_eq!(
            user_mode_libraries_of(&text).unwrap(),
            [COMPILER_PATH, ELSEWHERE, LOADER_PATH, DRIVER_PATH].map(PathBuf::from)
        );
    }

    /// A compiler beside its loader that is a link to a file elsewhere is that file, before the process has
    /// loaded it and after, when the mappings name the file: the stack is the same both times.
    ///
    /// Mutation: take the compiler beside the loader by the link's own path.
    #[test]
    fn a_linked_compiler_is_listed_once_before_and_after_it_is_mapped() {
        let root = std::env::temp_dir().join(format!("poot-l0-linked-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for dir in ["lib", "elsewhere"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        let root = root.canonicalize().unwrap();
        let target = root.join("elsewhere").join(COMPILER);
        std::fs::write(&target, b"a compiler").unwrap();
        std::os::unix::fs::symlink(&target, root.join("lib").join(COMPILER)).unwrap();
        let loader = root.join("lib").join(COMPILER_LOADER);
        let loader = loader.to_str().unwrap();

        let mut text = maps(&[loader, DRIVER_PATH]);
        let stack = [target.clone(), loader.into(), DRIVER_PATH.into()];
        assert_eq!(user_mode_libraries_of(&text).unwrap(), stack, "not loaded");
        text.push_str(&maps(&[target.to_str().unwrap()]));
        assert_eq!(user_mode_libraries_of(&text).unwrap(), stack, "loaded");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A process without the driver or the compiler's loader mapped is refused by the missing one's name.
    ///
    /// Mutation: require only the driver; a stack with no loader is accepted, without a compiler.
    #[test]
    fn a_stack_without_its_driver_or_compiler_loader_is_refused_by_name() {
        for (mapped, missing) in [(DRIVER_PATH, COMPILER_LOADER), (LOADER_PATH, DRIVER)] {
            let refused = user_mode_libraries_of(&maps(&[mapped, COMPILER_PATH])).unwrap_err();
            assert!(
                matches!(refused, L0Error::StackNotMapped { library } if library == missing),
                "{refused}"
            );
        }
    }

    /// A library replaced on disk after it was loaded is refused: the file at its path is not what runs.
    ///
    /// Mutation: strip the ` (deleted)` mark and keep the path.
    #[test]
    fn a_library_replaced_after_it_was_loaded_is_refused() {
        let replaced = format!("{LOADER_PATH} (deleted)");
        let refused = user_mode_libraries_of(&maps(&[DRIVER_PATH, &replaced])).unwrap_err();
        assert!(
            matches!(&refused, L0Error::StackReplaced { path } if path == &PathBuf::from(LOADER_PATH)),
            "{refused}"
        );
    }
}
