//! The hash of this crate's own source. It is part of every kernel cache epoch, so a change to this crate's sources
//! starts a new epoch, although the [`poot_kernel_ir::Body`] half of a cache key cannot see such a change. It covers
//! this crate only: emission also runs code of other crates (constant folding in `poot-tensor`, lane layout and
//! target facts in `poot-kernel-ir` and `poot-target`), and a change there can alter the emitted kernel without
//! changing the epoch, so a shared cache can then serve the old one (POOT-1692).
//!
//! The sources are compile-time inputs of the crate (`include_bytes!`), so cargo and a compiler cache judge them by
//! content, and the hash a built library carries is the hash of what it was built from. Do not move it to a build
//! script. A build script that hashes the tree is rerun by `rerun-if-changed`, which compares file times: in a target
//! directory that several checkouts share, the library was rebuilt from one checkout's source and kept another's hash
//! (POOT-1686).

use std::sync::LazyLock;

macro_rules! sources {
    ($($path:literal,)*) => {
        &[$(($path, include_bytes!($path).as_slice())),*]
    };
}

/// Every `.rs` file under `src/`, by its path relative to it, in path order. The test below fails when the tree and
/// this list differ.
const SOURCES: &[(&str, &[u8])] = sources![
    "cache.rs",
    "debranch.rs",
    "emit.rs",
    "emit/aie_fragments.rs",
    "emit/core.rs",
    "emit/memory.rs",
    "emit/subgroup.rs",
    "emit/targets.rs",
    "emit/value.rs",
    "emit/wmma.rs",
    "environment.rs",
    "handle.rs",
    "kernel.rs",
    "lib.rs",
    "refusal.rs",
    "source_hash.rs",
    "spirv_postprocess.rs",
    "structurize.rs",
    "test_support.rs",
];

/// The 16-hex-digit hash of `poot-codegen`'s source, folded into every cache epoch and into the identity of every
/// artifact an external compiler builds from this crate's output (the NPU's core objects).
pub fn codegen_source_hash() -> &'static str {
    static HASH: LazyLock<String> = LazyLock::new(|| hash_sources(SOURCES.iter().copied()));
    &HASH
}

/// blake3 over each path and its contents, each behind its length, so that no two source trees give the same stream.
fn hash_sources<'a>(sources: impl Iterator<Item = (&'a str, &'a [u8])>) -> String {
    let mut hasher = blake3::Hasher::new();
    for (path, contents) in sources {
        for part in [path.as_bytes(), contents] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
    }
    hasher.finalize().to_hex()[..16].to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("a readable source directory") {
            let path = entry.expect("a readable directory entry").path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    /// The `.rs` files of this checkout's `src/` as they are on disk now, by relative path, in path order.
    fn sources_on_disk() -> Vec<(String, Vec<u8>)> {
        let src = poot_test_util::manifest_dir().join("src");
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        let mut sources: Vec<(String, Vec<u8>)> = files
            .into_iter()
            .map(|file| {
                let relative = file.strip_prefix(&src).expect("a file under src");
                let relative = relative.to_str().expect("a unicode path").to_owned();
                (
                    relative,
                    std::fs::read(&file).expect("a readable source file"),
                )
            })
            .collect();
        sources.sort();
        sources
    }

    /// Mutations (each observed red): remove a line from `SOURCES`, or add a `.rs` file under `src/`.
    #[test]
    fn the_list_names_every_source_file() {
        let listed: Vec<&str> = SOURCES.iter().map(|(path, _)| *path).collect();
        let on_disk = sources_on_disk();
        let on_disk: Vec<&str> = on_disk.iter().map(|(path, _)| path.as_str()).collect();
        assert_eq!(
            listed, on_disk,
            "`SOURCES` (left) must name every .rs file under poot-codegen/src (right), in path order: a file \
             it leaves out can change the generated code without changing the kernel cache epoch"
        );
    }

    /// The hash is the hash of this checkout's tree, computed here from the files and not from `SOURCES`.
    /// Mutation (observed red): return a fixed string from `codegen_source_hash`, as a stale build-script value
    /// would be.
    #[test]
    fn the_hash_is_the_hash_of_this_checkouts_sources() {
        let on_disk = sources_on_disk();
        let expected = hash_sources(
            on_disk
                .iter()
                .map(|(path, contents)| (path.as_str(), contents.as_slice())),
        );
        assert_eq!(codegen_source_hash(), expected);
    }
}
