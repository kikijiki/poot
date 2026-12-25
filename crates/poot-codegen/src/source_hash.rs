//! The hash of this crate's own source. It is part of every kernel cache epoch, and of the identity of an AIE core
//! object, because this crate's code runs after emission: it invokes the tool and post-processes what the tool
//! wrote (`spirv_postprocess`), and the emitted IR cannot see a change to either.
//!
//! The hash does not stand for emission. Emission also runs code of other crates (constant tables in
//! `poot-tensor`, lane layout in `poot-kernel-ir`, target facts in `poot-target`), and a hash of this crate's
//! sources cannot see a change there. A cache entry is therefore named by the digest of the IR emission produced
//! ([`crate::KernelKey`]), which holds every input of emission whichever crate it came from (POOT-1692). What
//! runs after emission has to stay inside this crate for this hash to cover it: a test below holds the SPIR-V
//! post-processing to that.
//!
//! The sources are compile-time inputs of the crate (`include_bytes!`), so cargo and a compiler cache judge them by
//! content, and the hash a built library carries is the hash of what it was built from. Do not move it to a build
//! script. A build script that hashes the tree is rerun by `rerun-if-changed`, which compares file times: in a target
//! directory that several checkouts share, the library was rebuilt from one checkout's source and kept another's hash
//! (POOT-1686).

use std::sync::LazyLock;

/// Every `.rs` file under `src/`, by its path relative to it, in path order. The test below fails when the tree and
/// this list differ. Each include is spelled out: a path a macro builds cannot be scanned for leaving the package
/// (POOT-1700).
const SOURCES: &[(&str, &[u8])] = &[
    ("cache.rs", include_bytes!("cache.rs")),
    ("debranch.rs", include_bytes!("debranch.rs")),
    ("emit.rs", include_bytes!("emit.rs")),
    (
        "emit/aie_fragments.rs",
        include_bytes!("emit/aie_fragments.rs"),
    ),
    ("emit/async_copy.rs", include_bytes!("emit/async_copy.rs")),
    ("emit/core.rs", include_bytes!("emit/core.rs")),
    ("emit/memory.rs", include_bytes!("emit/memory.rs")),
    ("emit/mfma.rs", include_bytes!("emit/mfma.rs")),
    ("emit/subgroup.rs", include_bytes!("emit/subgroup.rs")),
    ("emit/targets.rs", include_bytes!("emit/targets.rs")),
    ("emit/value.rs", include_bytes!("emit/value.rs")),
    ("emit/wmma.rs", include_bytes!("emit/wmma.rs")),
    ("emit/wmma_s8.rs", include_bytes!("emit/wmma_s8.rs")),
    ("environment.rs", include_bytes!("environment.rs")),
    ("handle.rs", include_bytes!("handle.rs")),
    ("kernel.rs", include_bytes!("kernel.rs")),
    ("lib.rs", include_bytes!("lib.rs")),
    ("refusal.rs", include_bytes!("refusal.rs")),
    ("source_hash.rs", include_bytes!("source_hash.rs")),
    (
        "spirv_postprocess.rs",
        include_bytes!("spirv_postprocess.rs"),
    ),
    ("structurize.rs", include_bytes!("structurize.rs")),
    ("test_support.rs", include_bytes!("test_support.rs")),
];

/// The 16-hex-digit hash of `poot-codegen`'s source, folded into every cache epoch and into the identity of every
/// artifact an external compiler builds from this crate's output (the NPU's core objects). It covers what this crate
/// does after emission, not emission itself (see the module doc).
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

    /// Mutations (each observed red): remove a line from `SOURCES`, add a `.rs` file under `src/`, or give one
    /// line's name another line's `include_bytes!`.
    #[test]
    fn the_list_names_every_source_file() {
        let listed: Vec<&str> = SOURCES.iter().map(|(path, _)| *path).collect();
        let on_disk = sources_on_disk();
        let names: Vec<&str> = on_disk.iter().map(|(path, _)| path.as_str()).collect();
        assert_eq!(
            listed, names,
            "`SOURCES` (left) must name every .rs file under poot-codegen/src (right), in path order: a file \
             it leaves out can change the generated code without changing the kernel cache epoch"
        );
        for ((name, embedded), (_, contents)) in SOURCES.iter().zip(&on_disk) {
            assert!(
                embedded == contents,
                "`SOURCES` embeds another file under the name {name}"
            );
        }
    }

    /// The source of the file `path` under `src/`.
    fn source_of(path: &str) -> String {
        let bytes = sources_on_disk()
            .into_iter()
            .find(|(listed, _)| listed == path)
            .unwrap_or_else(|| panic!("{path} is a source of this crate"))
            .1;
        String::from_utf8(bytes).expect("a UTF-8 source")
    }

    /// The lines of `code` that reach code outside this crate, or code of this crate that the guard does not read:
    /// a path that begins with another poot crate's name (`poot_tensor::..`; a string such as `__poot_no_contract`
    /// does not begin one), and a `crate::` or `super::` path, which can lead into a module that calls one.
    /// Comment lines are not code.
    fn reaching_out(code: &str) -> Vec<&str> {
        let begins_crate_name = |line: &str| {
            line.match_indices("poot_").any(|(at, _)| {
                !line[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|before| before.is_alphanumeric() || before == '_')
            })
        };
        code.lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .filter(|line| {
                begins_crate_name(line) || line.contains("crate::") || line.contains("super::")
            })
            .collect()
    }

    /// `source` without its `mod tests` item. The item is the last in the file (the guard asserts it), so what is cut
    /// is everything from `mod tests {` on, and the `#[cfg(test)]` attribute above it. Anything else, an item under
    /// an earlier `#[cfg(test)]` included, is read: a helper behind that attribute is an ordinary edit, and it is the
    /// way a call out of the crate would be hidden if the guard stopped at the first attribute.
    fn without_the_tests_module(source: &str) -> &str {
        let at = source
            .find("\nmod tests {\n")
            .expect("the file has a `mod tests` item");
        assert!(
            source.trim_end().ends_with("\n}") && !source[at + 1..].contains("\n#[cfg("),
            "`mod tests` must be the last item of the file, so that cutting it leaves all other code"
        );
        let code = &source[..at];
        code.trim_end().strip_suffix("#[cfg(test)]").unwrap_or(code)
    }

    /// The text of the free function `name` of `source`: from its `fn` line to the first line that is a lone `}`.
    fn function_of<'a>(source: &'a str, name: &str) -> &'a str {
        let at = source
            .lines()
            .scan(0, |offset, line| {
                let start = *offset;
                *offset += line.len() + 1;
                Some((start, line))
            })
            .find(|(_, line)| {
                let line = line.strip_prefix("pub ").unwrap_or(line);
                line.strip_prefix("fn ").is_some_and(|rest| {
                    rest.starts_with(&format!("{name}(")) || rest.starts_with(&format!("{name}<"))
                })
            })
            .unwrap_or_else(|| panic!("`fn {name}` is a free function of the file"))
            .0;
        let rest = &source[at..];
        &rest[..rest.find("\n}\n").expect("the function ends at a lone `}`") + 3]
    }

    /// What runs after the IR a cache entry is named by was emitted, and what keeps it out of the entry's name:
    ///
    /// - `spirv_postprocess.rs`, the whole file but its tests, and `lower`, `compile_scratch_paths`,
    ///   `fixup_spirv_barriers`, `tool_command` and `run_tool` of `lib.rs`. They are covered by [`codegen_source_hash`]
    ///   alone, so none may name another poot crate, nor a `crate::` or `super::` path (which can lead into a module
    ///   that does). This test reads them.
    /// - Two values come from other crates and are not in the source hash. `CodegenTarget::llc_args` (it reaches
    ///   `poot-target` for an AMD arch's `mcpu`) is in the epoch as its text (`flags=`), and `capability` is in the
    ///   kernel id as its text. A change to either moves the name; a test reads neither.
    ///
    /// Mutations (each observed red): add `use poot_tensor as _;` to the non-test code of `spirv_postprocess.rs`,
    /// also below an earlier `#[cfg(test)] use std as _;`; call `poot_tensor::float::e4m3fn_to_f32(0)` in `lower`.
    #[test]
    fn what_runs_after_emission_calls_no_other_poot_crate() {
        let postprocess = source_of("spirv_postprocess.rs");
        let lib = source_of("lib.rs");
        let mut checked = vec![(
            "spirv_postprocess.rs".to_owned(),
            without_the_tests_module(&postprocess),
        )];
        for name in [
            "lower",
            "compile_scratch_paths",
            "fixup_spirv_barriers",
            "tool_command",
            "run_tool",
        ] {
            checked.push((format!("lib.rs `{name}`"), function_of(&lib, name)));
        }
        for (what, code) in checked {
            let outside = reaching_out(code);
            assert!(
                outside.is_empty(),
                "{what} runs after emission and only this crate's source hash covers it, but it reaches out: {outside:?}"
            );
        }
    }

    /// The guard reads what it claims to: the file's code beside a `#[cfg(test)]` item, a `crate::` path, and a
    /// function of `lib.rs`, and not its tests module or its comments.
    #[test]
    fn the_guard_reads_all_code_but_the_tests_module() {
        let file = "use std::fmt;\n#[cfg(test)]\nuse std as _;\nuse poot_tensor as _;\nfn f() {}\n\n#[cfg(test)]\nmod tests {\n    use poot_tensor as _;\n}\n";
        let code = without_the_tests_module(file);
        assert_eq!(reaching_out(code), ["use poot_tensor as _;"]);
        assert!(!code.contains("mod tests"));
        assert_eq!(
            reaching_out(
                "let a = crate::emit::f();\nlet b = super::g();\n// poot_tensor::x\nlet c = \"__poot_no_contract\";"
            ),
            ["let a = crate::emit::f();", "let b = super::g();"]
        );
        let lib =
            "fn a() {\n    1\n}\n\nfn lower(x: u8) {\n    poot_tensor::f();\n}\n\nfn b() {}\n";
        assert_eq!(
            function_of(lib, "lower"),
            "fn lower(x: u8) {\n    poot_tensor::f();\n}\n"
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
