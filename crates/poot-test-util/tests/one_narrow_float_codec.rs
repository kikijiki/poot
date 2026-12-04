//! One host rounding function per narrow float format (POOT-1242, R2-L05-008): the F16, BF16 and E4M3FN
//! codecs live in `poot-tensor`'s `float` module, and every other host reader calls them. A scan over the
//! Rust sources under `crates/` and `benchmarks/` finds a second definition by either of two marks: a scalar
//! function over an `f32`, returning bits or an `f32`, whose name holds one of [`FORMAT_WORDS`], or a line
//! spelling one of the [`IDIOMS`].
//!
//! What the scan holds is the rounding functions. It does not show that no other decoder exists: a decoder
//! takes bits, so the name rule skips it, and the idioms find only a decoder written with the same
//! expression as the codec's.
//!
//! Device code is not a host codec and is not matched by name: a `#[kernel]` body and a kernel-IR or LLVM
//! emitter build the rounding as instructions, and no function of theirs takes an `f32` to round.

use std::path::{Path, PathBuf};

/// The one home, relative to the workspace root.
const CODEC: &str = "crates/poot-tensor/src/float.rs";

/// The rounding functions the codec defines: one per format.
const ROUND: &[&str] = &["f32_to_bf16", "f32_to_e4m3fn", "f32_to_f16"];

/// What a function that rounds to a narrow format is named with.
const FORMAT_WORDS: &[&str] = &["f16", "bf16", "fp16", "e4m3", "fp8", "half"];

/// A line that spells one of these re-implements a codec: the BF16 ties-to-even bias, and the F16 and E4M3FN
/// decoders' exponent rebias into an f32.
const IDIOMS: &[&str] = &[
    "0x7fff + ((",
    "(exponent + 112) << 23",
    "(exponent + 120) << 23",
];

/// Matches that are not a host codec, each with why: `(file, function or idiom)`.
const NOT_A_CODEC: &[(&str, &str, &str)] = &[
    (
        "crates/poot-kernelgen/tests/emit_bf16_cast.rs",
        "amdgcn_f32_to_bf16",
        "interprets the AMDGPU LLVM IR the cast kernel emits: the subject under test, not a codec",
    ),
    (
        "crates/poot-eval/src/tests/cast_quant_norm_rope.rs",
        "0x7fff + ((",
        "the cast row's independent reference: comparing the codec with itself would hold by construction",
    ),
    (
        "crates/poot-performance-bank/src/runner.rs",
        "0x7fff + ((",
        "the performance bank's f64 reference, which shares no code with the engine it checks",
    ),
    (
        "crates/pootc/kernels/packed/packed_e4m3_row_gather.rs",
        "(exponent + 120) << 23",
        "a device kernel: it runs on the GPU and cannot call a host crate",
    ),
];

fn rust_sources(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![root.join("crates"), root.join("benchmarks")];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir)
            .expect("a source directory reads")
            .flatten()
        {
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().is_none_or(|name| name != "target") {
                    pending.push(path);
                }
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// The names of the functions `text` defines that round an `f32` to a narrow format: named for a format,
/// taking an `f32` and returning its bits or the rounded value.
fn rounding_functions(text: &str) -> Vec<String> {
    let code: String = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut found = Vec::new();
    for definition in code.split("fn ").skip(1) {
        let name: String = definition
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if !FORMAT_WORDS.iter().any(|word| name.contains(word)) {
            continue;
        }
        let Some(signature) = definition.split('{').next() else {
            continue;
        };
        let Some((parameters, returned)) = signature.split_once("->") else {
            continue;
        };
        let takes_f32 = parameters
            .split([',', ')'])
            .any(|parameter| parameter.trim_end().ends_with(": f32"));
        if takes_f32 && ["u8", "u16", "u32", "f32"].contains(&returned.trim()) {
            found.push(name);
        }
    }
    found
}

/// Every mark of a codec in `text`: its rounding functions, then the idioms its non-comment lines spell.
fn codec_marks(text: &str) -> Vec<String> {
    let mut found = rounding_functions(text);
    for idiom in IDIOMS {
        if text
            .lines()
            .any(|line| !line.trim_start().starts_with("//") && line.to_lowercase().contains(idiom))
        {
            found.push((*idiom).to_string());
        }
    }
    found
}

/// Mutation: add a copy of any of the three rounding functions (under its own or another narrow-format name)
/// to any other source file; this row names the file and the copy.
#[test]
fn each_narrow_float_format_has_one_codec() {
    let root = poot_test_util::repo_root();
    let this = Path::new("crates/poot-test-util/tests/one_narrow_float_codec.rs");
    let mut copies = Vec::new();
    let mut allowed = Vec::new();
    for path in rust_sources(&root) {
        let relative = path.strip_prefix(&root).expect("under the root");
        if relative == this || relative == Path::new(CODEC) {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a source file reads");
        for mark in codec_marks(&text) {
            let shown = relative.display().to_string();
            match NOT_A_CODEC
                .iter()
                .find(|(file, what, _)| *file == shown && *what == mark)
            {
                Some(row) => allowed.push((row.0, row.1)),
                None => copies.push(format!("{shown}: `{mark}`")),
            }
        }
    }
    assert!(
        copies.is_empty(),
        "{} narrow-float codec cop(ies) outside {CODEC}:\n  {}",
        copies.len(),
        copies.join("\n  ")
    );
    for (file, what, _) in NOT_A_CODEC {
        assert!(
            allowed.contains(&(*file, *what)),
            "stale row: {file} no longer spells `{what}`"
        );
    }
    let codec = std::fs::read_to_string(root.join(CODEC)).expect("the codec reads");
    let mut defined = rounding_functions(&codec);
    defined.retain(|name| name.starts_with("f32_to_"));
    defined.sort();
    assert_eq!(
        defined, ROUND,
        "{CODEC} defines each rounding function once"
    );
}

/// The scan finds a copy by its signature and by its body, and skips kernel builders and comments.
#[test]
fn the_codec_scan_finds_a_copy_by_name_or_idiom() {
    assert_eq!(
        codec_marks("pub fn round_to_f16(x: f32) -> f32 {\n}\n"),
        ["round_to_f16"]
    );
    assert_eq!(
        codec_marks("fn fp8_encode(\n    format: F,\n    value: f32,\n) -> u32 {\n}\n"),
        ["fp8_encode"]
    );
    assert_eq!(
        codec_marks(
            "fn n(b: u32) -> u16 {\n    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16\n}\n"
        ),
        ["0x7fff + (("]
    );
    assert_eq!(
        codec_marks("pub fn cast_f32_to_bf16(name: &str) -> Body {\n}\n// 0x7fff + ((\n"),
        Vec::<String>::new()
    );
}
