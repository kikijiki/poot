#!/usr/bin/env python3
"""Fail when crate sources, manifests or docs name an API the code no longer has.

Two kinds of stale citations are caught, with no history exemption (a comment line saying
"deleted" or "gone" does not excuse a dangling name):

1. Known deleted names (`DELETED`: `Runner`, `GpuExecutor`, `run_resident_kv*`, `run_prefill`,
   `trace_batched_shared_pool_decode`, `POOT_SPEC_*`) in crate sources, manifests and markdown,
   plus every spelling of the deleted `split` matmul precision (`SPLIT_PRECISION`) across all
   tracked sources, scripts, benchmarks, docs and public pages. The matmul precision setting is
   `exact`, `narrow`, or `q8_1` (the `split` precision was deleted).
2. Generic identifier check on comments and doc comments in `crates/*.rs`, `crates/*.md`, and
   `benchmarks/*.rs`: every backticked code identifier, path, or call span (`foo_bar`, `FooBar`,
   `a::b::c`, `poot-crate::item`, `SCREAMING_CONST`, `foo(...)`), including `//` comments inside
   fenced doc blocks, and every bare multi-hump CamelCase name (`FooRunner`) must appear in tracked
   non-comment source code, match a deterministic external/ISA/C-ABI prefix, or appear in
   `scripts/crates-stale-names.allow` (external references, hardware terms and proper nouns only,
   never poot-internal names).

Run with no arguments to scan the tracked sources; `--self-test` proves the rules on synthetic input.
"""
import os
import re
import subprocess
import sys

DELETED = re.compile(
    r"\b(Runner|GpuExecutor|run_resident_kv\w*|run_prefill|trace_batched_shared_pool_decode|POOT_SPEC_\w+)\b"
)

# The deleted `split` matmul precision: its types, its policy name and the phrases that listed it beside
# the remaining settings (`exact`, `narrow`, `q8_1`). `split` is also a word elsewhere (split-KV, a split
# key, a tensor-parallel split), so only the spellings of the precision are matched.
SPLIT_PRECISION = re.compile(
    r"\b(?:Matmul|Operand)Precision::Split\b"
    r"|`Split\((?:bf16|f16)"
    r"|\bsplit\((?:bf16|f16)\)"
    r"|\bnarrow(?:ed)?`? (?:or|and) `?split\b(?!-)"
    r"|\bexact\|split\|narrow\b|\bexact, split\b|\bsplit, narrow\b"
    r"|--matmul-precision[ =]\W?split\b"
    r"|\bsplit (?:policy|precision)\b"
    r"|\b(?:or|and) `split`"
    r"|\(or split\)|\bexact or split\b|\bexact/split/narrow\b|`exact`, `split` or `narrow`"
    r"|\bhi \+ lo\b"
    r"|`?\bSplit`? policy\b"
)

IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
BACKTICK_ID_RE = re.compile(
    r"`((?:[A-Za-z_][A-Za-z0-9_-]*::)?[A-Za-z_][A-Za-z0-9_:]*)(?:\([^`]*\))?`"
)
CAMEL_CASE_RE = re.compile(r"\b[A-Z][a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+\b")
POOT_PATH_RE = re.compile(r"\bpoot[-_][a-z0-9_-]+(?:::[A-Za-z_][A-Za-z0-9_]*)+")
URL_RE = re.compile(r"https?://\S+")
BACKTICK_SPAN_RE = re.compile(r"`[^`]*`")

# Deterministic external namespaces (C ABI, SPIR-V opcodes, Vulkan, HSA, Level Zero, CUDA, HIP,
# OpenCL, XRT, dynamic libraries, LLVM/OCML intrinsics, GPU ISA mnemonics, ggml/llama.cpp).
EXTERNAL_IDENT = re.compile(
    r"^(?:"
    r"u?int(?:8|16|32|64)_t|size_t|ssize_t|ptrdiff_t|uintptr_t|intptr_t|intmax_t|uintmax_t|bool_t"
    r"|RLIMIT_[A-Z0-9_]+|SO_[A-Z0-9_]+|S_IS[A-Z]+"
    r"|Op[A-Z][A-Za-z0-9_]*"
    r"|VK_[A-Za-z0-9_]+|Vk[A-Z][A-Za-z0-9_]*|vk[A-Z][A-Za-z0-9_]*"
    r"|hsa_[a-z0-9_]+|HSA_[A-Z0-9_]+"
    r"|ze_[a-z0-9_]+|ZE_[A-Z0-9_]+"
    r"|cu[A-Z][A-Za-z0-9_]*|CU_[A-Z0-9_]+|CUDA_[A-Z0-9_]+|CU[a-z][A-Za-z0-9_]*|cuda[A-Z][A-Za-z0-9_]*"
    r"|hip[A-Z][A-Za-z0-9_]*|HIP_[A-Z0-9_]+"
    r"|cl_[a-z0-9_]+|CL_[A-Z0-9_]+"
    r"|xrt_[a-z0-9_]+|XRT_[A-Z0-9_]+|AMDXDNA_[A-Z0-9_]+|ERT_CMD_[A-Z0-9_]+"
    r"|SQLITE_[A-Z0-9_]+"
    r"|lib[a-z0-9_]+"
    r"|llvm_[a-z0-9_]+|__ocml_[a-z0-9_]+|__builtin_[a-z0-9_]+"
    r"|(?:s|v|ds|flat|global|buffer|tbuffer|smem|wmma|mma|ldmatrix|stmatrix|cp_async|bar|membar)_[a-z0-9_]+"
    r"|v[0-9]+_[a-z0-9_]+"
    r"|(?:PT|STT)_AMDGPU_[A-Z0-9_]+"
    r"|ggml_[a-z0-9_]+|GGML_[A-Z0-9_]+|llama_[a-z0-9_]+|LLAMA_[A-Z0-9_]+|llm_graph_[a-z0-9_]+|block_q[0-9A-Za-z_]+"
    r"|dequantize_row_[A-Za-z0-9_]+|quantize_row_[A-Za-z0-9_]+"
    r"|[A-Z]x[A-Z](?:x[A-Z])*"
    r")$"
)

RUST_KEYWORDS = frozenset(
    {
        "crate", "self", "super", "Self", "std", "core", "alloc", "pub", "fn", "let", "mut",
        "struct", "enum", "trait", "impl", "mod", "use", "const", "static", "async", "await",
        "where", "type", "for", "in", "if", "else", "match", "loop", "while", "return", "break",
        "continue", "true", "false", "as", "ref", "dyn", "move", "unsafe", "extern",
        "compile_fail", "no_run", "should_panic", "ignore", "cfg", "test", "allow", "deny",
        "warn", "clippy", "rustdoc", "rustc", "miri",
    }
)

EXTERNAL_CRATES = frozenset(
    {
        "std", "core", "alloc", "clippy", "rustdoc", "wgpu", "ash", "serde", "serde_json",
        "tokio", "axum", "clap", "tracing", "thiserror", "anyhow", "bytemuck", "rayon",
        "rustc_public", "libc", "nix", "regex", "tempfile", "http", "hyper", "reqwest",
    }
)

ALLOW_PATH = "scripts/crates-stale-names.allow"


def strip_c_rust_comments(text, rust_raw_strings=True):
    """Return `text` with `//` and `/* ... */` comments stripped while preserving string literals."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i + 2)
            if end == -1:
                break
            out.append("\n")
            i = end + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if rust_raw_strings and text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue
        if rust_raw_strings and c == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            j = i + 1
            while j < n and text[j] == "#":
                j += 1
            if j < n and text[j] == '"':
                hashes = j - (i + 1)
                closing = '"' + ("#" * hashes)
                end = text.find(closing, j + 1)
                if end != -1:
                    out.append(text[i : end + len(closing)])
                    i = end + len(closing)
                    continue
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append(text[i:j])
            i = j
            continue
        if c == "'" and i + 1 < n:
            if text[i + 1] == "\\":
                j = i + 2
                while j < n and text[j] != "'":
                    j += 1
                if j < n:
                    out.append(text[i : j + 1])
                    i = j + 1
                    continue
            elif i + 2 < n and text[i + 2] == "'":
                out.append(text[i : i + 3])
                i += 3
                continue
        out.append(c)
        i += 1
    return "".join(out)


def trailing_comment(line):
    """Return the trailing `//...` comment of a Rust line outside string literals, or None."""
    i = 0
    n = len(line)
    while i < n:
        c = line[i]
        if c == '"':
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                elif line[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if c == "'" and i + 1 < n:
            if line[i + 1] == "\\":
                i += 2
                while i < n and line[i] != "'":
                    i += 1
                i += 1
                continue
            if i + 2 < n and line[i + 2] == "'":
                i += 3
                continue
        if c == "/" and i + 1 < n and line[i + 1] == "/":
            if i >= 2 and line[i - 1] == ":" and line[i - 2].isalpha():
                i += 2
                continue
            return line[i + 2 :]
        i += 1
    return None


def load_allowlist(path=ALLOW_PATH):
    """Load allowed external/reference tokens from `path`, one token per non-comment line."""
    if not os.path.exists(path):
        return set()
    allowed = set()
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            allowed.add(line)
    return allowed


def build_corpus(source_files=None):
    """Collect every identifier present in tracked non-comment source code and `.rs` file stems."""
    if source_files is None:
        source_files = [
            f
            for f in subprocess.run(
                [
                    "git", "ls-files", "-z", "--",
                    "crates/*.rs", "crates/*.cpp", "crates/*.c", "crates/*.h", "crates/*.py",
                    "benchmarks/*.rs", "benchmarks/*.py", "benchmarks/*.sh", "benchmarks/*.toml",
                    "scripts/*.py", "scripts/*.sh", "justfile", "Cargo.toml", "crates/*/Cargo.toml",
                    "flake.nix",
                ],
                capture_output=True,
                check=True,
            ).stdout.decode().split("\0")
            if f
        ]
    corpus = set()
    for path in source_files:
        if path == "scripts/crates-stale-names.py":
            continue
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if path.endswith(".rs"):
            stripped = strip_c_rust_comments(text, rust_raw_strings=True)
            base = path.rsplit("/", 1)[-1]
            corpus.add(base[:-3])
        elif path.endswith((".cpp", ".c", ".h")):
            stripped = strip_c_rust_comments(text, rust_raw_strings=False)
        else:
            stripped = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        corpus.update(IDENT_RE.findall(stripped))
        if path.endswith("/Cargo.toml"):
            m = re.search(r'^name\s*=\s*"([^"]+)"', text, re.MULTILINE)
            if m:
                corpus.add(m.group(1).replace("-", "_"))
    return corpus


def scan_pattern(lines, pattern=DELETED):
    """Yield (line number, text) for every line matching `pattern` (no history exemption)."""
    for i, line in enumerate(lines):
        if pattern.search(line):
            yield i + 1, line.strip()


def _is_known_token(token, corpus, allow):
    return (
        token in corpus
        or token in RUST_KEYWORDS
        or token in allow
        or bool(EXTERNAL_IDENT.match(token))
    )


def _check_ident_expr(raw, corpus, allow):
    """Return True if `raw` (a backticked identifier or path) is stale."""
    if raw in allow:
        return False
    clean = raw[:-2] if raw.endswith("()") else raw
    if clean in allow:
        return False
    parts = [seg for seg in clean.split("::") if seg] if "::" in clean else [clean]
    if not parts or parts[0] in EXTERNAL_CRATES:
        return False
    is_path = len(parts) > 1
    for idx, part in enumerate(parts):
        check_part = part.replace("-", "_") if (is_path and idx == 0 and "-" in part) else part
        if _is_known_token(check_part, corpus, allow):
            continue
        if not is_path and len(part) < 4:
            continue
        is_camel = bool(CAMEL_CASE_RE.fullmatch(part))
        is_snake_or_const = "_" in part and any(c.isalpha() for c in part)
        if is_path or is_camel or is_snake_or_const:
            return True
    return False


def scan_identifiers(path, lines, corpus, allow=frozenset()):
    """Yield (line number, token, line text) for dangling identifiers in comments or markdown."""
    is_md = path.endswith(".md")
    in_fence = False
    in_compile_fail = False
    for lineno, line in enumerate(lines, 1):
        if is_md:
            stripped = line.lstrip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            comment = line
        else:
            stripped = line.lstrip()
            if stripped.startswith("//"):
                body = stripped[2:]
                if body.startswith(("/", "!")):
                    body = body[1:]
                fence_s = body.strip()
                if fence_s.startswith("```"):
                    if not in_fence:
                        in_fence = True
                        in_compile_fail = "compile_fail" in fence_s
                    else:
                        in_fence = False
                        in_compile_fail = False
                    continue
                if in_fence:
                    seen_in_fence = set()
                    if in_compile_fail:
                        for m in POOT_PATH_RE.finditer(body):
                            tok = m.group(0)
                            if tok not in seen_in_fence and _check_ident_expr(tok, corpus, allow):
                                seen_in_fence.add(tok)
                                yield lineno, tok, line.strip()
                    comment = trailing_comment(body)
                    if comment is None:
                        continue
                else:
                    comment = body
            else:
                in_fence = False
                in_compile_fail = False
                comment = trailing_comment(line)
                if comment is None:
                    continue

        seen_on_line = set()
        for m in BACKTICK_ID_RE.finditer(comment):
            raw = m.group(1)
            if raw not in seen_on_line and _check_ident_expr(raw, corpus, allow):
                seen_on_line.add(raw)
                yield lineno, raw, line.strip()

        prose = URL_RE.sub(" ", BACKTICK_SPAN_RE.sub(" ", comment))
        for m in CAMEL_CASE_RE.finditer(prose):
            tok = m.group(0)
            if tok not in seen_on_line and not _is_known_token(tok, corpus, allow):
                seen_on_line.add(tok)
                yield lineno, tok, line.strip()


def self_test():
    stale = [
        "//! Runs `run_resident_kv` on the device.",
        "let r = Runner::new();",
        'description = "twin of GpuExecutor"',
    ]
    history = [
        "// `GpuExecutor::run` was deleted;",
        "// the deleted `run_prefill` zero-seeded state.",
    ]
    assert list(scan_pattern(["// the old note.", "// `GpuExecutor::run` hit the cache."])), "stale comment must fail"
    assert list(scan_pattern(["`Runner` owns the weights."])), "markdown is scanned"
    assert list(scan_pattern(stale[:1])), "a current-tense doc comment must fail"
    assert list(scan_pattern(stale[1:2])), "code must fail"
    assert list(scan_pattern(stale[2:])), "a manifest line must fail"
    assert len(list(scan_pattern(history))) == 2, "historical narration of deleted names must fail (no exemption)"
    assert list(scan_pattern(["let a = 1; // Runner", "// plain"])), "a trailing comment fails"

    # Generic identifier scanner + SC-001 (POOT-1255).
    sample_code = strip_c_rust_comments(
        """
        // `OnlyInComment` and `only_in_comment` live only in a comment.
        pub struct LiveEngine;
        pub fn live_step() { let _ = "http://example.com//not_a_comment"; }
        """
    )
    corpus = set(IDENT_RE.findall(sample_code))
    assert "LiveEngine" in corpus and "live_step" in corpus
    assert "OnlyInComment" not in corpus and "only_in_comment" not in corpus

    # SC-001: fixture comment `was FooRunner, deleted` (FooRunner exists nowhere in code) MUST FAIL.
    sc001_bare = list(scan_identifiers("x.rs", ["// was FooRunner, deleted"], corpus))
    assert sc001_bare and sc001_bare[0][1] == "FooRunner", "SC-001: `// was FooRunner, deleted` must fail"
    sc001_bt = list(scan_identifiers("x.rs", ["// was `FooRunner`, deleted"], corpus))
    assert sc001_bt and sc001_bt[0][1] == "FooRunner", "SC-001: `// was `FooRunner`, deleted` must fail"

    # Generic stale identifiers in comments fail (snake_case, SCREAMING_SNAKE_CASE, CamelCase,
    # path, hyphenated crate path, call with args, POOT_*, comment-only, compile_fail, fenced doc comments).
    for line in [
        "// calls `deleted_helper` here",
        "/// See [`DeletedType`] for details.",
        "/// Uses `crate::old_mod::live_step`.",
        "/// Calls `poot-foo::dead_fn` here.",
        "// set `POOT_DELETED_KNOB` to 1",
        "// uses `DEAD_POOT_CONST` here",
        "// uses `CURVE_DELETED_CONST` here",
        "// avoid `dead_call(Vec::new())` here",
        "// mentions `OnlyInComment` from a comment",
        "// mentions `only_in_comment` from a comment",
        "let x = 1; // stale `deleted_trailing_fn`",
    ]:
        assert list(scan_identifiers("x.rs", [line], corpus)), f"dangling identifier must fail: {line}"

    # Benchmark-style path (`benchmarks/*.rs`) is scanned identically to crate sources.
    bench_stale = list(scan_identifiers("benchmarks/runners/poot/src/main.rs", ["/// advanced by `dead_bench_helper`."], corpus))
    assert bench_stale and bench_stale[0][1] == "dead_bench_helper", "benchmarks/*.rs comment must fail"

    fenced_doc_comment = [
        "/// ```ignore",
        "/// let _ = live_step();",
        "/// // uses `dead_fenced_helper` inside a fenced doc block",
        "/// ```",
    ]
    fenced_hits = list(scan_identifiers("x.rs", fenced_doc_comment, corpus))
    assert fenced_hits and fenced_hits[0][1] == "dead_fenced_helper", "fenced doc `//` comment must be scanned"

    tombstone = [
        "/// ```compile_fail",
        "/// use poot_demo::DeletedApi;",
        "/// ```",
    ]
    assert list(scan_identifiers("x.rs", tombstone, corpus)), "compile_fail tombstone citing missing poot path must fail"

    # Live code identifiers, external/ISA/stdlib tokens, and allowlisted names pass.
    for line in [
        "/// Calls `live_step` on `LiveEngine`.",
        "// Uses `uint32_t`, `OpMemoryBarrier`, `VK_EXT_subgroup_size_control`, `std::mem::size_of`.",
        "// Uses `CUdevice`, `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`, `CUDA_ERROR_INVALID_VALUE`.",
        "// See https://example.com/CamelCasePath for details.",
        'let url = "https://example.com/FooRunner"; // `live_step`',
    ]:
        assert not list(scan_identifiers("x.rs", [line], corpus)), f"valid comment must pass: {line}"
    assert not list(scan_identifiers("x.rs", ["// `ExternalRef`"], corpus, allow=frozenset({"ExternalRef"})))

    # SPLIT_PRECISION checks (no history exemption).
    split_stale = [
        "const SPLIT: OperandPrecision = OperandPrecision::Split(FragmentDtype::F16);",
        "let policy = MatmulPrecision::Split;",
        "One driver-wide policy, `--matmul-precision exact|split|narrow`, is a permission.",
        "| `--matmul-precision POLICY` | `narrow` | `exact`, `narrow` or `split` (hi + lo parts of that dtype).",
        "- `Split(bf16 | f16)`: an f32 operand enters as a high and a low part of that dtype.",
        "A narrowed or split op runs on a matrix unit only.",
        "poot-serve --matmul-precision split model",
        "A `Split` policy gives `Split` contractions on a matrix unit.",
        "A contraction that reads its operands narrowed (or split).",
        "Run it with exact or split.",
        "The value is `exact`, `split` or `narrow`.",
        "The policy is exact/split/narrow.",
        "// `--matmul-precision split` was deleted; it is an unknown value now.",
    ]
    for line in split_stale:
        assert list(scan_pattern([line], SPLIT_PRECISION)), f"the split precision must be flagged: {line}"
        assert list(scan_pattern(["// " + line], SPLIT_PRECISION)), f"comment citing split precision must fail: {line}"

    # Words that are not the precision: split-KV, a split key, a tensor-parallel split, current settings.
    split_fine = [
        "AttentionSchedule::SplitKv { lanes, splits, .. } => splits,",
        "KeyLayout::Split { shared_dim } => shared_dim,",
        "every split operand splits the output on one axis",
        "narrow and split-KV schedules are exact",
        "`exact`, `narrow` or `q8_1`",
    ]
    for line in split_fine:
        assert not list(scan_pattern([line], SPLIT_PRECISION)), f"not the split precision: {line}"
    print("crates-stale-names: self-test ok")


def git_ls_files(pathspecs):
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *pathspecs], capture_output=True, check=True
    ).stdout.decode()
    return [p for p in out.split("\0") if p]


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    bad = 0
    for pathspecs, pattern, label in (
        (["crates/*.rs", "crates/*.toml", "crates/*.md"], DELETED, "deleted name cited"),
        (
            [
                "crates/*.rs", "crates/*.toml", "crates/*.md", "benchmarks/*.rs", "benchmarks/*.py",
                "benchmarks/*.md", "benchmarks/*.toml", "benchmarks/*.sh", "scripts/*.sh", "scripts/*.py",
                "scripts/ptx-pod-lane", "website/docs/*.md", "website/docs/*.mdx", "website/src/*.tsx",
                "website/src/*.ts", "README.md", "justfile",
            ],
            SPLIT_PRECISION,
            "deleted split precision cited",
        ),
    ):
        for path in git_ls_files(pathspecs):
            if path == "scripts/crates-stale-names.py":
                continue
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
            for number, text in scan_pattern(lines, pattern):
                print(f"{path}:{number}: {label}: {text}")
                bad += 1

    corpus = build_corpus()
    allow = load_allowlist()
    for path in git_ls_files(["crates/*.rs", "crates/*.md", "benchmarks/*.rs"]):
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        for number, token, text in scan_identifiers(path, lines, corpus, allow):
            print(f"{path}:{number}: dangling identifier `{token}`: {text}")
            bad += 1

    if bad:
        print(f"crates-stale-names: {bad} stale citation(s)")
        sys.exit(1)
    print("crates-stale-names: ok")


if __name__ == "__main__":
    main()
