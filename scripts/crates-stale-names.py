#!/usr/bin/env python3
"""Fail when crate sources or manifests name an API the code no longer has.

The executor-contract work deleted `Runner`, `GpuExecutor`, `run_resident_kv`, `run_prefill`,
`trace_batched_shared_pool_decode` and the `POOT_SPEC_*` variables, but crate descriptions, doc comments and test
messages kept naming them as if they were current. A deleted name may stay only on a comment line that says it is
deleted or gone (a historical note); in code, strings or manifests it is always a leftover.

A comment line must say so itself ("deleted", "gone", ...) - one such word elsewhere in the block does not excuse it.

The matmul precision setting is `exact` or `narrow` and nothing else (POOT-1706). The `split` value (an operand
entering as a high and a low part of the fragment dtype), the `Split` precision of an op and the `split` policy of
`--matmul-precision` were deleted, so the spellings of them are scanned in every tracked source, script, benchmark,
document and public page, not only in the crates.

Run with no arguments to scan the tracked sources; `--self-test` proves the rules on synthetic input.
"""
import re
import subprocess
import sys

DELETED = re.compile(
    r"\b(Runner|GpuExecutor|run_resident_kv\w*|run_prefill|trace_batched_shared_pool_decode|POOT_SPEC_\w+)\b"
)
# A comment line (or markdown line) that says in the same line that the name is gone is history, not a claim that
# the name exists.
HISTORY = re.compile(
    r"delet|\bgone\b|no longer|removed|pre-contract|pre-549|never existed|does not exist|There is no",
    re.IGNORECASE,
)
COMMENT = re.compile(r"^\s*(//|#)")
# The deleted `split` matmul precision: its types, its policy name and the phrases that listed it beside the two
# settings that remain. `split` is also a word elsewhere (split-KV, a split key, a tensor-parallel split), so only the
# spellings of the precision are matched.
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


def scan(path, lines, deleted=DELETED):
    """Yield (line number, text) for each deleted name that is not on a historical comment line."""
    for i, line in enumerate(lines):
        match = deleted.search(line)
        if not match:
            continue
        # Position of a trailing `//` comment, when the line is not a comment line itself.
        trailing = re.search(r"(?<!:)//", line)
        in_comment = (
            path.endswith(".md")
            or bool(COMMENT.match(line))
            or (trailing is not None and trailing.start() < match.start())
        )
        if not in_comment:
            yield i + 1, line.strip()
            continue
        if not HISTORY.search(line):
            yield i + 1, line.strip()


def self_test():
    stale = ["//! Runs `run_resident_kv` on the device.", "let r = Runner::new();", 'description = "twin of GpuExecutor"']
    history = ["// `GpuExecutor::run` was deleted;", "// the deleted `run_prefill` zero-seeded state."]
    assert list(scan("x.rs", ["// the old note.", "// `GpuExecutor::run` hit the cache."])), "history is per line"
    assert list(scan("x.md", ["`Runner` owns the weights."])), "markdown is scanned"
    assert list(scan("x.rs", stale[:1])), "a current-tense doc comment must fail"
    assert list(scan("x.rs", stale[1:2])), "code must fail"
    assert list(scan("x.toml", stale[2:])), "a manifest line must fail"
    assert not list(scan("x.rs", history)), "a historical comment line must pass"
    assert list(scan("x.rs", ["let a = 1; // Runner", "// plain"])), "a trailing comment without history fails"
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
    ]
    for line in split_stale:
        assert list(scan("x.md", [line], SPLIT_PRECISION)), f"the split precision must be flagged: {line}"
        assert list(scan("x.rs", ["// " + line], SPLIT_PRECISION)), f"a comment that cites it as current fails: {line}"
    # Words that are not the precision: split-KV, a split key, a tensor-parallel split, a file split in two.
    split_fine = [
        "AttentionSchedule::SplitKv { lanes, splits, .. } => splits,",
        "KeyLayout::Split { shared_dim } => shared_dim,",
        "every split operand splits the output on one axis",
        "narrow and split-KV schedules are exact",
        "`exact` or `narrow`",
        "// `--matmul-precision split` was deleted; it is an unknown value now.",
    ]
    for line in split_fine:
        assert not list(scan("x.rs", [line], SPLIT_PRECISION)), f"not the split precision: {line}"
    print("crates-stale-names: self-test ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    bad = 0
    for pathspecs, deleted in (
        (["crates/*.rs", "crates/*.toml", "crates/*.md"], DELETED),
        (
            [
                "crates/*.rs", "crates/*.toml", "crates/*.md", "benchmarks/*.rs", "benchmarks/*.py", "benchmarks/*.md",
                "benchmarks/*.toml", "benchmarks/*.sh", "scripts/*.sh", "scripts/*.py", "scripts/ptx-pod-lane",
                "website/docs/*.md", "website/docs/*.mdx", "website/src/*.tsx", "website/src/*.ts", "README.md",
                "justfile",
            ],
            SPLIT_PRECISION,
        ),
    ):
        files = subprocess.run(
            ["git", "ls-files", "-z", "--", *pathspecs], capture_output=True, check=True
        ).stdout.decode().split("\0")
        for path in filter(None, files):
            if path == "scripts/crates-stale-names.py":
                continue
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
            for number, text in scan(path, lines, deleted):
                print(f"{path}:{number}: deleted name still cited as current: {text}")
                bad += 1
    if bad:
        print(f"crates-stale-names: {bad} stale citation(s)")
        sys.exit(1)
    print("crates-stale-names: ok")


if __name__ == "__main__":
    main()
