#!/usr/bin/env python3
"""Argument-list gate (POOT-1670): what may keep a `clippy::too_many_arguments` allow in production code.

Two arguments of one type next to each other are a swap no compiler sees. A long signature may keep the lint off
only when no such pair exists, and it says why. Over every file cargo compiles in the workspace, outside test code
(as `check-source-layout.py` defines it: `dead_pub.load_workspace`, and the crates only dev-dependencies take):

  * the attribute is on the one function it excuses: no `#![..]`, and none on a module, impl or other item, which
    would excuse signatures nobody has written yet;
  * it states a non-empty `reason`;
  * no two adjacent parameters of that signature have the same type. A tuple or array pattern counts as its
    elements, so `(rows, cols): (usize, usize)` and `[q, k]: [Local; 2]` are adjacent pairs. Types are compared as
    written, lifetimes and array lengths aside;
  * no wider allow hides the lint: neither `clippy::all` nor `clippy::complexity`, in an attribute or in a
    manifest's lint table, and no `clippy.toml` raises the threshold.

There is no allow-list. Give a signature that fails a parameter struct with named fields.

Usage: check-argument-allows.py [--root DIR]   check the workspace; exit 1 on a finding
       check-argument-allows.py --self-test    run the built-in fixtures
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "dead-pub"))

import dead_pub  # noqa: E402

LINT = "too_many_arguments"
WIDER = ("all", "complexity")
QUALIFIERS = {"pub", "const", "async", "unsafe", "extern", "default"}
OPEN = {"(": ")", "[": "]", "{": "}", "<": ">"}


def closing(toks: list[dead_pub.Tok], open_i: int) -> int:
    """The index of the bracket closing toks[open_i]. `->` and `=>` are single tokens, so `<` and `>` pair up in a
    type position."""
    opener, closer = toks[open_i].text, OPEN[toks[open_i].text]
    depth = 0
    for i in range(open_i, len(toks)):
        if toks[i].kind != "p":
            continue
        if toks[i].text == opener:
            depth += 1
        elif toks[i].text == closer:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unclosed {opener} at line {toks[open_i].line}")


def split_top(toks: list[dead_pub.Tok], sep: str) -> list[list[dead_pub.Tok]]:
    """`toks` split at each `sep` outside every bracket. Empty pieces (a trailing comma) are dropped."""
    pieces: list[list[dead_pub.Tok]] = [[]]
    depth = 0
    for tok in toks:
        if tok.kind == "p" and tok.text in OPEN:
            depth += 1
        elif tok.kind == "p" and tok.text in OPEN.values():
            depth -= 1
        if depth == 0 and tok.kind == "p" and tok.text == sep:
            pieces.append([])
        else:
            pieces[-1].append(tok)
    return [piece for piece in pieces if piece]


def pattern_and_type(param: list[dead_pub.Tok]) -> tuple[list[dead_pub.Tok], list[dead_pub.Tok]] | None:
    """A parameter split at its `:`, skipping `::`. None for a `self` receiver."""
    depth = 0
    i = 0
    while i < len(param):
        text = param[i].text if param[i].kind == "p" else ""
        if text in OPEN:
            depth += 1
        elif text in OPEN.values():
            depth -= 1
        elif text == ":" and depth == 0:
            if i + 1 < len(param) and param[i + 1].text == ":":
                i += 2
                continue
            return param[:i], param[i + 1 :]
        i += 1
    return None


def render(toks: list[dead_pub.Tok]) -> str:
    out = ""
    for tok in toks:
        if out and (out[-1].isalnum() or out[-1] == "_") and (tok.text[:1].isalnum() or tok.text[:1] == "_"):
            out += " "
        out += tok.text
    return out


def values(pattern: list[dead_pub.Tok], ty: list[dead_pub.Tok]) -> list[tuple[str, str]]:
    """The (name, type) values one parameter hands the function: one, or the elements of a tuple or array pattern."""
    words = [tok for tok in pattern if tok.text not in ("mut", "ref")]
    if words and words[0].text in ("(", "["):
        names = split_top(words[1:-1], ",")
        if words[0].text == "(" and ty and ty[0].text == "(":
            types = split_top(ty[1:-1], ",")
            if len(types) == len(names):
                return [(render(n), render(t)) for n, t in zip(names, types)]
        if words[0].text == "[" and ty and ty[0].text == "[":
            element = render(split_top(ty[1:-1], ";")[0])
            return [(render(n), element) for n in names]
    return [(render(words), render(ty))]


def signature_values(toks: list[dead_pub.Tok], fn_i: int) -> list[tuple[str, str]]:
    """Every value of the function whose `fn` token is toks[fn_i], in order."""
    i = fn_i + 2
    if toks[i].text == "<":
        i = closing(toks, i) + 1
    end = closing(toks, i)
    found: list[tuple[str, str]] = []
    for param in split_top(toks[i + 1 : end], ","):
        while param and param[0].text == "#":
            param = param[closing(param, 1) + 1 :]
        split = pattern_and_type(param)
        if split is not None:
            found.extend(values(*split))
    return found


def excused_fn(toks: list[dead_pub.Tok], after: int) -> int | None:
    """The `fn` token of the item that follows the attribute ending before toks[after], past further attributes,
    visibility and qualifiers; None when that item is not a function."""
    i = after
    while i < len(toks):
        tok = toks[i]
        if tok.text == "#":
            i = closing(toks, i + 1) + 1
        elif tok.text in QUALIFIERS:
            i += 1
            if toks[i].text == "(":
                i = closing(toks, i) + 1
        elif tok.kind == "s":  # the ABI of `extern "C"`
            i += 1
        else:
            return i if tok.text == "fn" else None
    return None


def suppressed_lints(attribute: list[dead_pub.Tok]) -> set[str]:
    """The `clippy::` lints an attribute turns off through `allow` or `expect`, `cfg_attr` included."""
    found: set[str] = set()
    for i, tok in enumerate(attribute):
        if tok.text in ("allow", "expect") and i + 1 < len(attribute) and attribute[i + 1].text == "(":
            inner = attribute[i + 2 : closing(attribute, i + 1)]
            for j, word in enumerate(inner):
                if word.text == "clippy" and j + 3 < len(inner):
                    found.add(inner[j + 3].text)
    return found


def stated_reason(attribute: list[dead_pub.Tok]) -> bool:
    return any(
        tok.text == "reason" and i + 2 < len(attribute) and attribute[i + 1].text == "="
        and attribute[i + 2].kind == "s" and attribute[i + 2].text.strip()
        for i, tok in enumerate(attribute)
    )


def check_file(f: dead_pub.SourceFile) -> tuple[list[str], int]:
    """The findings of one production file, and the allows it keeps."""
    toks = f.toks
    problems: list[str] = []
    kept = 0
    for i, tok in enumerate(toks):
        if tok.text != "#" or i + 1 >= len(toks):
            continue
        inner = toks[i + 1].text == "!"
        open_i = i + 2 if inner else i + 1
        if open_i >= len(toks) or toks[open_i].text != "[" or dead_pub.in_ranges(f.test_ranges, i):
            continue
        close_i = closing(toks, open_i)
        attribute = toks[open_i + 1 : close_i]
        lints = suppressed_lints(attribute)
        where = f"{f.rel}:{tok.line}"
        for wider in WIDER:
            if wider in lints:
                problems.append(f"{where}: `clippy::{wider}` hides `{LINT}`: name the lints you need off")
        if LINT not in lints:
            continue
        kept += 1
        fn_i = None if inner else excused_fn(toks, close_i + 1)
        if fn_i is None:
            problems.append(f"{where}: `{LINT}` is allowed beyond one function: put it on the signature it excuses")
            continue
        name = toks[fn_i + 1].text
        if not stated_reason(attribute):
            problems.append(f"{where}: `{name}` allows `{LINT}` without a stated reason")
        signature = signature_values(toks, fn_i)
        for (first, first_ty), (second, second_ty) in zip(signature, signature[1:]):
            if first_ty == second_ty:
                problems.append(
                    f"{where}: `{name}` allows `{LINT}` with adjacent `{first}` and `{second}` of one type "
                    f"`{first_ty}`: give them a struct with named fields"
                )
    return problems, kept


def manifest_findings(root: Path) -> list[str]:
    """Lint tables and clippy configuration that would hide the lint everywhere."""
    problems: list[str] = []
    workspace = tomllib.loads((root / "Cargo.toml").read_text())
    table = workspace.get("workspace", {}).get("lints", {}).get("clippy", {})
    for lint in (LINT, *WIDER):
        level = table.get(lint)
        if (level.get("level") if isinstance(level, dict) else level) == "allow":
            problems.append(f"Cargo.toml: the workspace lint table allows `clippy::{lint}`")
    for name in ("clippy.toml", ".clippy.toml"):
        config = root / name
        if config.exists() and "too-many-arguments-threshold" in tomllib.loads(config.read_text()):
            problems.append(f"{name}: `too-many-arguments-threshold` moves the lint's limit")
    return problems


def in_test_target(f: dead_pub.SourceFile) -> bool:
    """Whether cargo compiles the file into an integration test, example or bench."""
    package = next(parent for parent in f.target.parents if (parent / "Cargo.toml").exists())
    return f.target.relative_to(package).parts[0] in ("tests", "examples", "benches")


def check(root: Path) -> int:
    root = root.resolve()
    files, graph = dead_pub.load_workspace(root)
    test_infrastructure = graph.dev_only()
    problems = manifest_findings(root)
    kept = 0
    for f in files:
        if f.is_test or f.crate in test_infrastructure or in_test_target(f):
            continue
        found, allows = check_file(f)
        problems.extend(found)
        kept += allows
    for problem in problems:
        print(problem)
    if problems:
        print(f"argument allows: {len(problems)} finding(s)")
        return 1
    print(f"argument allows: {kept} production allows of {LINT}, each on one function with a reason and no "
          "adjacent same-typed parameters")
    return 0


def self_test() -> int:
    def run(lib: str, workspace_lints: str = "", extra: dict[str, str] | None = None) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dead_pub.write_fixture(
                root,
                {
                    "Cargo.toml": '[workspace]\nmembers = ["crates/a"]\n' + workspace_lints,
                    "justfile": "",
                    "crates/a/Cargo.toml": '[package]\nname = "a"\nversion = "0.0.0"\n',
                    "crates/a/src/lib.rs": lib,
                    **(extra or {}),
                },
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = check(root)
            return code, out.getvalue()

    failures: list[str] = []

    def expect(label: str, got: tuple[int, str], code: int, *needles: str) -> None:
        if got[0] != code or any(needle not in got[1] for needle in needles):
            failures.append(f"{label}: exit {got[0]}, output:\n{got[1]}")

    allow = '#[expect(clippy::too_many_arguments, reason = "distinct graph values")]\n'
    distinct = "fn f(a: &[usize], b: usize, c: Option<usize>, d: &mut String, e: [u32; 3], g: u32, h: bool) {}\n"
    expect("distinct neighbours", run(allow + distinct), 0, "1 production allows")
    expect(
        "no reason",
        run("#[expect(clippy::too_many_arguments)]\n" + distinct),
        1,
        "`f` allows `too_many_arguments` without a stated reason",
    )
    expect(
        "an empty reason",
        run('#[expect(clippy::too_many_arguments, reason = " ")]\n' + distinct),
        1,
        "without a stated reason",
    )
    expect(
        "an adjacent pair past a receiver, generics, lifetimes and paths",
        run(
            "struct S;\nimpl S {\n" + allow
            + "pub(crate) fn m<'a, F: Fn(u8) -> u8>(&self, x: &'a std::ops::Range<u8>, y: &std::ops::Range<u8>, "
            "f: F) {}\n}\n"
        ),
        1,
        "adjacent `x` and `y` of one type `&std::ops::Range<u8>`",
    )
    expect(
        "a tuple pattern",
        run(allow + "fn f(a: u8, (rows, cols): (usize, usize), z: bool) {}\n"),
        1,
        "adjacent `rows` and `cols` of one type `usize`",
    )
    expect(
        "an array pattern",
        run(allow + "fn f(a: u8, [q, k]: [Local; 2]) {}\n"),
        1,
        "adjacent `q` and `k` of one type `Local`",
    )
    expect(
        "behind a second attribute, through cfg_attr",
        run(
            '#[cfg_attr(not(test), expect(clippy::too_many_arguments, reason = "r"))]\n'
            "#[inline]\npub fn f(a: u32, b: u32) {}\n"
        ),
        1,
        "adjacent `a` and `b`",
    )
    expect(
        "a module-wide allow",
        run('#![allow(clippy::too_many_arguments, reason = "r")]\nfn f() {}\n'),
        1,
        "allowed beyond one function",
    )
    expect(
        "an allow on an impl",
        run("struct S;\n" + allow + "impl S {}\n"),
        1,
        "allowed beyond one function",
    )
    expect(
        "a wider lint group",
        run('#[expect(clippy::complexity, reason = "r")]\nfn f() {}\n'),
        1,
        "`clippy::complexity` hides `too_many_arguments`",
    )
    expect(
        "the workspace lint table",
        run("", '[workspace.lints.clippy]\ntoo_many_arguments = "allow"\n'),
        1,
        "the workspace lint table allows `clippy::too_many_arguments`",
    )
    expect(
        "a raised threshold",
        run("", extra={"clippy.toml": "too-many-arguments-threshold = 20\n"}),
        1,
        "moves the lint's limit",
    )
    # Test code may keep any signature.
    expect(
        "a test module",
        run("#[cfg(test)]\nmod tests {\n    #[expect(clippy::too_many_arguments)]\n    fn f(a: u32, b: u32) {}\n}\n"),
        0,
        "0 production allows",
    )
    expect(
        "a test-support item and a test target",
        run(
            '#[cfg(any(test, feature = "test-support"))]\n#[expect(clippy::too_many_arguments)]\n'
            "pub fn f(a: u32, b: u32) {}\n",
            extra={"crates/a/tests/row.rs": "#[expect(clippy::too_many_arguments)]\nfn f(a: u32, b: u32) {}\n"},
        ),
        0,
        "0 production allows",
    )
    for failure in failures:
        print(failure)
    if failures:
        return 1
    print("argument allows self-test: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    return self_test() if args.self_test else check(args.root)


if __name__ == "__main__":
    sys.exit(main())
