#!/usr/bin/env python3
"""Source-layout gate (POOT-1251): production file size, and one meaning per public type name.

Two rules over every file cargo compiles in the workspace (`dead_pub.load_workspace`, which also says what is test
code: a `#[cfg(test)]` or `test-support` item, the modules it declares, and every tests/examples/benches target):

  * size: a production file holds at most MAX_PRODUCTION_LINES lines outside its test items. A test file, and
    the source of a crate only dev-dependencies take (test infrastructure), is not measured. Per-function line count
    is not gated (POOT-1676): exhaustive `match` dispatchers over closed op or action enums grow with their variants,
    while the file ceiling bounds module scope.
  * names: no `pub struct`, `enum`, `union`, `trait` or `type` name is declared in two crates. A name that means two
    things forces `as` renames at every site that needs both, and an error or a log line that says it names neither.
    The scan is over tokens, so a declaration written inside a macro invocation counts. Test items do not.

Neither rule has an allow-list.

Usage: check-source-layout.py [--root DIR]   check the workspace; exit 1 on a finding
       check-source-layout.py --self-test    run the built-in fixtures
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "dead-pub"))

import dead_pub  # noqa: E402

MAX_PRODUCTION_LINES = 2000
TYPE_KEYWORDS = {"struct", "enum", "union", "trait", "type"}


def production_lines(f: dead_pub.SourceFile) -> int:
    """The file's lines outside its test items."""
    test_lines: set[int] = set()
    for first, last in f.test_ranges:
        test_lines.update(range(f.toks[first].line, f.toks[last].line + 1))
    total = len(f.path.read_text(encoding="utf-8").splitlines())
    return total - len(test_lines)


def public_types(f: dead_pub.SourceFile) -> list[tuple[str, int]]:
    """(name, line) of every bare-`pub` type the file declares outside its test items."""
    toks = f.toks
    found = []
    for i in range(len(toks) - 2):
        if (
            toks[i].text == "pub"
            and toks[i + 1].text in TYPE_KEYWORDS
            and toks[i + 2].kind == "id"
            # `$vis struct $name` in a macro definition declares nothing
            and not (i > 0 and toks[i - 1].text == "$")
            and not dead_pub.in_ranges(f.test_ranges, i)
        ):
            found.append((toks[i + 2].text, toks[i + 2].line))
    return found


def check(root: Path) -> int:
    files, graph = dead_pub.load_workspace(root.resolve())
    test_infrastructure = graph.dev_only()
    problems: list[str] = []
    names: dict[str, list[tuple[str, str, int]]] = {}
    measured = 0
    for f in files:
        if f.is_test or not f.exports:
            continue
        for name, line in public_types(f):
            names.setdefault(name, []).append((f.crate, f.rel, line))
        if f.crate in test_infrastructure:
            continue
        measured += 1
        lines = production_lines(f)
        if lines > MAX_PRODUCTION_LINES:
            problems.append(
                f"{f.rel}: {lines} production lines, over {MAX_PRODUCTION_LINES}: split the file by responsibility"
            )
    for name, sites in sorted(names.items()):
        if len({crate for crate, _, _ in sites}) > 1:
            where = ", ".join(f"{rel}:{line}" for _, rel, line in sites)
            problems.append(
                f"pub type `{name}` is declared in more than one crate ({where}): "
                "rename by role, or use the one type"
            )
    for problem in problems:
        print(problem)
    if problems:
        print(f"source layout: {len(problems)} finding(s)")
        return 1
    print(f"source layout: {measured} production files within {MAX_PRODUCTION_LINES} lines, public type names unique")
    return 0


def self_test() -> int:
    manifest = '[package]\nname = "{}"\nversion = "0.0.0"\n'
    long_fn = "pub fn filler() {\n" + "    let _ = 0;\n" * (MAX_PRODUCTION_LINES - 2) + "}\n"
    long_test_module = "#[cfg(test)]\nmod tests {\n" + "    // row\n" * MAX_PRODUCTION_LINES + "}\n"

    def run(a_lib: str, b_lib: str) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dead_pub.write_fixture(
                root,
                {
                    "Cargo.toml": '[workspace]\nmembers = ["crates/a", "crates/b"]\n',
                    "justfile": "",
                    "crates/a/Cargo.toml": manifest.format("a"),
                    "crates/b/Cargo.toml": manifest.format("b") + '[dependencies]\na = { path = "../a" }\n',
                    "crates/a/src/lib.rs": a_lib,
                    "crates/b/src/lib.rs": b_lib,
                },
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = check(root)
            return code, out.getvalue()

    failures = []

    def expect(label: str, got: tuple[int, str], code: int, *needles: str) -> None:
        if got[0] != code or any(needle not in got[1] for needle in needles):
            failures.append(f"{label}: exit {got[0]}, output:\n{got[1]}")

    # At the limit, with a test module of any length after it, and a name each crate declares once.
    expect("clean", run(long_fn + long_test_module, "pub struct Alone;\n"), 0)
    expect(
        "one line over the limit",
        run(long_fn + "pub fn one_more() {}\n", ""),
        1,
        f"crates/a/src/lib.rs: {MAX_PRODUCTION_LINES + 1} production lines",
    )
    # Production code after a test module still counts.
    expect(
        "code after the test module",
        run(long_test_module + long_fn + "pub fn one_more() {}\n", ""),
        1,
        "production lines",
    )
    expect(
        "a name in two crates",
        run("pub struct Twice;\n", "pub mod inner {\n    pub enum Twice {}\n}\n"),
        1,
        "pub type `Twice` is declared in more than one crate (crates/a/src/lib.rs:1, crates/b/src/lib.rs:2)",
    )
    expect(
        "a name declared inside a macro invocation",
        run("pub trait Twice {}\n", "node! {\n    pub struct Twice {}\n}\n"),
        1,
        "`Twice`",
    )
    # Not findings: the same name twice in one crate, a crate-private one, and a test-only one.
    expect(
        "names that do not collide",
        run(
            "pub mod x {\n    pub struct Same;\n}\npub mod y {\n    pub struct Same;\n}\npub struct Shared;\n",
            "pub(crate) struct Shared;\n#[cfg(test)]\nmod tests {\n    pub struct Same;\n}\n",
        ),
        0,
    )
    for failure in failures:
        print(failure)
    if failures:
        return 1
    print("source layout self-test: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    return self_test() if args.self_test else check(args.root)


if __name__ == "__main__":
    sys.exit(main())
