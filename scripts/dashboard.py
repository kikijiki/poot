#!/usr/bin/env python3
"""Build and check the committed poot-orchestrator dashboard bundle (POOT-1262, SC-002).

    just dashboard-build
    just dashboard-check
    scripts/dashboard.py build [--ui-dir DIR] [--out FILE]
    scripts/dashboard.py --check [--ui-dir DIR] [--out FILE]
    scripts/dashboard.py --self-test

`crates/poot-orchestrator/src/dashboard.html` is embedded via `include_str!` by `poot-orchestrator serve`.
Its source lives in `crates/poot-orchestrator/ui/` (TypeScript + React + Vite + vite-plugin-singlefile).

`build` syncs `ui/node_modules` from `package-lock.json` when needed, runs the UI unit and component tests,
typechecks (`tsc --noEmit`), builds into a temporary directory, and atomically writes `dashboard.html`.

`--check` runs the UI tests, rebuilds `ui/` into a temporary directory without touching the tracked file,
and fails when the rebuilt SHA-256 (or content) differs from the committed `dashboard.html`.

`--self-test` stages a copy of `ui/`, mutates `ui/src/App.tsx` without rebuilding `dashboard.html`, proves
`check_dashboard` rejects the stale bundle, then runs `build_dashboard` and proves `check_dashboard` passes.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UI_DIR = ROOT / "crates" / "poot-orchestrator" / "ui"
DEFAULT_OUT = ROOT / "crates" / "poot-orchestrator" / "src" / "dashboard.html"
LOCK_STAMP = ".poot-package-lock.sha256"


class DashboardError(Exception):
    """A user-actionable build, test, or staleness error."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


@contextlib.contextmanager
def ui_lock(ui_dir: Path) -> Iterator[None]:
    key = sha256(str(ui_dir.resolve()).encode("utf-8"))[:16]
    lock_path = Path(tempfile.gettempdir()) / f"poot-dashboard-ui-{key}.lock"
    with lock_path.open("w", encoding="ascii") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def require_tools() -> None:
    for tool in ("node", "npm"):
        if shutil.which(tool) is None:
            raise DashboardError(f"`{tool}` is not on PATH; run inside `nix develop`")


def run_cmd(cmd: list[str], *, cwd: Path, what: str) -> None:
    done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip()
        raise DashboardError(f"{what} failed (exit {done.returncode}):\n{detail}")


def ensure_deps_unlocked(ui_dir: Path) -> None:
    lockfile = ui_dir / "package-lock.json"
    if not lockfile.is_file():
        raise DashboardError(f"missing {display_path(lockfile)}")
    wanted = sha256(lockfile.read_bytes())
    node_modules = ui_dir / "node_modules"
    stamp = node_modules / LOCK_STAMP
    tsc_bin = node_modules / ".bin" / "tsc"
    vite_bin = node_modules / ".bin" / "vite"
    if (
        stamp.is_file()
        and stamp.read_text(encoding="ascii").strip() == wanted
        and tsc_bin.exists()
        and vite_bin.exists()
    ):
        return
    run_cmd(
        ["npm", "ci", "--prefer-offline", "--no-audit", "--no-fund"],
        cwd=ui_dir,
        what=f"npm ci in {display_path(ui_dir)}",
    )
    stamp.write_text(wanted + "\n", encoding="ascii")


def ensure_deps_and_maybe_test(ui_dir: Path, *, run_tests: bool) -> None:
    require_tools()
    with ui_lock(ui_dir):
        ensure_deps_unlocked(ui_dir)
        if run_tests:
            run_cmd(
                ["node", "scripts/test.mjs"],
                cwd=ui_dir,
                what=f"UI tests in {display_path(ui_dir)}",
            )


def compile_bundle(ui_dir: Path) -> bytes:
    tsc_bin = ui_dir / "node_modules" / ".bin" / "tsc"
    vite_bin = ui_dir / "node_modules" / ".bin" / "vite"
    run_cmd(
        [str(tsc_bin), "--noEmit", "-p", str(ui_dir / "tsconfig.json")],
        cwd=ui_dir,
        what=f"tsc --noEmit in {display_path(ui_dir)}",
    )
    with tempfile.TemporaryDirectory(prefix="poot-dashboard-dist-") as out_dir:
        run_cmd(
            [
                str(vite_bin),
                "build",
                "--outDir",
                out_dir,
                "--emptyOutDir",
                "--logLevel",
                "error",
            ],
            cwd=ui_dir,
            what=f"vite build in {display_path(ui_dir)}",
        )
        index_html = Path(out_dir) / "index.html"
        if not index_html.is_file():
            raise DashboardError(f"vite build produced no index.html in {out_dir}")
        return index_html.read_bytes()


def build_dashboard(ui_dir: Path, out_html: Path, *, run_tests: bool = True) -> str:
    ensure_deps_and_maybe_test(ui_dir, run_tests=run_tests)
    built = compile_bundle(ui_dir)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".dashboard.", suffix=".html.tmp", dir=str(out_html.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(built)
        os.replace(tmp_path, out_html)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    digest = sha256(built)
    return digest


def check_dashboard(ui_dir: Path, out_html: Path, *, run_tests: bool = True) -> str:
    if not out_html.is_file():
        raise DashboardError(
            f"missing {display_path(out_html)}; run `just dashboard-build`"
        )
    ensure_deps_and_maybe_test(ui_dir, run_tests=run_tests)
    built = compile_bundle(ui_dir)
    committed = out_html.read_bytes()
    built_sha = sha256(built)
    committed_sha = sha256(committed)
    if built_sha != committed_sha or built != committed:
        raise DashboardError(
            f"{display_path(out_html)} is stale: committed sha256 {committed_sha} "
            f"differs from freshly built {display_path(ui_dir)} sha256 {built_sha}; "
            f"run `just dashboard-build`"
        )
    return built_sha


def copy_ui_fixture(src_ui: Path, dst_ui: Path) -> None:
    dst_ui.mkdir(parents=True, exist_ok=True)
    for name in (
        "index.html",
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "vite.config.ts",
    ):
        shutil.copy2(src_ui / name, dst_ui / name)
    for folder in ("scripts", "src"):
        shutil.copytree(src_ui / folder, dst_ui / folder)
    os.symlink((src_ui / "node_modules").resolve(), dst_ui / "node_modules")


def self_test() -> None:
    ensure_deps_and_maybe_test(DEFAULT_UI_DIR, run_tests=False)
    with tempfile.TemporaryDirectory(prefix="poot-dashboard-selftest-") as tmp:
        root = Path(tmp)
        fixture_ui = root / "ui"
        fixture_html = root / "dashboard.html"
        copy_ui_fixture(DEFAULT_UI_DIR, fixture_ui)
        shutil.copy2(DEFAULT_OUT, fixture_html)

        app_tsx = fixture_ui / "src" / "App.tsx"
        original = app_tsx.read_text(encoding="utf-8")
        needle = "Skip to content"
        if needle not in original:
            raise DashboardError(f"self-test: expected {needle!r} in {app_tsx}")
        app_tsx.write_text(
            original.replace(needle, "Skip to main content", 1), encoding="utf-8"
        )

        try:
            check_dashboard(fixture_ui, fixture_html, run_tests=False)
        except DashboardError as err:
            text = str(err)
            if "stale" not in text or "just dashboard-build" not in text:
                raise DashboardError(
                    f"self-test: stale check failed without actionable message: {text}"
                ) from err
        else:
            raise DashboardError(
                "self-test: check_dashboard passed after ui/ changed without a rebuild"
            )

        rebuilt_sha = build_dashboard(fixture_ui, fixture_html, run_tests=False)
        checked_sha = check_dashboard(fixture_ui, fixture_html, run_tests=False)
        if rebuilt_sha != checked_sha:
            raise DashboardError(
                f"self-test: rebuilt sha {rebuilt_sha} != checked sha {checked_sha}"
            )
    print("dashboard-check: self-test passed")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or check dashboard.html")
    parser.add_argument(
        "command",
        nargs="?",
        choices=("build",),
        help="`build` regenerates dashboard.html from ui/",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail when dashboard.html differs from a fresh build of ui/",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="prove a ui/ edit without rebuild fails --check and passes after build",
    )
    parser.add_argument(
        "--ui-dir",
        type=Path,
        default=DEFAULT_UI_DIR,
        help="path to crates/poot-orchestrator/ui",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="path to crates/poot-orchestrator/src/dashboard.html",
    )
    args = parser.parse_args(argv)
    modes = sum([args.command == "build", args.check, args.self_test])
    if modes != 1:
        parser.error("pass exactly one of `build`, `--check`, or `--self-test`")
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        if args.self_test:
            self_test()
        elif args.check:
            digest = check_dashboard(args.ui_dir, args.out)
            print(
                f"dashboard-check: {display_path(args.out)} matches {display_path(args.ui_dir)} (sha256 {digest})"
            )
        else:
            digest = build_dashboard(args.ui_dir, args.out)
            size = args.out.stat().st_size
            print(
                f"dashboard-build: wrote {display_path(args.out)} ({size} bytes, sha256 {digest})"
            )
    except DashboardError as err:
        print(f"dashboard: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
