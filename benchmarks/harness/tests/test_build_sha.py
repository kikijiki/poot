"""The half of provenance the harness cannot see: which sha, profile, features and compiler a binary's build
script embeds.

The `poot-build-identity` crate is compiled with rustc once, a build script that calls its `emit` is compiled
against it, and that script is run as cargo would run it (CARGO_MANIFEST_DIR set) against temporary git
checkouts and against a copy with no .git, so the rules are tested on the real code.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

IDENTITY_CRATE = Path(__file__).resolve().parents[3] / "crates" / "poot-build-identity" / "src" / "lib.rs"
# The build script of a binary that states its build: it calls the shared crate and nothing else.
BUILD_SCRIPT = "fn main() { poot_build_identity::emit(); }\n"
MANIFEST_SUBDIR = Path("benchmarks") / "runners" / "poot"
STALE = "5" * 40
# The checkout root a build of a checkout declares: its own.
OWN = object()


def run(args, **kwargs):
    return subprocess.run(args, capture_output=True, text=True, check=True, **kwargs)


class BuildShaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.script = Path(cls.work.name) / "build-script"
        source = Path(cls.work.name) / "build.rs"
        source.write_text(BUILD_SCRIPT)
        try:
            run(["rustc", "--edition", "2024", "--crate-type", "rlib", "--crate-name", "poot_build_identity",
                 str(IDENTITY_CRATE), "--out-dir", cls.work.name])
            run(["rustc", "--edition", "2024", str(source), "-o", str(cls.script),
                 "--extern", f"poot_build_identity={cls.work.name}/libpoot_build_identity.rlib"])
        except FileNotFoundError:
            raise AssertionError("rustc is required to test build.rs (run inside `nix develop`)")

    def make_checkout(self):
        """A committed git checkout with the directories build.rs watches, and its HEAD."""
        root = Path(tempfile.mkdtemp(dir=self.work.name))
        (root / MANIFEST_SUBDIR).mkdir(parents=True)
        (root / "crates").mkdir()
        (root / "crates" / "lib.rs").write_text("// v1\n")
        (root / "Cargo.toml").write_text("[workspace]\n")
        git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
        run([*git, "init", "-q"])
        run([*git, "add", "."])
        run([*git, "commit", "-q", "-m", "first"])
        return root, run([*git, "rev-parse", "HEAD"]).stdout.strip()

    def build_with_env(self, root, exported=None, checkout_root=OWN, **cargo):
        """Run build.rs as cargo would: the variables cargo sets, plus `cargo` overrides. `checkout_root` is the
        POOT_CHECKOUT_ROOT of the cargo config: `root` itself by default, None for a build with none. Returns the
        process and every `cargo:rustc-env=NAME=VALUE` it printed."""
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("POOT_BUILD_SHA", "POOT_CHECKOUT_ROOT") and not k.startswith("CARGO_FEATURE_")
        }
        env.update(PROFILE="release", RUSTC="rustc", CARGO_MANIFEST_DIR=str(root / MANIFEST_SUBDIR))
        if checkout_root is not None:
            env["POOT_CHECKOUT_ROOT"] = str(root if checkout_root is OWN else checkout_root)
        env.update(cargo)
        if exported is not None:
            env["POOT_BUILD_SHA"] = exported
        done = subprocess.run(
            [str(self.script)], capture_output=True, text=True, check=False, env=env
        )
        prefix = "cargo:rustc-env="
        embedded = dict(
            line[len(prefix):].split("=", 1) for line in done.stdout.splitlines() if line.startswith(prefix)
        )
        return done, embedded

    def build(self, root, exported=None):
        done, embedded = self.build_with_env(root, exported)
        return done, embedded.get("POOT_BUILD_SHA")

    def export(self, root):
        """The same sources with no .git, as a source export would be."""
        copy = Path(tempfile.mkdtemp(dir=self.work.name))
        shutil.copytree(root, copy, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))
        return copy

    def test_checkout_embeds_its_head(self):
        root, head = self.make_checkout()

        done, embedded = self.build(root)

        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(embedded, head)

    def test_the_profile_features_and_compiler_are_embedded(self):
        root, _ = self.make_checkout()

        done, embedded = self.build_with_env(
            root, PROFILE="debug", CARGO_FEATURE_ROCM="1", CARGO_FEATURE_FAST_MATH="1"
        )

        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(embedded["POOT_BUILD_PROFILE"], "debug")
        self.assertEqual(embedded["POOT_BUILD_FEATURES"], "fast_math,rocm")
        self.assertEqual(embedded["POOT_RUSTC_VERSION"], run(["rustc", "--version"]).stdout.strip())

    def test_no_features_embed_an_empty_list(self):
        root, _ = self.make_checkout()

        done, embedded = self.build_with_env(root)

        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(embedded["POOT_BUILD_FEATURES"], "")

    def test_a_build_outside_cargo_has_no_profile_and_fails(self):
        root, _ = self.make_checkout()
        env = {k: v for k, v in os.environ.items() if k not in ("PROFILE", "POOT_BUILD_SHA")}
        env.update(CARGO_MANIFEST_DIR=str(root / MANIFEST_SUBDIR), POOT_CHECKOUT_ROOT=str(root))

        done = subprocess.run([str(self.script)], capture_output=True, text=True, check=False, env=env)

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("cargo sets PROFILE", done.stderr)

    def assert_refused(self, done, embedded, reason):
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(embedded, {})
        self.assertIn(reason, done.stderr)

    def test_the_checkout_root_is_declared_as_an_input(self):
        # POOT-1686: it is what makes cargo rerun the script for another checkout that shares the target directory.
        root, _ = self.make_checkout()

        done, _ = self.build(root)

        self.assertIn("cargo:rerun-if-env-changed=POOT_CHECKOUT_ROOT", done.stdout.splitlines())

    def test_a_build_without_the_checkout_root_fails(self):
        root, _ = self.make_checkout()

        done, embedded = self.build_with_env(root, checkout_root=None)

        self.assert_refused(done, embedded, "POOT_CHECKOUT_ROOT is not set")

    def test_the_checkout_root_of_another_checkout_fails(self):
        root, _ = self.make_checkout()
        other, _ = self.make_checkout()
        # A checkout inside another one is still its own checkout: the outer root does not stand for it.
        nested = root / "nested"
        shutil.copytree(other, nested)

        for built, declared in ((root, other), (nested, root)):
            with self.subTest(built=built.name, declared=declared.name):
                done, embedded = self.build_with_env(built, checkout_root=declared)
                self.assert_refused(done, embedded, "is not the checkout of")

    def test_an_export_refuses_a_checkout_root_that_does_not_hold_it(self):
        root, head = self.make_checkout()
        export, other = self.export(root), self.export(root)

        done, embedded = self.build_with_env(export, exported=head, checkout_root=other)

        self.assert_refused(done, embedded, "is not the checkout of")

    def test_tracked_edit_to_a_build_input_marks_the_sha_dirty(self):
        root, head = self.make_checkout()
        (root / "crates" / "lib.rs").write_text("// v2\n")

        _, embedded = self.build(root)

        self.assertEqual(embedded, head + "-dirty")

    def test_git_wins_over_a_stale_variable_in_a_checkout(self):
        root, head = self.make_checkout()
        self.assertNotEqual(STALE, head)

        done, embedded = self.build(root, exported=STALE)

        # Never a binary that claims the stale sha: the build refuses.
        self.assertNotEqual(done.returncode, 0)
        self.assertIsNone(embedded)
        self.assertIn("disagrees with the checkout", done.stderr)

    def test_two_checkouts_of_different_commits_never_report_the_same_sha(self):
        # POOT-1637: both arms of an ABBA built under one exported variable (the devshell's) must not read as one
        # build. Each checkout names its own HEAD; the variable can match at most one of them, and the other refuses.
        first, first_head = self.make_checkout()
        second, second_head = self.make_checkout()
        git = ["git", "-C", str(second), "-c", "user.name=t", "-c", "user.email=t@t"]
        (second / "crates" / "lib.rs").write_text("// v2\n")
        run([*git, "commit", "-q", "-a", "-m", "second"])
        second_head = run([*git, "rev-parse", "HEAD"]).stdout.strip()
        self.assertNotEqual(first_head, second_head)

        _, a = self.build(first)
        _, b = self.build(second)
        self.assertEqual((a, b), (first_head, second_head))

        done, embedded = self.build(second, exported=first_head)
        self.assertNotEqual(done.returncode, 0)
        self.assertIsNone(embedded)
        self.assertIn("disagrees with the checkout", done.stderr)

    def test_variable_agreeing_with_the_checkout_is_accepted(self):
        root, head = self.make_checkout()

        done, embedded = self.build(root, exported=head)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(embedded, head)
        # A clean checkout contradicts a variable that claims a dirty build.
        done, _ = self.build(root, exported=head + "-dirty")
        self.assertNotEqual(done.returncode, 0)

        # In a dirty checkout the variable may name HEAD or HEAD-dirty; the binary says dirty either way.
        (root / "crates" / "lib.rs").write_text("// v2\n")
        for exported in (head, head + "-dirty"):
            with self.subTest(exported=exported):
                done, embedded = self.build(root, exported=exported)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(embedded, head + "-dirty")

    def test_export_with_no_git_embeds_the_variable(self):
        root, head = self.make_checkout()
        export = self.export(root)

        done, embedded = self.build(export, exported=head)

        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(embedded, head)

    def test_export_with_no_variable_fails(self):
        root, _ = self.make_checkout()

        done, embedded = self.build(self.export(root))

        self.assertNotEqual(done.returncode, 0)
        self.assertIsNone(embedded)
        self.assertIn("POOT_BUILD_SHA is not set", done.stderr)

    def test_malformed_variable_fails_in_a_checkout_and_in_an_export(self):
        root, head = self.make_checkout()
        export = self.export(root)
        malformed = ("stale-not-a-sha", head[:12], head.upper(), head + "-wip", head + " x")

        for where, source in (("checkout", root), ("export", export)):
            for value in malformed:
                with self.subTest(where=where, value=value):
                    done, embedded = self.build(source, exported=value)
                    self.assertNotEqual(done.returncode, 0)
                    self.assertIsNone(embedded)
                    self.assertIn("40 lowercase hex", done.stderr)

    def test_checkout_watches_index_and_packed_refs_without_missing_loose_ref(self):
        root, head = self.make_checkout()
        prefix = "cargo:rerun-if-changed="

        done, embedded = self.build(root)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(embedded, head)
        loose_watches = [line[len(prefix):] for line in done.stdout.splitlines() if line.startswith(prefix)]
        self.assertTrue(any(Path(p).name == "index" for p in loose_watches), loose_watches)

        git = ["git", "-C", str(root)]
        run([*git, "pack-refs", "--all"])
        done, embedded = self.build(root)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(embedded, head)
        packed_watches = [line[len(prefix):] for line in done.stdout.splitlines() if line.startswith(prefix)]
        self.assertTrue(any(Path(p).name == "packed-refs" for p in packed_watches), packed_watches)
        self.assertTrue(any(Path(p).name == "index" for p in packed_watches), packed_watches)
        # Missing loose ref must not be watched; only existing git/refs anchor + packed-refs are watched.
        for watched in packed_watches:
            if not Path(watched).name.endswith(".lock") and Path(watched).name != "runners":
                self.assertTrue(Path(watched).exists(), f"watched path does not exist: {watched}")

    def test_kache_builds_across_worktrees_packed_refs_and_index_never_return_stale_sha(self):
        if shutil.which("kache") is None or shutil.which("cargo") is None:
            self.skipTest("kache and cargo are required for the kache regression test")

        repo_root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            kache_dir = work / "kache"
            main_co = work / "main"
            for sub in (".cargo", "benchmarks/runners", "crates/poot-build-identity/src", "crates/app/src"):
                (main_co / sub).mkdir(parents=True)
            shutil.copy2(repo_root / ".cargo" / "config.toml", main_co / ".cargo" / "config.toml")
            shutil.copy2(repo_root / "rust-toolchain.toml", main_co / "rust-toolchain.toml")
            for src in (repo_root / "crates" / "poot-build-identity" / "src").glob("*.rs"):
                shutil.copy2(src, main_co / "crates" / "poot-build-identity" / "src" / src.name)
            (main_co / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["crates/poot-build-identity", "crates/app"]\nresolver = "3"\n'
            )
            (main_co / "crates/poot-build-identity/Cargo.toml").write_text(
                '[package]\nname = "poot-build-identity"\nversion = "0.0.0"\nedition = "2024"\n'
            )
            (main_co / "crates/app/Cargo.toml").write_text(
                '[package]\nname = "app"\nversion = "0.0.0"\nedition = "2024"\n'
                '[dependencies]\npoot-build-identity = { path = "../poot-build-identity" }\n'
                '[build-dependencies]\npoot-build-identity = { path = "../poot-build-identity" }\n'
            )
            (main_co / "crates/app/build.rs").write_text("fn main() { poot_build_identity::emit(); }\n")
            (main_co / "crates/app/src/main.rs").write_text(
                'fn main() { println!("{}", poot_build_identity::build_identity!().git_sha); }\n'
            )
            (main_co / "benchmarks/runners/name").write_text("main\n")
            run(["cargo", "generate-lockfile", "-q", "--offline"], cwd=main_co)

            git_cfg = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
            run(["git", "-C", str(main_co), "init", "-q"])
            run(["git", "-C", str(main_co), "add", "-A"])
            run(["git", "-C", str(main_co), *git_cfg, "commit", "-q", "-m", "c1"])
            c1 = run(["git", "-C", str(main_co), "rev-parse", "HEAD"]).stdout.strip()

            def build_sha(co_dir, target_dir):
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if k not in ("POOT_BUILD_SHA", "POOT_CHECKOUT_ROOT")
                }
                env.update(
                    KACHE_CACHE_DIR=str(kache_dir),
                    RUSTC_WRAPPER="kache",
                    CARGO_TARGET_DIR=str(target_dir),
                )
                run(["cargo", "build", "-q", "--offline", "-p", "app"], cwd=co_dir, env=env)
                return run([str(target_dir / "debug" / "app")]).stdout.strip()

            # 1. Packed branch commit transition under kache (both shared and fresh target dirs).
            run(["git", "-C", str(main_co), "pack-refs", "--all"])
            self.assertEqual(build_sha(main_co, work / "t-shared"), c1)
            run(["git", "-C", str(main_co), *git_cfg, "commit", "--allow-empty", "-q", "-m", "c2"])
            run(["git", "-C", str(main_co), "pack-refs", "--all"])
            c2 = run(["git", "-C", str(main_co), "rev-parse", "HEAD"]).stdout.strip()
            self.assertNotEqual(c1, c2)
            self.assertEqual(build_sha(main_co, work / "t-fresh-c2"), c2)
            self.assertEqual(build_sha(main_co, work / "t-shared"), c2)

            # 2. Two linked worktrees at different commits sharing target dir and kache cache.
            wt1, wt2 = work / "wt1", work / "wt2"
            run(["git", "-C", str(main_co), "worktree", "add", "-q", "--detach", str(wt1), c1])
            run(["git", "-C", str(main_co), "worktree", "add", "-q", "--detach", str(wt2), c2])
            self.assertEqual(build_sha(wt1, work / "t-wt"), c1)
            self.assertEqual(build_sha(wt2, work / "t-wt"), c2)
            self.assertEqual(build_sha(wt1, work / "t-wt"), c1)

            # 3. Staged index-only dirty state under kache (working tree matches HEAD, index differs).
            (main_co / "benchmarks/runners/name").write_text("staged\n")
            run(["git", "-C", str(main_co), "add", "benchmarks/runners/name"])
            (main_co / "benchmarks/runners/name").write_text("main\n")
            self.assertEqual(build_sha(main_co, work / "t-fresh-dirty"), c2 + "-dirty")
            run(["git", "-C", str(main_co), "reset", "-q", "HEAD", "--", "benchmarks/runners/name"])
            self.assertEqual(build_sha(main_co, work / "t-fresh-dirty"), c2)


if __name__ == "__main__":
    unittest.main()
