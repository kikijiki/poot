#!/usr/bin/env bash
# Prove that a target directory several checkouts share never hands one checkout what was built for another, under
# this repository's .cargo/config.toml. Several worktrees share one CARGO_TARGET_DIR (poot-cargo slots), and cargo's
# unit hash for path packages omits the worktree path, so a unit built from worktree A's source is found again
# when worktree B builds. Two cases, each with two throwaway workspaces and one target dir, B written before A is
# built (so by file times B looks unchanged).
#
# 1. Sources. Only the fingerprint method keeps B from accepting A's unit (POOT-1037: the 2026-10-06 nightly made
#    `-Zchecksum-freshness` alone a silent no-op; `build.fingerprint = "content"` is what turns it on). `q::W` has
#    a variant in B that `e` matches exhaustively: building `e` in B must fail with E0004; reusing A's `q` is the bug.
# 2. The build identity. That setting does not reach a build script's `rerun-if-changed`, which compares file times
#    (POOT-1686). Two git checkouts with different commits each build a binary whose build script is the real
#    `poot-build-identity`: every build must embed its own checkout's HEAD, also when the cargo that runs it
#    inherited another checkout's POOT_CHECKOUT_ROOT. A repeated build must be fresh, so that the script running
#    again is owed to the checkout changing and not to a watched path that is missing.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

make_workspace() {
  local dir=$1 variants=$2
  mkdir -p "$dir/.cargo" "$dir/q/src" "$dir/e/src"
  cp "$root/.cargo/config.toml" "$dir/.cargo/config.toml"
  cp "$root/rust-toolchain.toml" "$dir/rust-toolchain.toml"
  printf '[workspace]\nmembers = ["q", "e"]\nresolver = "3"\n' >"$dir/Cargo.toml"
  printf '[package]\nname = "q"\nversion = "0.0.0"\nedition = "2024"\n' >"$dir/q/Cargo.toml"
  printf '[package]\nname = "e"\nversion = "0.0.0"\nedition = "2024"\n[dependencies]\nq = { path = "../q" }\n' >"$dir/e/Cargo.toml"
  printf 'pub enum W { %s }\n' "$variants" >"$dir/q/src/lib.rs"
  printf 'pub fn f(w: &q::W) -> u8 { match w { q::W::A => 1, q::W::B => 2 } }\n' >"$dir/e/src/lib.rs"
}

make_workspace "$work/a" "A, B"
make_workspace "$work/b" "A, B, C"

build() {
  (cd "$1" && RUSTC_WRAPPER= CARGO_TARGET_DIR="$work/target" cargo check -p e 2>&1)
}

build "$work/a" >/dev/null
if out=$(build "$work/b"); then
  echo "FAIL: worktree b reused worktree a's stale unit (cargo is not on content freshness)" >&2
  echo "$out" >&2
  exit 1
fi
if ! grep -q 'E0004' <<<"$out"; then
  echo "FAIL: worktree b failed, but not with the expected E0004:" >&2
  echo "$out" >&2
  exit 1
fi
echo "cargo freshness: a unit built from another worktree's source is rebuilt (E0004 seen in worktree b)"

# ---- the build identity ---------------------------------------------------------------------------------------

make_checkout() {
  local dir=$1 identity="$1/crates/poot-build-identity" app="$1/crates/app"
  mkdir -p "$dir/.cargo" "$dir/benchmarks/runners" "$identity/src" "$app/src"
  cp "$root/.cargo/config.toml" "$dir/.cargo/config.toml"
  cp "$root/rust-toolchain.toml" "$dir/rust-toolchain.toml"
  cp "$root"/crates/poot-build-identity/src/*.rs "$identity/src/"
  printf '[workspace]\nmembers = ["crates/poot-build-identity", "crates/app"]\nresolver = "3"\n' >"$dir/Cargo.toml"
  printf '[package]\nname = "poot-build-identity"\nversion = "0.0.0"\nedition = "2024"\n' >"$identity/Cargo.toml"
  {
    printf '[package]\nname = "app"\nversion = "0.0.0"\nedition = "2024"\n'
    printf '[dependencies]\npoot-build-identity = { path = "../poot-build-identity" }\n'
    printf '[build-dependencies]\npoot-build-identity = { path = "../poot-build-identity" }\n'
  } >"$app/Cargo.toml"
  printf 'fn main() { poot_build_identity::emit(); }\n' >"$app/build.rs"
  printf 'fn main() { println!("{}", poot_build_identity::build_identity!().git_sha); }\n' >"$app/src/main.rs"
  # every path the build script watches exists: cargo reruns it forever for a missing one
  printf 'checkout %s\n' "${dir##*/}" >"$dir/benchmarks/runners/name"
  (cd "$dir" && cargo generate-lockfile -q --offline)
  git -C "$dir" init -q
  git -C "$dir" add -A
  git -C "$dir" -c user.name=check -c user.email=check@localhost -c commit.gpgsign=false commit -q -m "${dir##*/}"
}

make_checkout "$work/identity-b"
make_checkout "$work/identity-a"

# identity <checkout> [VAR=value...]: build the app in <checkout> and fail unless it embeds that checkout's HEAD
identity() {
  local dir="$work/$1" head got
  shift
  head=$(git -C "$dir" rev-parse HEAD)
  if ! (cd "$dir" && env -u POOT_BUILD_SHA "$@" RUSTC_WRAPPER= CARGO_TARGET_DIR="$work/identity-target" \
    cargo build -v --offline -p app >"$work/identity.log" 2>&1); then
    echo "FAIL: the build identity build of ${dir##*/} failed:" >&2
    cat "$work/identity.log" >&2
    exit 1
  fi
  got=$("$work/identity-target/debug/app")
  if [ "$got" != "$head" ]; then
    echo "FAIL: ${dir##*/}, building into the shared target dir, embeds $got; its HEAD is $head" >&2
    echo "(HEAD of identity-a: $(git -C "$work/identity-a" rev-parse HEAD)," \
      "of identity-b: $(git -C "$work/identity-b" rev-parse HEAD))" >&2
    exit 1
  fi
}

identity identity-a
identity identity-b
identity identity-a
identity identity-a
if ! grep -Eq '^ +Fresh app ' "$work/identity.log"; then
  echo "FAIL: a repeated build of one checkout is not fresh, so this check cannot tell why the script reran:" >&2
  cat "$work/identity.log" >&2
  exit 1
fi
identity identity-b POOT_CHECKOUT_ROOT="$work/identity-a"
echo "cargo freshness: each checkout sharing a target dir embeds its own build identity"
