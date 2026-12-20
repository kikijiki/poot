#!/usr/bin/env bash
# Prove that a target directory several checkouts share never hands one checkout what was built for another, under
# this repository's .cargo/config.toml. Several worktrees share one CARGO_TARGET_DIR (poot-cargo slots), and cargo's
# unit hash for path packages omits the worktree path, so a unit built from worktree A's source is found again
# when worktree B builds. Three cases, each with two throwaway workspaces and one target dir, B written before A is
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
# 3. A file compiled in. Content freshness follows an embedded file into the building checkout only when the file is
#    inside the package: cargo records one outside it by absolute path, and then judges the checkout that built the
#    unit (POOT-1693). poot-npu embeds its AIE link driver and runs no other revision of it, so the case lays two
#    checkouts out by the include path in `driver.rs` itself: each must build a binary holding its own driver.
#    The other ways out of a package are the `compiled_files_in_package` test's, as far as its scan sees.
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
# A packed branch ref must remain fresh on repeat build and invalidate on commit + pack-refs.
git -C "$work/identity-a" pack-refs --all
identity identity-a
identity identity-a
if ! grep -Eq '^ +Fresh app ' "$work/identity.log"; then
  echo "FAIL: a repeated build of a packed-ref checkout is not fresh:" >&2
  cat "$work/identity.log" >&2
  exit 1
fi
if command -v kache >/dev/null 2>&1; then
  # Exercise the real kache hermetic build-script cache in isolation: packed refs, worktrees, and index changes.
  export KACHE_CACHE_DIR="$work/kache-cache"
  kache_identity() {
    local dir="$1" expected="$2" target="$3" got
    if ! (cd "$dir" && env -u POOT_BUILD_SHA -u POOT_CHECKOUT_ROOT RUSTC_WRAPPER=kache CARGO_TARGET_DIR="$target" \
      cargo build -q --offline -p app >"$work/kache-identity.log" 2>&1); then
      echo "FAIL: kache build of $dir failed:" >&2
      cat "$work/kache-identity.log" >&2
      exit 1
    fi
    got=$("$target/debug/app")
    if [ "$got" != "$expected" ]; then
      echo "FAIL: kache served stale build_sha $got for $dir (expected $expected)" >&2
      exit 1
    fi
  }
  ha1=$(git -C "$work/identity-a" rev-parse HEAD)
  kache_identity "$work/identity-a" "$ha1" "$work/kache-target"
  git -C "$work/identity-a" -c user.name=check -c user.email=check@localhost -c commit.gpgsign=false \
    commit --allow-empty -q -m "packed-commit"
  git -C "$work/identity-a" pack-refs --all
  ha2=$(git -C "$work/identity-a" rev-parse HEAD)
  kache_identity "$work/identity-a" "$ha2" "$work/kache-target-fresh"
  kache_identity "$work/identity-a" "$ha2" "$work/kache-target"
  hb=$(git -C "$work/identity-b" rev-parse HEAD)
  kache_identity "$work/identity-b" "$hb" "$work/kache-target"
  # Index-only dirty state under kache (working tree matches HEAD, index differs).
  printf 'staged\n' >"$work/identity-a/benchmarks/runners/name"
  git -C "$work/identity-a" add benchmarks/runners/name
  git -C "$work/identity-a" show HEAD:benchmarks/runners/name >"$work/identity-a/benchmarks/runners/name"
  kache_identity "$work/identity-a" "${ha2}-dirty" "$work/kache-target-dirty"
  git -C "$work/identity-a" reset -q HEAD -- benchmarks/runners/name
  kache_identity "$work/identity-a" "$ha2" "$work/kache-target-dirty"
  unset KACHE_CACHE_DIR
fi
echo "cargo freshness: each checkout sharing a target dir embeds its own build identity"

# ---- a file compiled in ---------------------------------------------------------------------------------------

embedder=crates/poot-npu/src/aie_compile/driver.rs
include=$(sed -n 's/^const SOURCE: &\[u8\] = include_bytes!("\([^"]*\)");$/\1/p' "$root/$embedder")
if [ -z "$include" ]; then
  echo "FAIL: $embedder has no \`const SOURCE: &[u8] = include_bytes!(..)\` line for this check to lay out" >&2
  exit 1
fi
embedded=$(realpath -m --relative-to="$root" "$root/$(dirname "$embedder")/$include")
if [ ! -f "$root/$embedded" ]; then
  echo "FAIL: $embedder embeds $embedded, which does not exist" >&2
  exit 1
fi

make_embedding_checkout() {
  local dir=$1 package="$1/crates/poot-npu"
  mkdir -p "$dir/.cargo" "$dir/$(dirname "$embedder")" "$(dirname "$dir/$embedded")"
  cp "$root/.cargo/config.toml" "$dir/.cargo/config.toml"
  cp "$root/rust-toolchain.toml" "$dir/rust-toolchain.toml"
  printf '[workspace]\nmembers = ["crates/poot-npu"]\nresolver = "3"\n' >"$dir/Cargo.toml"
  printf '[package]\nname = "poot-npu"\nversion = "0.0.0"\nedition = "2024"\n' >"$package/Cargo.toml"
  printf 'pub const SOURCE: &[u8] = include_bytes!("%s");\n' "$include" >"$dir/$embedder"
  printf '%s\n' 'mod aie_compile {' '    pub mod driver;' '}' \
    'fn main() { std::io::Write::write_all(&mut std::io::stdout(), aie_compile::driver::SOURCE).unwrap(); }' \
    >"$package/src/main.rs"
  printf 'the driver of %s\n' "${dir##*/}" >"$dir/$embedded"
}

make_embedding_checkout "$work/embed-b"
make_embedding_checkout "$work/embed-a"

# embeds <checkout>: build in <checkout> and fail unless the binary holds that checkout's file
embeds() {
  local got
  if ! (cd "$work/$1" && RUSTC_WRAPPER= CARGO_TARGET_DIR="$work/embed-target" \
    cargo build -q --offline -p poot-npu >"$work/embed.log" 2>&1); then
    echo "FAIL: the embedding build of $1 failed:" >&2
    cat "$work/embed.log" >&2
    exit 1
  fi
  got=$("$work/embed-target/debug/poot-npu")
  if [ "$got" != "the driver of $1" ]; then
    echo "FAIL: $1, building into the shared target dir, holds \`$got\` for its $embedded." >&2
    echo "A file compiled in has to be inside the package that embeds it." >&2
    exit 1
  fi
}

embeds embed-a
embeds embed-b
embeds embed-a
echo "cargo freshness: each checkout sharing a target dir embeds its own $embedded"
