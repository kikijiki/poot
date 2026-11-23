#!/usr/bin/env bash
# Build llama-perplexity (CPU backend only: the rows run it with -ngl 0 -dev none) at each llama.cpp commit the
# llamacpp_* rows pin, into $POOT_LLAMA_CPP_DIR/<commit>/{bin,lib} (the justfile's `llama_cpp_dir`), outside the
# repo. The pins: d812350 (v0.6.0: the KL and LongRoPE rows) and cd959ba (v0.9.0: the IQ1 and TQ1 rows); a row
# asserts the binary's `--version` names its commit. Needs network on the first run (a blobless clone).
# The compiler is part of the reference: the IQ1 rows' gates were measured on a GNU-built llama-perplexity
# (`--version`: "built with GNU 16.2.0") and pass against a gcc build, while the same commit built with clang
# changes llama.cpp's own IQ1 output enough to fail the NLL gate (POOT-1640 receipt). So this builds with
# gcc/g++ whatever CC and CXX the devshell exports, with the host's ISA (GGML_NATIVE).
#   nix shell nixpkgs#cmake nixpkgs#gnumake nixpkgs#gcc -c scripts/build-llamacpp.sh [commit...]
# The rows assert the reference's compiler and ISA (`ReferenceBuild` in llamacpp_kl_tests.rs). POOT-1646 measured how
# far the reference moves with each: LLAMA_VARIANT=gcc-avx2 or clang-native builds the other toolchains into
# `$dir/variants/<variant>/<commit>/` (same layout), which the rows refuse and the noise measurement scores explicitly:
#   nix shell nixpkgs#cmake nixpkgs#gnumake nixpkgs#gcc nixpkgs#clang -c env LLAMA_VARIANT=clang-native scripts/build-llamacpp.sh cd959ba
set -euo pipefail
# nix's compiler wrapper drops -march=native unless told otherwise; without it ggml builds scalar (no AVX) and a
# 6144-token f16 reference window takes over an hour.
export NIX_ENFORCE_NO_NATIVE=0
variant=${LLAMA_VARIANT:-gcc-native}
isa_flags=(-DGGML_NATIVE=ON)
case $variant in
gcc-native) export CC=gcc CXX=g++ ;;
gcc-avx2) # AVX2, FMA and F16C without AVX-512: what a machine without AVX-512 builds natively.
    export CC=gcc CXX=g++
    isa_flags=(-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF) ;;
clang-native) export CC=clang CXX=clang++ ;;
*) echo "unknown LLAMA_VARIANT $variant" >&2; exit 2 ;;
esac
dir=${POOT_LLAMA_CPP_DIR:-$HOME/.local/share/poot-tools/llama.cpp}
out=$dir
[ "$variant" = gcc-native ] || out=$dir/variants/$variant
src=$dir/.src
commits=("$@")
[ ${#commits[@]} -gt 0 ] || commits=(d812350 cd959ba)
[ -d "$src" ] || git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp "$src"
for commit in "${commits[@]}"; do
    tree=$dir/.tree-$commit
    work=$dir/.build-$commit-$variant
    [ -d "$tree" ] || git -C "$src" worktree add --detach "$tree" "$commit"
    cmake -S "$tree" -B "$work" -DCMAKE_BUILD_TYPE=Release "${isa_flags[@]}" \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib'
    cmake --build "$work" --target llama-perplexity -j "$(nproc)"
    mkdir -p "$out/$commit/bin" "$out/$commit/lib"
    cp "$work/bin/llama-perplexity" "$out/$commit/bin/"
    cp -P "$work"/bin/*.so* "$out/$commit/lib/"
    "$out/$commit/bin/llama-perplexity" --version
done
