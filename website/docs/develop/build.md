---
id: build
title: Build
sidebar_position: 2
---

# Build

poot is a Rust workspace. The repo pins nightly Rust, LLVM (for kernel lowering) and Vulkan through Nix.

## Prerequisites

Enter the dev shell. It provides the right `rustc`, `llc` and Vulkan loader; outside it you hit the wrong `rustc` or a missing `llc` target.

```bash
nix develop
```

For NPU builds, enter the matching dev shell instead: `nix develop .#npu` (AMD XDNA2, Peano and IRON) or `nix develop .#npu-intel` (Intel NPU, Level Zero).

Check that both kernel targets and a GPU are visible.

```bash
llc --version | grep -iE 'spirv|nvptx'   # both targets present
vulkaninfo | grep -i 'deviceName'         # a GPU is visible
```

## Build poot

Build the whole workspace.

```bash
just build
```

Run cargo from inside the checkout you build, so that its `.cargo/config.toml` applies. `poot-serve` and the
benchmark runner state the commit they were built from, and refuse to build without that config.

Run `just` with no arguments to list the other recipes. These are the everyday ones:

| Recipe | What it does |
| --- | --- |
| `just check` | `cargo check` over the workspace |
| `just clippy` | Lints |
| `just fmt` | Formats every crate |

## Build a binary that runs a model

Pass `--release` for anything that runs a real model or dispatches on the GPU hot path. Debug builds are much slower.

```bash
cargo build --release -p poot-llm --features cli --bin poot
```

## Backends and features

Backends are selected at runtime with `--backend`. See [the supported backends](../serve/choosing-a-backend.md#supported-backends).

- Every GPU backend (`wgpu`, `rocm`, `ptx`, `vulkan`) is built into every binary; the NPU backends (`vpu`, `xdna`) require their Cargo feature.
- A backend whose device is absent is refused when it opens.
- `auto` probes devices, not features.

[Backends](../architecture/backends.mdx) covers codegen targets, dispatch models and capability notes.

## Kernel disk cache

Compiled kernels are cached on disk and reused across processes.

| Setting | Effect |
| --- | --- |
| `POOT_KERNEL_CACHE_DIR` | Cache directory, else `$XDG_CACHE_HOME/poot/kernels`, else `~/.cache/poot/kernels` |
| `POOT_KERNEL_CACHE=0` (or `off`, `false`) | Disable the cache: nothing is kept on disk |

An entry is named by the LLVM IR of its kernel, the compiler and its version, and the code that runs the compiler. A change to poot that alters a kernel, or an LLVM upgrade, compiles that kernel again and never serves the old one, so builds of different checkouts can share a directory.

The cache holds code the device runs, so the cache directory, and the directories poot makes in it, must be yours alone:

- poot creates them with mode `0700`. If one of them is a symlink, belongs to another user or gives anyone else any permission (a directory you made with the usual `0755` does), poot changes nothing, logs a warning and runs without the cache.
- If such a directory of yours was only readable by others, `chmod 700` is enough. If anyone else could write it, delete it.
- An entry is loaded only if it is a regular file you own that nobody else can write. Any other is compiled again.
- A cache keeps using the directories it opened, even if others are put at their paths. If they are removed while it is open, it does not make them again: it compiles kernels and keeps none. A restart makes them anew.
- External compilers never work in the cache directory. They get a private directory under `TMPDIR`. `TMPDIR` must be a
  directory where other users cannot rename your files, as a sticky `/tmp` is.

The cache prunes itself when it opens. Whole directories of an older compiler or toolchain go once they are past the eight most recent and have been idle for more than a day. Inside an active directory, individual entries (compiled kernels and register verdicts) have their last-use time refreshed on a hit and are removed once they go unused for more than a week.

## Run a binary outside the dev shell

A binary built in the dev shell links that shell's glibc. Outside the shell, for example on a pod, use one of these:

- a host glibc of at least 2.39
- the toolchain libraries bundled next to the binary

To check your work, see [Test](./test.md).
