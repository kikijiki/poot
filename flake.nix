{
  description = "poot - devshell: pinned Rust nightly (+rustc-dev) + system LLVM 22 (NVPTX+SPIR-V) + Vulkan + ROCm";

  inputs = {
    # Match the host channel (NixOS 26.05) so LLVM/Mesa come from the binary cache, not a source build.
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # Package recipes for XRT, the amdxdna userspace plugin, Peano (llvm-aie) and IRON (mlir-aie) for the
    # XDNA2 NPU (POOT-1118), pinned by revision and instantiated against THIS flake's nixpkgs (not its
    # `packages` output): one glibc/libstdc++ closure, so a poot binary can link libxrt without mixing
    # runtimes. `flake = false` also keeps its nixpkgs/nix-darwin inputs out of flake.lock.
    # See https://github.com/noamsto/nix-amd-ai (retrieved 2026-10-11).
    nix-amd-ai = {
      url = "github:noamsto/nix-amd-ai/756e66909fc4cb48d2f655c42cfd5dc3364120e1";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, flake-utils, rust-overlay, nix-amd-ai }:
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (system:
      let
        overlays = [ (import rust-overlay) ];
        pkgs = import nixpkgs { inherit system overlays; };

        # Pinned nightly with rustc internals (single source of truth: ./rust-toolchain.toml). The kernel
        # codegen path (#[kernel] -> LLVM -> SPIR-V/PTX) links rustc_private, so the toolchain is pinned
        # exactly and bumped deliberately. The graph-IR / tracer / executor crates are plain host Rust.
        rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;

        # System LLVM 22 (NVPTX + SPIR-V targets are built by default in nixpkgs). Only the `llc` binary is
        # used; LLVM is not built here.
        llvm = pkgs.llvmPackages_22;

        # TheRock ROCm SDK (nightly): amdclang with GFX11.7 WMMA support. nixpkgs's rocm-toolchain
        # (rocm-7.2.3, LLVM 22.0.0) cannot select WMMA intrinsics for gfx1151; TheRock's LLVM (22.1+) can.
        # The tarball is the gfx1151 family (nix/therock-rocm.nix `target`); another AMD family needs its own
        # `target` and `hash`. TheRock ships no `llc`: the AMDGPU compile goes through its clang.
        # See https://github.com/ROCm/TheRock, https://github.com/hellas-ai/nix-strix-halo
        therockRocm = pkgs.callPackage ./nix/therock-rocm.nix {};

        # ROCm / HSA runtime for the AMD iGPU path (card 106), default devShell only. ROCm 7.2.x in
        # nixos-26.05 covers gfx1151 (Strix Halo). rocm-runtime ships libhsa-runtime64.so.1 (HSA runtime +
        # KFD ioctl; hsakmt merged there in 2025-03). The compiler and the device-libs bitcode come from
        # TheRock above, not from nixpkgs.
        rocm = pkgs.rocmPackages;

        # XDNA2 NPU toolchain (POOT-1118, designs/npu-device-641.md): XRT (native API headers + libraries +
        # xrt-smi) with the amdxdna userspace plugin, Peano (llvm-aie, `llc --march=aie2p`) and IRON
        # (mlir-aie, `aiecc`). The recipes come from the pinned `nix-amd-ai` input and are built against this
        # flake's nixpkgs; Peano and mlir-aie repackage the upstream release wheels by hash. The kernel
        # driver (amdxdna, /dev/accel/accel0) is the host's, not nix's.
        #
        # Pinned versions (the `nix-amd-ai` input in flake.lock is the single pin; bump it deliberately):
        #   XRT            Xilinx/XRT e9db9ab15f10173f8d2fc93ff92ab4c7eb09d2e6 (library 2.26.0)
        #   amdxdna plugin amd/xdna-driver e2fad18d9510c1894122d30531b035d181afd828 (branch 1.9)
        #   Peano          Xilinx/llvm-aie wheel 21.0.0.2026080301+c9c5ecb7 (llc registers aie2p)
        #   IRON           Xilinx/mlir-aie wheel 1.4.2 (aiecc)
        # The devshell banner prints the resolved versions; `$POOT_AIE_IRON --version` the link driver's.
        xrt = pkgs.callPackage "${nix-amd-ai}/pkgs/xrt" {};
        xrtPluginAmdxdna = pkgs.callPackage "${nix-amd-ai}/pkgs/xrt-plugin-amdxdna" { inherit xrt; };
        peano = pkgs.callPackage "${nix-amd-ai}/pkgs/llvm-aie" {};
        mlirAie = pkgs.callPackage "${nix-amd-ai}/pkgs/mlir-aie" { llvm-aie = peano; };

        # One XRT prefix: the core runtime plus the amdxdna plugin beside it (XRT loads
        # libxrt_driver_xdna.so from the directory libxrt_core lives in). XILINX_XRT names it.
        xrtPrefix = pkgs.runCommand "xrt-with-amdxdna" {} ''
          mkdir -p $out
          cp -rs ${xrt}/opt/xilinx/xrt/* $out/
          chmod -R u+w $out
          ln -sf ${xrtPluginAmdxdna}/opt/xilinx/xrt/lib/libxrt_driver_xdna* $out/lib/
        '';

        # The mlir-aie release and Peano revision poot-npu is built for: its aie-toolchain.pin, which it compiles
        # in and holds the link driver to.
        aiePin = key:
          let
            lines = pkgs.lib.splitString "\n" (builtins.readFile ./crates/poot-npu/aie-toolchain.pin);
            line = pkgs.lib.findFirst (pkgs.lib.hasPrefix "${key} ")
              (throw "crates/poot-npu/aie-toolchain.pin has no `${key}` line") lines;
          in
          pkgs.lib.removePrefix "${key} " line;

        # The IRON link driver `$POOT_AIE_IRON` names (crates/poot-npu/aie-link/poot-aie-link.py): pinned
        # interpreter, PYTHONPATH and Peano, so the wrapper's bytes change with the toolchain (poot-npu hashes
        # them). The shell keeps this checkout's driver as it was when entered, and a poot-npu built from another
        # revision of the script refuses it. It is assembled only from the packages the pin names. Peano's package
        # version carries the first eight digits of its revision; poot-npu compares all of it at run time.
        pootAieLink =
          assert pkgs.lib.assertMsg (mlirAie.version == aiePin "mlir-aie")
            "crates/poot-npu/aie-toolchain.pin names mlir-aie ${aiePin "mlir-aie"}, and the flake's package is ${mlirAie.version}";
          assert pkgs.lib.assertMsg (pkgs.lib.hasSuffix "+${builtins.substring 0 8 (aiePin "peano")}" peano.version)
            "crates/poot-npu/aie-toolchain.pin names Peano ${aiePin "peano"}, and the flake's package is ${peano.version}";
          pkgs.writeShellScriptBin "poot-aie-link" ''
            export PYTHONPATH=${mlirAie.passthru.pythonPath}
            export PEANO_INSTALL_DIR=${peano}
            export PATH=${mlirAie}/bin:$PATH
            exec ${mlirAie.passthru.python.interpreter} ${./crates/poot-npu/aie-link/poot-aie-link.py} "$@"
          '';

        # Intel's prebuilt NPU user-mode stack (POOT-1164): the Level Zero NPU driver and the vendor graph
        # compiler it dlopens to turn an OpenVINO graph into a blob. nixpkgs' flake pin ships an older driver
        # and no compiler, and the two must be one release, so both come from the pinned upstream release tarball
        # (the sha256 is the one GitHub publishes for the asset). The tarball is untrusted data: only two .deb
        # members are unpacked, nothing in them runs at build time beyond the patching of ELF headers.
        npuUserMode = pkgs.stdenv.mkDerivation rec {
          pname = "intel-npu-user-mode";
          version = "1.38.0.20260910";
          src = pkgs.fetchurl {
            url = "https://github.com/intel/linux-npu-driver/releases/download/v1.38.0/linux-npu-driver-v${version}-34487311128-ubuntu2404.tar.gz";
            hash = "sha256-HvzUtgwiq+51HY8nBZYsvMKlad5Fx+DmcM8Ir7/NwdI=";
          };
          sourceRoot = ".";
          nativeBuildInputs = [ pkgs.dpkg pkgs.autoPatchelfHook ];
          buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.onetbb pkgs.zlib pkgs.zstd ];
          unpackPhase = ''
            tar -xzf $src --wildcards '*intel-driver-compiler-npu_*.deb' '*intel-level-zero-npu_*.deb'
            for deb in intel-driver-compiler-npu_*.deb intel-level-zero-npu_*.deb; do
              dpkg-deb -x "$deb" unpacked
            done
          '';
          installPhase = ''
            mkdir -p $out/lib
            cp -P unpacked/usr/lib/x86_64-linux-gnu/*.so* $out/lib/
          '';
        };

        # TheRock's hardware-counter tools (POOT-1443). Its rocprofv3 and rocprofv3-avail link libatomic.so.1 and
        # libstdc++.so.6, which the tarball does not ship and a nix shell does not expose, so a bare run fails at
        # load time. They also need TheRock's own libhsa-runtime64 and libhsa-amd-aqlprofile64: the shell puts
        # nixpkgs's older rocm-runtime on the library path, and against that the profiler sees mismatched HSA
        # tables ("aqlprofile API table load failed"). The wrapper sets both for the tool and the program it
        # profiles, and nothing else: the shell's own library path is untouched.
        rocprofTools = pkgs.runCommand "therock-rocprof-tools" { nativeBuildInputs = [ pkgs.makeWrapper ]; } ''
          for tool in rocprofv3 rocprofv3-avail; do
            makeWrapper ${therockRocm}/bin/$tool $out/bin/$tool \
              --prefix LD_LIBRARY_PATH : ${therockRocm}/lib \
              --suffix LD_LIBRARY_PATH : ${pkgs.stdenv.cc.cc.lib}/lib
          done
        '';

        # Environment shared by every devShell that builds the workspace.
        #
        # An existing CARGO_TARGET_DIR is respected (`poot-cargo` sets one per slot, see below); a plain
        # `nix develop` build with none set uses cargo's own default, `target/` in the worktree, which is removed
        # with the worktree. The shell used to default to one shared ~/.cache/poot-shell-target that no prune
        # script reached and that grew to 913 GiB (POOT-1342).
        #
        # Invariant: a shared target dir is only safe with checksum freshness on. Cargo's unit hash for path
        # packages omits the worktree path, so default mtime freshness can reuse an artifact built from
        # another worktree's different source (observed: E0432 flakiness). That is enabled by the committed
        # .cargo/config.toml (`[unstable] checksum-freshness` plus `[build] fingerprint = "content"`; the
        # flag alone is a silent no-op), not by this shell: config travels with the worktree and covers
        # cargo invocations that never enter it. `just cargo-freshness` proves it.
        #
        # Optional dev-box accelerators, none of which the committed build depends on:
        #  - kache (https://github.com/kunobi-ninja/kache), a content-addressed rustc output cache. It is
        #    used as the rustc wrapper only when it is on PATH and the caller has not set RUSTC_WRAPPER
        #    (`RUSTC_WRAPPER= nix develop` opts out). `kache doctor` checks the setup.
        #  - poot-cargo, a per-machine slot wrapper that gives each concurrent build its own target dir
        #    (~/.cache/poot-cargo-target{,-2,-3}) and wipes a slot dir when disk runs low. It sets
        #    CARGO_TARGET_DIR itself; it is not in this repository.
        #  - /tmp/poot-gpu.lock, a convention for one device job at a time across cargo invocations:
        #    `flock /tmp/poot-gpu.lock cargo nextest run --test-threads=1 ...`. Nothing in the repository
        #    takes it; .config/nextest.toml serializes device tests within one nextest run only.
        cargoEnv = ''
          if [ -z "''${RUSTC_WRAPPER+x}" ] && command -v kache >/dev/null 2>&1; then
            export RUSTC_WRAPPER=kache
          fi
        '';
      in {
        devShells.default = pkgs.mkShell {
          packages = [
            rustToolchain

            llvm.llvm            # llc / opt / llvm-as  (the SPIR-V + NVPTX emitter)
            llvm.clang           # wrapped clang for host C/C++
            llvm.clang-unwrapped # raw clang for cross-target HLSL->SPIR-V (no nix cc-wrapper hardening flags)
            llvm.libclang        # libclang for kernelgen bindgen (rustc_public host bindings)

            pkgs.spirv-tools # spirv-dis / spirv-val / spirv-as

            pkgs.vulkan-loader
            pkgs.vulkan-headers
            pkgs.vulkan-tools             # vulkaninfo
            pkgs.vulkan-validation-layers
            pkgs.mesa                     # RADV/ANV Vulkan ICD, from this flake's own pinned glibc (see shellHook)

            pkgs.pkg-config
            pkgs.patchelf # poot-orchestrator points the runner at the pod's glibc loader

            # ROCm / HSA stack for the AMD iGPU path (card 106). clr (HIP runtime) is not linked: raw HSA via
            # libhsa-runtime64.so.1 from rocm-runtime. The AMDGPU compiler (amdclang, with the device
            # libs) is TheRock's; see POOT_AMD_CLANG below.
            rocm.rocm-runtime        # libhsa-runtime64.so.1: HSA runtime + KFD
            rocm.rocminfo            # rocminfo CLI, confirms gfx1151 iGPU visibility
            rocprofTools             # rocprofv3 / rocprofv3-avail: hardware counters (`just profile-rocm-kernel`)

            pkgs.just          # task runner, recipes in ./justfile
            pkgs.jq            # JSON queries in scripts/test-model-free.sh
            pkgs.cargo-nextest # test runner
            pkgs.cargo-machete # unused-dependency check (`just machete`)
            pkgs.cargo-deny    # supply-chain policy: advisories, bans, licences, sources (`just deny`, deny.toml)

            pkgs.prettier # markdown autoformatter (`just docs-fix`)
            pkgs.lychee   # broken-link checker for the docs (`just docs-check`)
            pkgs.resvg    # pinned SVG rasteriser for `just diagrams` (website/diagrams -> PNG)

            pkgs.bun    # JS runtime + package manager for the Docusaurus site in ./website (`just site-dev` / `site-build`)
            pkgs.nodejs # Node runtime the Docusaurus toolchain shells out to

            pkgs.python3Packages.huggingface-hub # `hf` CLI, for downloading model weights
          ];

          shellHook = ''
            ${cargoEnv}
            # The patched wgpu-hal the workspace [patch.crates-io] points at (patches/wgpu-hal/README.md). A no-op while
            # current; on failure it leaves no directory, so cargo fails instead of building the unpatched crate.
            if top="$(git rev-parse --show-toplevel 2>/dev/null)" && [ -x "$top/scripts/wgpu-hal-patched.sh" ]; then
              "$top/scripts/wgpu-hal-patched.sh" >&2 || echo "wgpu-hal-patched.sh FAILED: cargo will not build until it succeeds" >&2
            fi
            # Put system LLVM's llc ahead of anything the rust toolchain exposes.
            export PATH="${llvm.llvm}/bin:$PATH"
            # The only fonts `just diagrams` renders with (resvg skips the host's fonts), so the PNGs are byte-stable.
            export POOT_DIAGRAM_FONT_DIR="${pkgs.dejavu_fonts}/share/fonts/truetype"
            export LIBCLANG_PATH="${llvm.libclang.lib}/lib"
            export CLANG_HLSL="${llvm.clang-unwrapped}/bin/clang"   # unwrapped clang for HLSL->SPIR-V

            # ---- Real-GPU Vulkan ICD discovery from this flake's own pinned Mesa ----
            # Pin the hardware ICDs (avoiding the lavapipe/llvmpipe software fallback): both AMD RADV (the dev
            # box, a Ryzen AI Max+ 395 / Radeon 8060S) and Intel ANV (the Lunar Lake laptop, an Arc 140V). The
            # loader lists the devices of every manifest named, and a driver with no device of its vendor on the
            # machine lists none, so each machine sees its own GPU. Naming one manifest hid the Arc: `pkgs.mesa`
            # ships both, so the RADV one was always found and named alone.
            #
            # Deliberately NOT /run/opengl-driver (the host's NixOS `hardware.graphics` Mesa): that one
            # tracks the host's own nixpkgs channel, independent of this flake's pin. A host rebuild moved
            # it to a newer glibc than this shell's (2.44 vs the 2.42 this flake pins), and the loader
            # (built against this shell's glibc) then failed to load the host driver's libLLVM with a
            # GLIBC_2.44 symbol-version error - "Found no drivers!". Sourcing the ICD json from
            # `pkgs.mesa` instead keeps loader, driver and glibc all from the same pinned closure; each ICD
            # json's `library_path` is an absolute store path, and the driver .so resolves its own deps
            # (libLLVM, libdrm, ...) via its own RUNPATH, so no LD_LIBRARY_PATH entry is needed for it.
            hw_icds=""
            for vendor in radeon intel; do
              icd="$(ls ${pkgs.mesa}/share/vulkan/icd.d/"$vendor"_icd*.json 2>/dev/null | head -1)"
              [ -n "$icd" ] && hw_icds="''${hw_icds:+$hw_icds:}$icd"
            done
            if [ -n "$hw_icds" ]; then
              export VK_ICD_FILENAMES="$hw_icds"
              export VK_DRIVER_FILES="$hw_icds"
            else
              echo "poot: WARN no RADV/ANV Vulkan ICD found under ${pkgs.mesa}/share/vulkan/icd.d"
            fi
            # libvulkan.so.1 itself is usually dlopen'd by name (wgpu/ash), which does not consult a
            # binary's RUNPATH, so the loader still needs to be on LD_LIBRARY_PATH explicitly.
            export LD_LIBRARY_PATH="${pkgs.vulkan-loader}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export VK_LAYER_PATH="${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d"
            export WGPU_BACKEND=vulkan

            # ---- ROCm / HSA (AMD iGPU, card 106) ----
            # Detected AMD GPU ISA targets, space separated (e.g. " gfx1151"), read from the KFD topology
            # (gfx_target_version is decimal: major*10000 + minor*100 + step). POOT_GPU_TARGETS, when set
            # (even to the empty string), replaces the probe: that is how a box without the hardware
            # exercises the gates below.
            if [ -z "''${POOT_GPU_TARGETS+x}" ]; then
              POOT_GPU_TARGETS=""
              for props in /sys/class/kfd/kfd/topology/nodes/*/properties; do
                [ -r "$props" ] || continue
                ver="$(sed -n 's/^gfx_target_version //p' "$props")"
                [ "''${ver:-0}" -gt 0 ] || continue
                POOT_GPU_TARGETS="$POOT_GPU_TARGETS $(printf 'gfx%d%x%x' $((ver / 10000)) $((ver / 100 % 100)) $((ver % 100)))"
              done
            fi

            # Strix Halo workaround: kernel 7.1.1 reported gfx1100 for the Radeon 8060S, and without
            # HSA_OVERRIDE_GFX_VERSION ROCm dispatch failed opaquely (spec 120). Forcing it on other AMD
            # hardware would misdirect dispatch, so it is set only when a gfx1151 agent is detected. The
            # caller can override (''${VAR-default} applies only when VAR is unset, so
            # `HSA_OVERRIDE_GFX_VERSION= nix develop` disables it). Set early so hsa_init sees it.
            case " $POOT_GPU_TARGETS " in
              *" gfx1151 "*) export HSA_OVERRIDE_GFX_VERSION="''${HSA_OVERRIDE_GFX_VERSION-11.5.1}" ;;
            esac

            # ROCm runtime libs on LD_LIBRARY_PATH.
            export LD_LIBRARY_PATH="${rocm.rocm-runtime}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

            # poot-codegen's Target::AmdGcn invokes $POOT_AMD_CLANG (amdclang) for the final HSACO compile
            # step; it adds the PT_AMDGPU_HSA_LOAD_* program headers that
            # `hsa_executable_load_agent_code_object` requires (llc alone yields a relocatable that fails
            # to load with HSA_STATUS_ERROR_INVALID_CODE_OBJECT, 0x1010). See target AmdGcn in
            # crates/poot-codegen/src/lib.rs. This is TheRock's amdclang (GFX11.7 WMMA-capable, and the
            # tarball has no llc, and a bare llc object cannot be loaded anyway).
            export POOT_AMD_CLANG="${therockRocm}/llvm/bin/clang"

            # poot-codegen's Target::AmdGcn passes --rocm-device-lib-path to the clang above (ockl +
            # oclc_isa_version_1151 + oclc_wavefrontsize64 + oclc_finite_only_off + oclc_unsafe_math_off);
            # this points it at TheRock's bitcode dir.
            export POOT_ROCM_DEVICE_LIBS="${therockRocm}/lib/llvm/amdgcn/bitcode"

            # ---- NVIDIA PTX lane: libcuda.so comes from the host driver, not nixpkgs ----
            # cudarc (poot-ptx-runtime) uses the `dynamic-loading` feature: it dlopens libcuda.so.1 at
            # runtime rather than linking it, so the crate builds with no CUDA toolkit in this closure and
            # the lookup happens only when a PTX executor is actually constructed. On an NVIDIA host (e.g. a
            # RunPod pod) that library lives under /run/opengl-driver/lib (NixOS `hardware.nvidia`), the same
            # directory the old Vulkan ICD discovery used to search. Appended, not prepended: it must never
            # come before this shell's own glibc/libdrm/libLLVM (that ordering is exactly what broke Vulkan
            # above), and it is only added when an NVIDIA driver is actually present so an AMD/Intel box
            # never routes any lookup through a host path.
            if [ -e /run/opengl-driver/lib/libcuda.so.1 ] || [ -e /run/opengl-driver/lib/libcuda.so ]; then
              export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/run/opengl-driver/lib"
            fi

            echo "poot devshell"
            echo "  rustc: $(rustc --version 2>/dev/null)"
            echo "  llc:   $(llc --version 2>/dev/null | sed -n 's/.*LLVM version/LLVM/p' | head -1)"
            echo "  llc targets: $(llc --version 2>/dev/null | grep -ioE 'spirv(32|64)?|nvptx(64)?' | sort -u | paste -sd',' -)"
            echo "  amd-clang: $($POOT_AMD_CLANG --version 2>/dev/null | head -1)"
            echo "  therock-rocm: ${therockRocm.version}"
            echo "  gpu targets: ''${POOT_GPU_TARGETS:-<none>}"
            echo "  HSA_OVERRIDE_GFX_VERSION=''${HSA_OVERRIDE_GFX_VERSION:-<unset>}"
            echo "  RUSTC_WRAPPER=''${RUSTC_WRAPPER:-<unset>}"
            echo "  VK_ICD: ''${VK_ICD_FILENAMES:-<none>}"
          '';
        };

        # The XDNA2 NPU shell (POOT-1118): the default shell plus the pinned XRT, Peano and IRON driver, for
        # `xrt-smi`, a poot-npu FFI build and the ignored real-toolchain rows. A separate shell on purpose
        # (POOT-1120): XRT builds from source (about 4 minutes cold) and Peano and mlir-aie are large
        # closures, and no default-lane test needs them: the model-free rows run the AIE orchestration
        # against scripted tools, and the one real-toolchain row is `#[ignore]`d and run by name here.
        # Folding the shell in would charge every lane that build for no row it can run.
        devShells.npu = self.devShells.${system}.default.overrideAttrs (old: {
          nativeBuildInputs = old.nativeBuildInputs ++ [ xrtPrefix peano pootAieLink ];
          shellHook = old.shellHook + ''
            # ---- XDNA2 NPU toolchain (POOT-1118) ----
            # XILINX_XRT is the prefix a poot-npu FFI shim compiles and links against (include/, lib/);
            # xrt-smi sees the device through the amdxdna plugin beside libxrt_core. POOT_AIE_LLC is the
            # Peano llc (`--version` lists the aie2p backend) and POOT_AIE_IRON the pinned link driver
            # poot-codegen's compile_aie resolves. The device node is the host's; an unreadable
            # /dev/accel/accel0 or a low memlock limit is a host setting, reported by xrt-smi itself.
            export XILINX_XRT="${xrtPrefix}"
            # XRT's xclbin.h includes <uuid/uuid.h>; the poot-npu shim build finds it here (POOT-641).
            export POOT_LIBUUID_INCLUDE="${pkgs.lib.getDev pkgs.util-linux}/include"
            export PATH="${xrtPrefix}/bin:$PATH"
            export LD_LIBRARY_PATH="${xrtPrefix}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export POOT_AIE_LLC="${peano}/bin/llc"
            export POOT_AIE_IRON="${pootAieLink}/bin/poot-aie-link"
            echo "  npu: xrt ${xrt.version}, peano ${peano.version}, mlir-aie ${mlirAie.version}"
          '';
        });

        # The Intel Level Zero shell (POOT-1163): the default shell plus the pinned Level Zero loader, the
        # Intel GPU compute runtime, IGC and gmmlib, for poot-l0-runtime's device rows on the Lunar Lake
        # laptop. A separate shell on purpose, like `.#npu`: no default-lane test needs the stack. The
        # loader finds the GPU driver (`libze_intel_gpu.so.1`) and IGC only through LD_LIBRARY_PATH on this
        # NixOS (there is no /run/opengl-driver), and with IGC missing `zeInit` aborts without saying why, so
        # all four libraries are put there together. The compute runtime's ICD is in its separate `drivers`
        # output, not `out`.
        devShells.npu-intel = self.devShells.${system}.default.overrideAttrs (old: {
          shellHook = old.shellHook + ''
            # ---- Intel Level Zero (POOT-1163) ----
            export LD_LIBRARY_PATH="${pkgs.level-zero}/lib:${pkgs.intel-compute-runtime.drivers}/lib:${pkgs.intel-graphics-compiler}/lib:${pkgs.intel-gmmlib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "  level-zero: ${pkgs.level-zero.version}, igc ${pkgs.intel-graphics-compiler.version}, compute-runtime ${pkgs.intel-compute-runtime.version}"
            # ---- Intel NPU (POOT-1164) ----
            # The NPU driver finds its vendor graph compiler by soname on this path.
            export LD_LIBRARY_PATH="${npuUserMode}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "  npu user mode: ${npuUserMode.version}"
          '';
        });
      });
}
