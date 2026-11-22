#!/usr/bin/env bash
# Build the 1394 probe inside `nix develop`: ./run.sh build, then ./probe <args>
set -euo pipefail
cd "$(dirname "$0")"
HSA_ROOT=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep rocm-runtime | head -1 | sed 's:/lib$::')
gcc -O2 -I"$HSA_ROOT/include" probe.c -L"$HSA_ROOT/lib" -lhsa-runtime64 -Wl,-rpath,"$HSA_ROOT/lib" -o probe
"$POOT_AMD_CLANG" -target amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib -O3 -x c rd.c -o rd.hsaco
