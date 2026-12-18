#!/usr/bin/env bash
# Blackwell (sm_120) torch for the transformers venv. The baked /opt/tf-venv now ships a cu132 torch, which
# keeps sm_80/86/89 and supports sm_120; if an older pod/venv has a pre-cu13 torch (missing sm_120 kernels,
# "CUDA error: no kernel image is available for execution on the device"), this reinstalls torch from the cu132
# index on a Blackwell GPU, keeping the transformers pin, then proves a CUDA matmul runs. On any other GPU it
# does nothing. Idempotent. Run on the pod by run-sweep.sh before the sweep; it lives beside the runner because
# the orchestrator syncs runners/torch to the pod, not setup/. The torch build lands in each row's framework_version.
set -euo pipefail

PY="${POOT_BENCH_TORCH_PYTHON:-/opt/tf-venv/bin/python}"
export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"

cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '[:space:]')"
major="${cap%%.*}"
if [ -z "$major" ] || [ "$major" -lt 12 ]; then
  echo "blackwell-torch: compute capability '${cap:-unknown}' is not Blackwell; torch left as baked"
  exit 0
fi

if "$PY" -c 'import torch, sys; sys.exit(0 if "+cu13" in torch.__version__ else 1)'; then
  echo "blackwell-torch: torch is already a cu13 build"
else
  echo "blackwell-torch: sm_$cap GPU, reinstalling torch (cu132) in $PY"
  uv pip install --python "$PY" --torch-backend=cu132 --reinstall-package torch "transformers==5.27.1" torch
fi

"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
assert torch.isfinite((x @ x).float().sum()).item(), "cuda matmul is not finite"
print("blackwell-torch: torch", torch.__version__, "cuda matmul ok on", torch.cuda.get_device_name(0))
PY
