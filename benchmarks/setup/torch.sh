#!/usr/bin/env bash
# transformers v5 baseline env (+ a separate AWQ venv, since autoawq pins transformers 4.47.1).
# Run on the pod. Pins from ../runners/torch/NOTES.md. Do not reinstall torch if the base image already
# ships a CUDA 13.2 (cu132) build; that breaks fresh pods.
set -euo pipefail
PY="${POOT_BENCH_PYTHON:-python3}"

echo "== main env (transformers v5, CUDA 13.2 / cu132) =="
# Pin torch 2.16.0+cu132 explicitly if the base image's torch is not CUDA 13.2 compatible (uncomment to force):
# uv pip install --python "$PY" --torch-backend=cu132 "torch==2.16.0"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" --torch-backend=cu132 \
    "transformers==5.27.1" "tokenizers==0.23.2" \
    accelerate optimum safetensors pillow huggingface-hub bitsandbytes \
    sentencepiece protobuf pyyaml tqdm
  uv pip install --python "$PY" "gptqmodel==5.8.0" --no-build-isolation || \
    echo "WARN: gptqmodel install failed (GPTQ cells will error); continuing"
  uv pip check --python "$PY" || true
  uv pip freeze --python "$PY" > "$(dirname "$0")/../runners/torch/freeze-main.txt"
else
  $PY -m pip install --upgrade pip
  $PY -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 \
    "transformers==5.27.1" "tokenizers==0.23.2" \
    accelerate optimum safetensors pillow huggingface-hub bitsandbytes \
    sentencepiece protobuf pyyaml tqdm
  $PY -m pip install "gptqmodel==5.8.0" --no-build-isolation || \
    echo "WARN: gptqmodel install failed (GPTQ cells will error); continuing"
  $PY -m pip check || true
  $PY -m pip freeze > "$(dirname "$0")/../runners/torch/freeze-main.txt"
fi
echo "froze main env -> runners/torch/freeze-main.txt"

echo "== AWQ venv (isolated; autoawq downgrades transformers to 4.47.1) =="
$PY -m venv /opt/awq-venv
/opt/awq-venv/bin/pip install --upgrade pip
/opt/awq-venv/bin/pip install "autoawq==0.2.9" "transformers==4.47.1" "accelerate==1.2.1" safetensors pillow
/opt/awq-venv/bin/pip freeze > "$(dirname "$0")/../runners/torch/freeze-awq.txt"
echo "AWQ venv at /opt/awq-venv (run AWQ cells with POOT_BENCH_PYTHON=/opt/awq-venv/bin/python)"
