#!/usr/bin/env bash
# Create the training environment (.venv-train) on a GPU machine. Run from the repository root.
#   bash jobs/setup_train_env.sh            # CUDA 12.8 wheels (driver >= 570)
#   CUDA_TAG=cu126 bash jobs/setup_train_env.sh
# Needs uv (https://docs.astral.sh/uv/; `pip install --user uv` also works) and a CUDA toolkit
# (nvcc) only if causal-conv1d has no prebuilt wheel for this torch/CUDA pair.
set -euo pipefail
CUDA_TAG=${CUDA_TAG:-cu128}
TORCH_VERSION=${TORCH_VERSION:-2.11.0}   # tested; transformers is pinned in requirements-train.txt
PY=.venv-train/bin/python

command -v uv >/dev/null || { echo "uv not found: pip install --user uv"; exit 1; }
[ -x "$PY" ] || uv venv --python 3.11 .venv-train
uv pip install --python "$PY" "torch==${TORCH_VERSION}" torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
uv pip install --python "$PY" -r requirements-train.txt
# Fast Gated DeltaNet kernels; without them transformers uses a slow PyTorch reference path.
uv pip install --python "$PY" flash-linear-attention
uv pip install --python "$PY" --no-build-isolation causal-conv1d \
    || echo "WARNING: causal-conv1d did not install (training still works, slower)"
env -u PYTHONPATH "$PY" - <<'PYEOF'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__, "peft", peft.__version__)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(), "bf16", torch.cuda.is_bf16_supported())
PYEOF
