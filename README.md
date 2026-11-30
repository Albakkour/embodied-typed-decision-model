Embodied typed decision model

## Training (LoRA on Qwen3.5)

Code in `src/training/`, entry points in `scripts/train.py` and `scripts/evaluate.py`.

- Backbone `Qwen/Qwen3.5-4B` (`Qwen/Qwen3.5-0.8B` for smoke tests); vision tower and projector frozen,
  LoRA on the language model (full-attention, linear-attention and MLP projections).
- Every question is answered at one decision token, the first assistant token. Only the logits of the
  candidate labels are read there and renormalized:
  `choice` -> option letters `A`..`J`, `noul` -> `yes` / `no`,
  `score` -> digits `0`..`9` (expected value over bins; provisional until the group fixes the Score readout).
- Loss: cross-entropy over the candidate labels (soft two-hot target for Score).
- Mixture: one weight per stream in the config; train/val split by episode hash.
- Calibration: one temperature per question type, fitted on val (`scripts/evaluate.py`), reported on test
  with accuracy, NLL, Brier and ECE per source.

Setup (separate from the LIBERO environment):
```bash
uv venv --python 3.11 .venv-train
uv pip install --python .venv-train/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-train/bin/python -r requirements-train.txt
# Strongly recommended on the training GPU: fast kernels for the Gated DeltaNet layers
# (without them transformers falls back to a slow PyTorch reference implementation).
uv pip install --python .venv-train/bin/python flash-linear-attention causal-conv1d
```

Run (from the repository root; `data.root` in the config points to the folder that holds `out/`):
```bash
.venv-train/bin/python scripts/train.py configs/train_smoke.yaml          # 0.8B, 20 steps, fits 4 GB
.venv-train/bin/python scripts/evaluate.py configs/train_smoke.yaml --adapter runs/smoke/final --max-records 80
.venv-train/bin/python scripts/train.py configs/train_qwen3.5-4b.yaml     # needs >= 24 GB GPU
.venv-train/bin/python -m pytest tests/test_training_core.py
```
On machines with ROS sourced, prefix the commands with `env -u PYTHONPATH`.

Open points: stream weights are placeholders; S3 images must be extracted first (see the data workspace README) and
records whose image is missing are skipped; the robot state is passed as plain numbers
because its layout still differs per source (e.g. RT-1 stores a quaternion).
