Embodied typed decision model

## Decision data (schema v2)

All streams write schema v2 records (`src/data/decision_v2.py`, described with examples in
`docs/schema_v2.md`), aligned with System1-Arena (arXiv 2610.21244): a `state` of named text
fields, several typed `questions` (`choice` / `noul` / `score`) with `instructions` and described
options (`criteria`), and `gold` labels with an optional soft `dist`. The training loader
flattens every record into one example per question; v1 files (one question per line) still load.

Converters (run them with the TensorFlow environment of the data workspace, which holds `data/` and `out/`):
```bash
R=embodied-typed-decision-model/scripts
.venv/bin/python -I $R/convert_rlds_actions.py bridge data/s2/bridge out/v2/s2/bridge --img-dir out/s2/bridge/img \
    --exclude-audit out/audit/bridge_label_audit.json out/audit/bridge_instruction_audit/exclusions.json
.venv/bin/python -I $R/convert_rlds_actions.py rt1 data/s2/rt1 out/v2/s2/rt1 --img-dir out/s2/rt1/img
.venv/bin/python -I $R/convert_rlds_actions.py libero data/s1/libero_rlds out/v2/s1/libero_demo   # images mirrored, own img/ folder
.venv/bin/python -I $R/convert_robovqa.py data/s3_robovqa out/v2/s3/robovqa --img-dir out/s3/robovqa/img --holdout-goals 15
.venv/bin/python -I $R/convert_ebman.py data/eb_man_traj/eb-man_dataset_multi_step.json out/v2/s3/ebman
.venv/bin/python -I $R/convert_eb_alfred.py data/eb_alfred_traj/eb-alfred_dataset_multi_step.json out/v2/s3/eb_alfred
.venv/bin/python -I $R/convert_s4.py data/s4 out/v2/s4
python scripts/convert_s1_samples.py <dataset.jsonl> <out_dir>      # S1 simulated candidates
# then remove identical frames shared across splits (same trajectory under two ids, clips ending on one frame)
.venv/bin/python -I $R/dedupe_frames.py out/v2/s2/bridge out/s2/bridge
.venv/bin/python -I $R/dedupe_frames.py out/v2/s2/rt1 out/s2/rt1
.venv/bin/python -I $R/dedupe_frames.py out/v2/s3/robovqa out/s3/robovqa
.venv/bin/python -I $R/dedupe_frames.py out/v2/s3/ebman data/eb_man_traj
```
S1 and S2 build their records only through `src/conversion/shared_contract.py`, so state fields,
question wording and option ids are identical.

Text-only shortcut check (the rule for keeping a question family is in `docs/schema_v2.md`):
```bash
.venv/bin/python -I $R/check_text_shortcuts.py out/v2/s2/rt1/decisions_train.jsonl out/v2/s2/rt1/decisions_test.jsonl \
    [--hide previous_actions]
```
Families that fail it are left out with `data.exclude_questions`, and state fields that give the
answer away are removed from the prompt with `data.hide_state_fields` (see `configs/*_v2.yaml`).

Validation of all v2 files (integrity, split leaks, answer leaks, labels against the source data,
the shortcut rule and the loader; torch environment, about 2 minutes, exit code 1 on any failure):
```bash
env -u PYTHONPATH .venv-train/bin/python scripts/validate_decisions.py   # -> ../out/audit/validation_report.json
```

## Training (LoRA on Qwen3.5)

Code in `src/training/`, entry points in `scripts/train.py` and `scripts/evaluate.py`.

- Backbone `Qwen/Qwen3.5-4B` (`Qwen/Qwen3.5-0.8B` for smoke tests); vision tower and projector frozen,
  LoRA on the language model (full-attention, linear-attention and MLP projections).
- Every question is answered at one decision token, the first assistant token. Only the logits of the
  candidate labels are read there and renormalized:
  `choice` -> option letters `A`..`J`, `noul` -> `yes` / `no`,
  `score` -> digits: v1 uses 10 bins over [0, 1], v2 one digit per described level `0`..`n-1`
  (prediction = expected value; provisional until the group fixes the Score readout).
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
