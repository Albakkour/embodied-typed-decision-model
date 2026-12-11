#!/usr/bin/env bash
# LUNARC COSMOS: pick-and-place closed loop of the JEV model card's protocol (scripts/pick_place_loop.py),
# 20 scenes (seeds 1..20), MuJoCo only (no LIBERO needed; mujoco comes with jobs/setup_libero.sh or
# `uv pip install --python .venv-train/bin/python mujoco==3.3.0`). Runs best/ of a finished run, then the base.
# Submit from the repository root:
#   sbatch -p gpua40i jobs/cosmos_pick_place.sh configs/train_qwen3.5-4b_v2.yaml
# Environment: PROTOCOLS (default "servo direct"), VIDEOS (scenes saved as video, default 3; needs imageio),
# BOTH=1 also runs each question over both option orders, BASE=0 skips the base model.
# Results: <output_dir>/pick_place/{lora,base}_{servo,direct}/ (episodes.jsonl, summary.json, videos/).
#SBATCH --job-name=edan70-pickplace
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm-pickplace-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_pick_place.sh <train config.yaml>}
PY=".venv-train/bin/python"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" scripts/pick_place_loop.py "$CONFIG" --oracle --protocol servo --out "$OUT/pick_place"  # harness check
for P in ${PROTOCOLS:-servo direct}; do
    ARGS=(--protocol "$P" --out "$OUT/pick_place" --video-episodes "${VIDEOS:-3}")
    echo "== LoRA $P ($(date))"
    "$PY" scripts/pick_place_loop.py "$CONFIG" --adapter "$OUT/best" "${ARGS[@]}"
    [ "${BOTH:-0}" = 1 ] && "$PY" scripts/pick_place_loop.py "$CONFIG" --adapter "$OUT/best" --both-orders "${ARGS[@]}"
    if [ "${BASE:-1}" != 0 ]; then
        echo "== base $P ($(date))"
        "$PY" scripts/pick_place_loop.py "$CONFIG" "${ARGS[@]}"
    fi
done
echo "done ($(date))"
