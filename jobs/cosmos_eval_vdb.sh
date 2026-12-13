#!/usr/bin/env bash
# LUNARC COSMOS: VisualDecisionBench-Image (2,000 questions) for a finished training run: the base model and
# best/, each with the temperatures fitted on the training val split by train_full.sh, then the hard-label
# score of both with a paired comparison. Submit from the repository root:
#   VDB_ROOT=$HOME/edan70_eval sbatch jobs/cosmos_eval_vdb.sh configs/train_qwen3.5-4b_v2_pp.yaml
# VDB_ROOT holds data/VisualDecisionBench/ (downloaded and unpacked) and out/v2/eval/vdb_image/
# (scripts/convert_vdb.py output). Results: <output_dir>/eval_vdb/ (base), <output_dir>/best/eval_vdb/ and
# <output_dir>/best/eval_vdb/score.json.
#SBATCH --job-name=edan70-vdb
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm-vdb-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_eval_vdb.sh <train config.yaml> [--set key=value ...]}
shift
: "${VDB_ROOT:?set VDB_ROOT to the folder that holds data/VisualDecisionBench and out/v2/eval/vdb_image}"
PY=".venv-train/bin/python"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
COMMON=(--data-config configs/eval_vdb_image.yaml --set "data.root=$VDB_ROOT" --name eval_vdb "$@")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ -e "$OUT/eval/temperatures.json" ]; then
    "$PY" scripts/evaluate.py "$CONFIG" "${COMMON[@]}" --temperatures "$OUT/eval/temperatures.json" \
        2>&1 | tee "$OUT/eval_vdb_base.log"
else
    echo "no $OUT/eval/temperatures.json (run train_full.sh with BASELINE=1): base model evaluated uncalibrated"
    "$PY" scripts/evaluate.py "$CONFIG" "${COMMON[@]}" 2>&1 | tee "$OUT/eval_vdb_base.log"
fi
"$PY" scripts/evaluate.py "$CONFIG" "${COMMON[@]}" --adapter "$OUT/best" \
    --temperatures "$OUT/best/eval/temperatures.json" 2>&1 | tee "$OUT/eval_vdb_best.log"
"$PY" scripts/score_vdb.py "$OUT/eval_vdb" "$OUT/best/eval_vdb" \
    --excluded "$VDB_ROOT/out/v2/eval/vdb_image/excluded.jsonl" --output "$OUT/best/eval_vdb/score.json"
echo "done: $OUT/eval_vdb, $OUT/best/eval_vdb"
