#!/usr/bin/env bash
# LUNARC COSMOS: ERQA (400 questions) for a finished training run: the base model and best/, each with the
# temperatures fitted on the training val split by train_full.sh. Submit from the repository root:
#   ERQA_ROOT=$HOME/edan70_eval sbatch jobs/cosmos_eval_erqa.sh configs/train_qwen3.5-4b_v2.yaml
# ERQA_ROOT holds out/v2/eval/erqa/ (scripts/convert_erqa.py output, copied from the data workspace).
# Results: <output_dir>/eval_erqa/ (base) and <output_dir>/best/eval_erqa/.
#SBATCH --job-name=edan70-erqa
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm-erqa-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_eval_erqa.sh <train config.yaml> [--set key=value ...]}
shift
: "${ERQA_ROOT:?set ERQA_ROOT to the folder that holds out/v2/eval/erqa}"
PY=".venv-train/bin/python"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
COMMON=(--data-config configs/eval_erqa.yaml --set "data.root=$ERQA_ROOT" --name eval_erqa "$@")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ -e "$OUT/eval/temperatures.json" ]; then
    "$PY" scripts/evaluate.py "$CONFIG" "${COMMON[@]}" --temperatures "$OUT/eval/temperatures.json" \
        2>&1 | tee "$OUT/eval_erqa_base.log"
else
    echo "no $OUT/eval/temperatures.json (run train_full.sh with BASELINE=1): base model evaluated uncalibrated"
    "$PY" scripts/evaluate.py "$CONFIG" "${COMMON[@]}" 2>&1 | tee "$OUT/eval_erqa_base.log"
fi
"$PY" scripts/evaluate.py "$CONFIG" "${COMMON[@]}" --adapter "$OUT/best" \
    --temperatures "$OUT/best/eval/temperatures.json" 2>&1 | tee "$OUT/eval_erqa_best.log"
echo "done: $OUT/eval_erqa, $OUT/best/eval_erqa"
