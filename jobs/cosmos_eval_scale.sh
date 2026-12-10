#!/usr/bin/env bash
# LUNARC COSMOS: evaluate best/ with the LoRA update scaled down (evaluate.py --adapter-scale), to trade
# in-domain accuracy for the base model's out-of-domain behaviour. Submit from the repository root:
#   ERQA_ROOT=$HOME/edan70_eval SCALES="0.5 0.75" sbatch jobs/cosmos_eval_scale.sh configs/train_qwen3.5-4b_v2.yaml
# Per scale: ERQA (400 questions, a few minutes) -> best/eval_erqa_s<scale>/. ERQA accuracy does not
# depend on the temperatures; its ECE uses best/eval/temperatures.json (fitted at scale 1), an approximation.
# IN_DOMAIN=1 first runs the own val/test evaluation at that scale -> best/eval_s<scale>/ (fits its own
# temperatures, which ERQA then uses; about as long as the evaluation of best/ in train_full.sh).
# EVAL_MAX=<n> limits that in-domain run to n questions per split (quick, but not comparable to the full test).
# ERQA_NAME=<folder> names the ERQA output (default eval_erqa), e.g. eval_erqa_px640 with --set model.max_image_pixels=409600.
# Then: scripts/collect_results.py <output_dir> shows the rows "LoRA best x<scale>".
#SBATCH --job-name=edan70-scale
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm-scale-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_eval_scale.sh <train config.yaml> [--set key=value ...]}
shift
: "${ERQA_ROOT:?set ERQA_ROOT to the folder that holds out/v2/eval/erqa}"
SCALES=${SCALES:-"0.5 0.75"}
ERQA_NAME=${ERQA_NAME:-eval_erqa}
PY=".venv-train/bin/python"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for s in $SCALES; do
    temps="$OUT/best/eval/temperatures.json"
    if [ "${IN_DOMAIN:-0}" = 1 ]; then
        "$PY" scripts/evaluate.py "$CONFIG" "$@" --adapter "$OUT/best" --adapter-scale "$s" \
            ${EVAL_MAX:+--max-records $EVAL_MAX} 2>&1 | tee "$OUT/eval_best_s$s.log"
        temps="$OUT/best/eval_s$s/temperatures.json"
    fi
    "$PY" scripts/evaluate.py "$CONFIG" "$@" --adapter "$OUT/best" --adapter-scale "$s" \
        --data-config configs/eval_erqa.yaml --set "data.root=$ERQA_ROOT" --name "$ERQA_NAME" \
        --temperatures "$temps" 2>&1 | tee "$OUT/${ERQA_NAME}_best_s$s.log"
done
echo "done: $OUT/best/eval*_s*"
