#!/usr/bin/env bash
# LUNARC COSMOS: System1-Arena static tasks (default leaf: embodied) for a finished training run, base model
# and best/, each with its own temperatures. Needs S1-Arena next to the repository (../external/S1-Arena,
# with its data/ downloaded) installed into .venv-train and the adapter linked (integrations/s1arena/README.md).
# Submit from the repository root:
#   sbatch jobs/cosmos_eval_s1arena.sh configs/train_qwen3.5-4b_v2.yaml
#   LEAF=know LIMIT=50 sbatch jobs/cosmos_eval_s1arena.sh configs/train_qwen3.5-4b_v2.yaml
# Results: S1-Arena's results/ (cached per model and request) and <output_dir>/s1arena_<leaf>.txt.
#SBATCH --job-name=edan70-s1arena
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm-s1arena-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_eval_s1arena.sh <train config.yaml>}
LEAF=${LEAF:-embodied}
REPO=$(pwd)
ARENA=${ARENA:-$REPO/../external/S1-Arena}
S1="$REPO/.venv-train/bin/s1arena"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUT=$(.venv-train/bin/python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
BASE=$(.venv-train/bin/python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['model']['name'])" "$CONFIG")
[ -e "$ARENA/s1arena/models/edan70.py" ] || { echo "adapter not linked into $ARENA/s1arena/models"; exit 1; }
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")

SPECS=()
if [ -e "$REPO/$OUT/eval/temperatures.json" ]; then
    SPECS+=("edan70:$BASE@temps=$REPO/$OUT/eval/temperatures.json,tag=$(basename "$BASE")-base-T")
else
    SPECS+=("edan70:$BASE")
fi
SPECS+=("edan70:$REPO/$OUT/best")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$ARENA"
for spec in "${SPECS[@]}"; do
    echo "== $spec ($(date))"
    "$S1" run --model "$spec" --leaf "$LEAF" "${LIM[@]}"
done
"$S1" score --models "${SPECS[@]}" --leaf "$LEAF" "${LIM[@]}" | tee "$REPO/$OUT/s1arena_${LEAF//\//_}.txt"
echo "done ($(date))"
