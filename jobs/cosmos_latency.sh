#!/usr/bin/env bash
# LUNARC COSMOS: single-request decision latency (scripts/latency_bench.py) of a finished run on one GPU:
# base model, best/ with the LoRA kept separate, and best/ merged into the weights (deployment form).
# Submit from the repository root:
#   DATA_TAR=$HOME/edan70_train_data.tar sbatch -p gpua40i jobs/cosmos_latency.sh configs/train_qwen3.5-4b_v2.yaml
# Results: <output_dir>/latency.json (base) and <output_dir>/best/latency.json, plus runs/slurm-latency-<id>.out.
#SBATCH --job-name=edan70-latency
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm-latency-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_latency.sh <train config.yaml> [--set key=value ...]}
shift
: "${DATA_TAR:?set DATA_TAR to the path of edan70_train_data.tar}"
N=${N:-200}
PY=".venv-train/bin/python"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false

LOCAL=${NAISS_TMP:-${SNIC_TMP:-${TMPDIR:-/tmp}}}/edan70_data
if [ ! -e "$LOCAL/MANIFEST.json" ]; then
    mkdir -p "$LOCAL"
    tar -xf "$DATA_TAR" -C "$LOCAL"
fi
OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
COMMON=(--set "data.root=$LOCAL" --n "$N" "$@")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== base model"
"$PY" scripts/latency_bench.py "$CONFIG" "${COMMON[@]}"
echo "== best/, LoRA separate"
"$PY" scripts/latency_bench.py "$CONFIG" "${COMMON[@]}" --adapter "$OUT/best"
cp "$OUT/best/latency.json" "$OUT/best/latency_unmerged.json"
echo "== best/, LoRA merged"
"$PY" scripts/latency_bench.py "$CONFIG" "${COMMON[@]}" --adapter "$OUT/best" --merge
echo "done: $OUT/latency.json, $OUT/best/latency_unmerged.json, $OUT/best/latency.json (merged)"
