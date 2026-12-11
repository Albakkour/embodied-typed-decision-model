#!/usr/bin/env bash
# Full pipeline on one GPU: preflight -> train (resumes automatically) -> evaluate best/ and final/.
# Run from the repository root, with plain bash or as a SLURM job (the #SBATCH lines are
# comments for bash; adapt partition/account/time to the cluster):
#   DATA_ROOT=/path/to/unpacked/tar bash jobs/train_full.sh configs/train_qwen3.5-4b_v2.yaml
#   DATA_ROOT=... sbatch jobs/train_full.sh configs/train_qwen3.5-4b_v2.yaml
# Extra arguments are passed to train.py and evaluate.py as overrides, e.g. --set train.max_steps=2000.
# Environment: DATA_ROOT (default: data.root of the config), BASELINE=1 also evaluates the base
# model without LoRA, SKIP_PREFLIGHT=1, EVAL_MAX=<n> evaluates only n questions per split (quick check),
# EVAL_ADAPTERS (default "best final") picks the adapters evaluated after training.
#SBATCH --job-name=edan70-train
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm-%j.out
#SBATCH --signal=B:USR1@600
set -uo pipefail
CONFIG=${1:?usage: train_full.sh <config.yaml> [--set key=value ...]}
shift
PY=".venv-train/bin/python"
OVR=("$@")
[ -n "${DATA_ROOT:-}" ] && OVR+=(--set "data.root=${DATA_ROOT}")
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONPATH   # a sourced ROS setup breaks the imports
OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
for o in "$@"; do case "$o" in output_dir=*) OUT=${o#output_dir=};; esac; done
mkdir -p "$OUT"
echo "config $CONFIG -> $OUT  (host $(hostname), $(date))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ -z "${SKIP_PREFLIGHT:-}" ] && [ ! -e "$OUT/preflight.log" ]; then
    "$PY" scripts/preflight.py "$CONFIG" "${OVR[@]}" --bench 2>&1 | tee "$OUT/preflight.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "preflight failed; see $OUT/preflight.log"; exit 1; }
fi

# train.py traps USR1/TERM, saves a checkpoint and exits with 3; run it in the background so
# the shell can forward the signal SLURM sends before the time limit (--signal=B:USR1@600).
"$PY" scripts/train.py "$CONFIG" "${OVR[@]}" &
TRAIN_PID=$!
trap 'kill -USR1 $TRAIN_PID 2>/dev/null' USR1 TERM
wait $TRAIN_PID; STATUS=$?
while kill -0 $TRAIN_PID 2>/dev/null; do wait $TRAIN_PID; STATUS=$?; done   # wait returns early on a trapped signal
if [ $STATUS -eq 3 ]; then
    echo "training interrupted, checkpoint saved: submit the same command again to resume"
    [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID" 2>/dev/null
    exit 3
fi
[ $STATUS -eq 0 ] || { echo "training failed with status $STATUS"; exit $STATUS; }

for adapter in ${EVAL_ADAPTERS:-best final}; do
    [ -e "$OUT/$adapter/eval/metrics.json" ] && continue
    "$PY" scripts/evaluate.py "$CONFIG" "${OVR[@]}" ${EVAL_MAX:+--max-records $EVAL_MAX} --adapter "$OUT/$adapter" 2>&1 | tee "$OUT/eval_$adapter.log"
done
if [ -n "${BASELINE:-}" ] && [ ! -e "$OUT/eval/metrics.json" ]; then
    "$PY" scripts/evaluate.py "$CONFIG" "${OVR[@]}" ${EVAL_MAX:+--max-records $EVAL_MAX} 2>&1 | tee "$OUT/eval_base.log"   # writes $OUT/eval/
fi
echo "done: $OUT"
