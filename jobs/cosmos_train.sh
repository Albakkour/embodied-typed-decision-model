#!/usr/bin/env bash
# LUNARC COSMOS wrapper for jobs/train_full.sh: copies the training-data tar to the node-local
# disk, unpacks it there and runs the full pipeline (preflight -> train -> eval) on one A100.
# Submit from the repository root (runs/ must exist before sbatch opens the log file):
#   mkdir -p runs
#   DATA_TAR=$HOME/edan70_train_data.tar sbatch jobs/cosmos_train.sh configs/train_qwen3.5-4b_v2.yaml
# With extra streams packed apart (see EXTRA_TAR below; several tars separated by spaces):
#   DATA_TAR=$HOME/edan70_train_data.tar EXTRA_TAR=$HOME/edan70_pickplace.tar sbatch jobs/cosmos_train.sh configs/train_qwen3.5-4b_v2_pp.yaml
# Quick check of the whole chain:
#   DATA_TAR=... sbatch --time=00:30:00 jobs/cosmos_train.sh configs/train_qwen3.5-0.8b_v2.yaml \
#       --set train.max_steps=50 --set train.eval_every=25  (EVAL_MAX=200 also shortens eval)
# Extra arguments and BASELINE / SKIP_PREFLIGHT / EVAL_MAX are passed on to train_full.sh.
# If the time limit is reached, train.py saves a checkpoint and the job requeues itself;
# the next run resumes from runs/<output_dir>/checkpoint-<step>/.
#SBATCH --job-name=edan70-train
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm-%j.out
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
set -euo pipefail
: "${DATA_TAR:?set DATA_TAR to the path of edan70_train_data.tar}"

# Node-local scratch: NAISS_TMP / SNIC_TMP on NAISS centres, TMPDIR elsewhere.
LOCAL=${NAISS_TMP:-${SNIC_TMP:-${TMPDIR:-/tmp}}}/edan70_data
if [ ! -e "$LOCAL/MANIFEST.json" ]; then
    echo "unpacking $DATA_TAR -> $LOCAL ($(date))"
    mkdir -p "$LOCAL"
    tar -xf "$DATA_TAR" -C "$LOCAL"
    echo "unpacked ($(date)): $(du -sh "$LOCAL" | cut -f1)"
fi
# EXTRA_TAR: more tars (space-separated) with paths relative to the same data root (e.g. only
# out/v2/s1/pickplace), unpacked on top, so a new stream does not need the whole data tar again.
for extra in ${EXTRA_TAR:-}; do
    if [ ! -e "$LOCAL/.extra_$(basename "$extra")" ]; then
        echo "unpacking $extra -> $LOCAL ($(date))"
        tar -xf "$extra" -C "$LOCAL" && touch "$LOCAL/.extra_$(basename "$extra")"
    fi
done

# Compute nodes may have no internet access: the model must already be in the HF cache
# (download it on the login node first: .venv-train/bin/hf download <model.name>).
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

# exec keeps the PID, so the USR1 that SLURM sends to the batch shell reaches train_full.sh.
DATA_ROOT="$LOCAL" exec bash jobs/train_full.sh "$@"
