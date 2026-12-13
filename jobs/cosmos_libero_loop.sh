#!/usr/bin/env bash
# LUNARC COSMOS: closed-loop LIBERO episodes (scripts/libero_loop.py): the model picks a primitive from the
# camera image every 0.6 s and the simulator executes it. Runs the base model and best/ of a finished run.
# Needs jobs/setup_libero.sh once. Submit from the repository root:
#   sbatch -p gpua40i jobs/cosmos_libero_loop.sh configs/train_qwen3.5-4b_v2.yaml
# Environment: EPISODES (initial states per task, default 10), TASKS ("0 1 2", default all 10),
# MAX_DECISIONS (default 40; other values add _d<N> to the default tag), VIDEOS (episodes per task saved as video, default 2), BASE=0 skips the base model,
# RULE ("no_undo", "no_undo,break_cycle"), SAMPLE=1 (sample instead of argmax), TAG (output subfolder of the
# LoRA run; default lora[_rules][_sample]), ADAPTER (default <output_dir>/best),
# VARIANTS (space-separated, runs each in turn: none, sample, no_undo, no_undo,break_cycle).
# Results: <output_dir>/libero_loop/{base,lora}/ (episodes.jsonl, summary.json, videos/, demo/).
#SBATCH --job-name=edan70-libero
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm-libero-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_libero_loop.sh <train config.yaml>}
PY=".venv-train/bin/python"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
OUT=$("$PY" -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
ARGS=(--out "$OUT/libero_loop" --episodes "${EPISODES:-10}" --max-decisions "${MAX_DECISIONS:-40}"
      --video-episodes "${VIDEOS:-2}")
[ -n "${TASKS:-}" ] && ARGS+=(--tasks $TASKS)
[ -n "${RULE:-}" ] && ARGS+=(--rule "$RULE")
[ "${SAMPLE:-0}" != 0 ] && ARGS+=(--sample)
[ -n "${TAG:-}" ] && ARGS+=(--tag "$TAG")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -n "${VARIANTS:-}" ]; then
    # Several LoRA variants in one job, one after the other: "none" (the model alone), "sample", or a RULE value.
    for v in $VARIANTS; do
        echo "== LoRA variant $v ($(date))"
        case "$v" in
            none)   V=() ;;
            sample) V=(--sample) ;;
            *)      V=(--rule "$v") ;;
        esac
        "$PY" scripts/libero_loop.py "$CONFIG" --adapter "${ADAPTER:-$OUT/best}" "${ARGS[@]}" "${V[@]}"
    done
else
    echo "== LoRA ($(date))"
    "$PY" scripts/libero_loop.py "$CONFIG" --adapter "${ADAPTER:-$OUT/best}" "${ARGS[@]}"
fi
if [ "${BASE:-1}" != 0 ]; then
    echo "== base ($(date))"
    "$PY" scripts/libero_loop.py "$CONFIG" "${ARGS[@]}"
fi
echo "done ($(date))"
