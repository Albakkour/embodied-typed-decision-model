#!/usr/bin/env bash
# LUNARC COSMOS: System1-Arena closed-loop episodes for a finished training run. ENV is an environment id or a
# prefix: the default embodied/tabletop_loop runs all ten Meta-World tasks (MT10, MuJoCo) one after the other,
# each with the base model (with its temperatures) and then best/. Needs S1-Arena next to the repository
# (../external/S1-Arena) installed into .venv-train without [envs] extras that downgrade numpy, and the adapter
# linked (integrations/s1arena/README.md). Submit from the repository root:
#   ENV=embodied/tabletop_loop/reach EPISODES=2 sbatch -p gpua40i -t 00:30:00 jobs/cosmos_s1arena_loop.sh \
#       configs/train_qwen3.5-4b_v2.yaml                                                   # smoke test
#   sbatch -p gpua40i jobs/cosmos_s1arena_loop.sh configs/train_qwen3.5-4b_v2.yaml         # MT10, default episodes
# EPISODES unset keeps each environment's default count (10 for the Meta-World tasks); s1arena envs lists ids.
# Results: S1-Arena's results/ (cached episodes) and <output_dir>/s1arena_loop_<ENV with / as _>.txt.
#SBATCH --job-name=edan70-s1loop
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm-s1loop-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_s1arena_loop.sh <train config.yaml>}
ENV_ID=${ENV:-embodied/tabletop_loop}
EPISODES=${EPISODES:-}
REPO=$(pwd)
ARENA=${ARENA:-$REPO/../external/S1-Arena}
S1="$REPO/.venv-train/bin/s1arena"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
OUT=$(.venv-train/bin/python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
BASE=$(.venv-train/bin/python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['model']['name'])" "$CONFIG")
[ -e "$ARENA/s1arena/models/edan70.py" ] || { echo "adapter not linked into $ARENA/s1arena/models"; exit 1; }

SPECS=()
if [ -e "$REPO/$OUT/eval/temperatures.json" ]; then
    SPECS+=("edan70:$BASE@temps=$REPO/$OUT/eval/temperatures.json,tag=$(basename "$BASE")-base-T")
else
    SPECS+=("edan70:$BASE")
fi
SPECS+=("edan70:$REPO/$OUT/best")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$ARENA"
mapfile -t ENVS < <("$S1" envs | awk -v p="$ENV_ID" 'index($1, p) == 1 {print $1}')
[ "${#ENVS[@]}" -gt 0 ] || { echo "no environment matches $ENV_ID (see s1arena envs)"; exit 1; }
EP=(); [ -n "$EPISODES" ] && EP=(--episodes "$EPISODES")
echo "environments: ${ENVS[*]}"
REPORT="$REPO/$OUT/s1arena_loop_${ENV_ID//\//_}.txt"
: > "$REPORT"
for env in "${ENVS[@]}"; do
    for spec in "${SPECS[@]}"; do
        echo "== $spec on $env ($(date))"
        "$S1" play --model "$spec" --env "$env" "${EP[@]}"
    done
    "$S1" env-score --models "${SPECS[@]}" --env "$env" "${EP[@]}" | tee -a "$REPORT"
done
echo "done ($(date))"
