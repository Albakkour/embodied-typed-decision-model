#!/usr/bin/env bash
# LUNARC COSMOS (one GPU): a DAgger round for LIBERO. The trained model drives the episodes
# (scripts/generate_libero_dagger.py --driver model) and the scripted oracle labels every state it reaches.
# SHARDS processes share the GPU (one model copy each, ~10 GB), written to node-local disk, then concatenated
# and packed as $TAR with paths relative to the data root (out/v2/s1/<NAME>/...), ready for EXTRA_TAR in
# jobs/cosmos_train.sh. Needs jobs/setup_libero.sh once. Submit from the repository root:
#   ADAPTER=runs/qwen3.5-4b-lora_v2_oracle/best sbatch -p gpua40i jobs/cosmos_libero_dagger_data.sh \
#       configs/train_qwen3.5-4b_v2_oracle.yaml
# Environment: ADAPTER (required: the driving model), NAME (data folder and image key, default libero_dagger2),
# SHARDS (default 3), BETA (probability of executing the oracle's action instead, default 0 = pure DAgger),
# REPEATS (episodes per initial state, default 1), MAX_DECISIONS (default 45), TAR (default
# $HOME/edan70_<NAME>.tar), GEN_ARGS (extra generator arguments, e.g. "--tasks 0 --train-inits 10 11").
#SBATCH --job-name=edan70-dagger
#SBATCH --account=lu2026-7-162
#SBATCH --partition=gpua40i
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm-dagger-data-%j.out
set -euo pipefail
CONFIG=${1:?usage: cosmos_libero_dagger_data.sh <train config.yaml>}
: "${ADAPTER:?set ADAPTER to the adapter that drives the episodes}"
PY="$PWD/.venv-train/bin/python"
unset PYTHONPATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
NAME=${NAME:-libero_dagger2}
KEY=${NAME//_/}
SHARDS=${SHARDS:-3}
TAR=${TAR:-$HOME/edan70_$NAME.tar}
ROOT=${TMPDIR:-/tmp}/edan70_dagger_$$
OUT="$ROOT/out/v2/s1/$NAME"
mkdir -p "$OUT/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "node $(hostname), driver $ADAPTER, beta ${BETA:-0}, $SHARDS shards -> $OUT (image key $KEY) ($(date))"

pids=()
for ((i = 0; i < SHARDS; i++)); do
    "$PY" scripts/generate_libero_dagger.py --driver model --beta "${BETA:-0}" --config "$CONFIG" \
        --adapter "$ADAPTER" --repeats "${REPEATS:-1}" --max-decisions "${MAX_DECISIONS:-45}" \
        --image-key "$KEY" --shard "$i/$SHARDS" --out "$OUT" ${GEN_ARGS:-} \
        >"$OUT/logs/shard_$i.log" 2>&1 &
    pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "shard $i failed:"; tail -5 "$OUT/logs/shard_$i.log"; fail=1; }
done
[ "$fail" = 0 ] || exit 1
echo "generation done ($(date))"

for split in train test; do
    cat "$OUT"/decisions_"$split".*.jsonl >"$OUT/decisions_$split.jsonl"
done
"$PY" - "$OUT" <<'PYEOF'
import collections, json, sys
from pathlib import Path
out = Path(sys.argv[1])
shards = sorted(out.glob("stats.*.json"))
stats, labels = collections.Counter(), collections.Counter()
for p in shards:
    r = json.loads(p.read_text())
    stats.update(r["stats"]); labels.update(r["labels"])
report = {"source": "S1/libero-oracle", "shards": len(shards), "stats": dict(stats), "labels": dict(labels)}
(out / "stats.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
PYEOF
rm -f "$OUT"/decisions_*.*.jsonl "$OUT"/stats.*.json
wc -l "$OUT"/decisions_*.jsonl
echo "images: $(ls "$OUT/img" | wc -l)"
tar -cf "$TAR" -C "$ROOT" --exclude="out/v2/s1/$NAME/logs" "out/v2/s1/$NAME"
mkdir -p "runs/${NAME}_data" && cp -r "$OUT/logs" "$OUT/stats.json" "runs/${NAME}_data/"
ls -lh "$TAR"
rm -rf "$ROOT"
echo "done ($(date))"
