#!/usr/bin/env bash
# LUNARC COSMOS (CPU node): S1/libero-oracle training data (scripts/generate_libero_dagger.py, noisy driver),
# SHARDS processes in parallel on node-local disk, then the shards are concatenated and packed as
# $HOME/edan70_libero_oracle.tar with paths relative to the data root (out/v2/s1/libero_oracle/...), ready
# for EXTRA_TAR in jobs/cosmos_train.sh. Needs jobs/setup_libero.sh once. Submit from the repository root:
#   sbatch -p lu48 jobs/cosmos_libero_oracle_data.sh
# Environment: SHARDS (parallel processes, default $SLURM_CPUS_PER_TASK), EPSILON (default "0.15 0.35"),
# MAX_DECISIONS (default 60), TAR (default $HOME/edan70_libero_oracle.tar), GEN_ARGS (extra arguments for the
# generator, e.g. "--tasks 0 --train-inits 10 11" for a smoke test).
# Rendering: MuJoCo's EGL backend if it works on the node (Mesa software EGL), otherwise OSMesa.
#SBATCH --job-name=edan70-oracle-data
#SBATCH --account=lu2026-7-162
#SBATCH --partition=lu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm-oracle-data-%j.out
set -euo pipefail
PY="$PWD/.venv-train/bin/python"
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SHARDS=${SHARDS:-${SLURM_CPUS_PER_TASK:-8}}
TAR=${TAR:-$HOME/edan70_libero_oracle.tar}
ROOT=${TMPDIR:-/tmp}/edan70_oracle_$$
OUT="$ROOT/out/v2/s1/libero_oracle"
mkdir -p "$OUT/logs"
echo "node $(hostname), $SHARDS shards -> $OUT ($(date))"

# Pick an offscreen GL backend that can render a frame on this (GPU-less) node.
for gl in egl osmesa; do
    if MUJOCO_GL=$gl PYOPENGL_PLATFORM=$gl "$PY" -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\".1\"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); assert r.render().std() >= 0
" 2>"$OUT/logs/gl_$gl.txt"; then
        export MUJOCO_GL=$gl PYOPENGL_PLATFORM=$gl
        break
    fi
done
: "${MUJOCO_GL:?no offscreen GL backend works here (see $OUT/logs/gl_*.txt); try a GPU partition}"
echo "rendering with MUJOCO_GL=$MUJOCO_GL"

pids=()
for ((i = 0; i < SHARDS; i++)); do
    "$PY" scripts/generate_libero_dagger.py --driver noisy --epsilon ${EPSILON:-0.15 0.35} \
        --max-decisions "${MAX_DECISIONS:-60}" --shard "$i/$SHARDS" --out "$OUT" ${GEN_ARGS:-} \
        >"$OUT/logs/shard_$i.log" 2>&1 &
    pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "shard $i failed:"; tail -5 "$OUT/logs/shard_$i.log"; fail=1; }
done
[ "$fail" = 0 ] || exit 1
echo "generation done ($(date))"

# Concatenate the shards and merge their stats.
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
tar -cf "$TAR" -C "$ROOT" --exclude=out/v2/s1/libero_oracle/logs out/v2/s1/libero_oracle
mkdir -p runs/libero_oracle_data && cp -r "$OUT/logs" "$OUT/stats.json" runs/libero_oracle_data/
ls -lh "$TAR"
rm -rf "$ROOT"
echo "done ($(date))"
