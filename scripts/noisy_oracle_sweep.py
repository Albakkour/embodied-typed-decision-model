"""How accurate must each answer be? Noisy-oracle sweep on the pick-and-place servo protocol.

The simulator oracle of scripts/pick_place_loop.py answers every binary servo question (left/right, above/below)
from the true positions; here each answer is flipped with probability --flip. Every level plays the evaluation
scenes (seeds 1..20) --repeats times with different random draws, so the success rate per level is over
20 x repeats episodes. The curve tells which per-question error a model needs for a target success (the spec asks
for >= 60 %): with the defaults, 5 % error gives 93 %, 10 % gives 68 % and 20 % gives 26 %.

Writes <out>/summary.json (one row per flip level).
Usage (repository root):
    MUJOCO_GL=egl .venv-train/bin/python -I scripts/noisy_oracle_sweep.py
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integrations" / "pickplace"))
sys.path.insert(0, str(ROOT / "scripts"))
import arm_env  # noqa: E402
from pick_place_loop import oracle  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/qwen3.5-4b-lora_v2/pick_place/noisy_oracle_servo")
    ap.add_argument("--flip", type=float, nargs="+", default=[0.0, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30],
                    help="probabilities that one answer is flipped")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    ap.add_argument("--repeats", type=int, default=5, help="random draws per scene and level")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in args.flip:
        succ = []
        for rep in range(args.repeats):
            for seed in args.seeds:
                rng = random.Random(1_000_000 * rep + 10_000 * seed + int(round(p * 1000)))

                def ask(images, question, options, env=None):
                    probs, t = oracle(images, question, options, env)
                    if rng.random() < p:
                        probs = probs[::-1]
                    return probs, t

                succ.append(bool(arm_env.episode_servo(seed, ask)["success"]))
        rows.append({"flip": p, "successes": sum(succ), "episodes": len(succ), "rate": sum(succ) / len(succ)})
        print(f"flip {p:.3f}: {sum(succ)}/{len(succ)}", flush=True)
    summary = {"protocol": "servo", "seeds": args.seeds, "repeats": args.repeats,
               "note": "each binary answer of the simulator oracle flipped with probability flip", "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
