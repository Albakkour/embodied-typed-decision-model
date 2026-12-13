"""LIBERO next_action training data labelled by the scripted oracle in the states a driver visits (S1/libero-oracle).

A driver plays LIBERO-Spatial episodes with the shared primitives (scripts/libero_loop.py settings: 12
control steps per decision, magnitude 0.25), and at every decision the scripted oracle
(scripts/libero_oracle.py, which reads the true bowl and plate positions) labels the action that should
be taken in that state. The record is a schema v2 S1 record worded exactly like out/v2/s1/libero_demo
(same image convention, task, gripper and 8-D state), so the model learns to act in states its own
mistakes lead to, not only in the clean states of human demonstrations (DAgger).

Drivers (--driver):
  noisy   the oracle itself, but every decision is replaced by a random other primitive with probability
          epsilon (CPU only; covers recovery states: missed grasps, dropped bowls, drifting while carrying);
          one episode per initial state and --epsilon value
  model   the trained model (argmax, as in libero_loop.py); with --beta the oracle's action is executed
          instead with that probability per decision (beta = 0: pure DAgger round); with --rule the
          libero_loop.py control rules (no_undo, break_cycle) act on the model's pick, so the driver reaches
          the later phases (grasp, carry, release) as often as the evaluated policy with rules
Labels are always the oracle's clean answer, never the executed action.

Initial states: LIBERO has 50 per task; libero_loop.py evaluates on 0..9, so this script refuses them.
Default: 10..44 -> train, 45..49 -> test.

Per record: next_action (choice over every legal primitive), should_<label> = yes and one should_<other> =
no for a clearly wrong primitive (one that moves away from the oracle's current target, or the gripper
change while the oracle moves), balanced with shared_contract.NoulBalancer.

Output (<out>): decisions_train.jsonl, decisions_test.jsonl, img/*.jpg (256 px agentview, upright),
stats.json; with --shard i/n only every n-th (task, init) pair, written to decisions_<split>.<i>.jsonl
(concatenate the shards afterwards).

Usage:
    MUJOCO_GL=egl .venv-train/bin/python scripts/generate_libero_dagger.py --driver noisy --epsilon 0.15 0.35 \
        --out ../out/v2/s1/libero_oracle --shard 0/8   (... 7/8, then cat the shards)
    MUJOCO_GL=egl .venv-train/bin/python scripts/generate_libero_dagger.py --driver model --beta 0.3 \
        --config configs/train_qwen3.5-4b_v2.yaml --adapter runs/qwen3.5-4b-lora_v2/best --out ...
    A second round in its own folder: --out ../out/v2/s1/libero_dagger2 --image-key liberodagger2
    (jobs/cosmos_libero_dagger_data.sh runs the model driver on one GPU).
    Fourth round, model driver with the control rules: --rule no_undo,break_cycle --image-key liberodagger4
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from libero_loop import RULES, apply_rules, camera_image, decision_record, libero_setup, state_vector  # noqa: E402
from libero_oracle import UNSOLVED_TASKS, make_env, oracle_for  # noqa: E402
from src.conversion.action_vocab import MOVE  # noqa: E402
from src.conversion.shared_contract import (  # noqa: E402
    ID_TO_PRIMITIVE, LIBERO_MOVE_MAGNITUDE, PRIMITIVE_IDS, NoulBalancer, gold_for, legal_primitives,
    libero_action, next_action_question, robot_record, robot_state_fields, should_question,
    should_question_name)
from src.data.decision_v2 import dumps  # noqa: E402

SOURCE = "S1/libero-oracle"
EVAL_INITS = set(range(10))
CONTROL_STEPS = 12


def clearly_wrong(label, err, closed):
    """Primitives that are clearly wrong in this state (for the "no" Noul question)."""
    wrong = []
    if err is not None:
        wrong = [p for p in MOVE if p != label and float(np.dot(MOVE[p], err)) < -0.01]
    if label in MOVE:
        wrong.append("open" if closed else "close")
    return wrong


def play(env, init_state, oracle, args, rng, decider, instruction, emit, epsilon=0.0):
    """One episode; emit(obs, closed, label, phase, err, history) is called at every decision."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    gripper_cmd, history, executed_oracle = -1.0, [], 0
    executed = []  # option keys actually executed, for the control rules
    for d in range(args.max_decisions):
        closed = gripper_cmd > 0
        label, phase, err = oracle.decide(obs, closed)
        emit(obs, closed, label, phase, err, list(history), d)
        legal = legal_primitives(closed)
        if decider is not None and rng.random() >= args.beta:
            rec = decision_record(instruction, closed, obs, decider.hidden, f"d{d}")
            probs = decider.probs(rec, camera_image(obs))
            k, _ = apply_rules(rec["option_keys"], probs, executed, args.rules)
            prim = ID_TO_PRIMITIVE[rec["option_keys"][k]]
        elif decider is None and rng.random() < epsilon:
            prim = str(rng.choice([p for p in legal if p != label]))
        else:
            prim = label
            executed_oracle += 1
        action = libero_action(prim, gripper_cmd, LIBERO_MOVE_MAGNITUDE)
        if prim in ("open", "close"):
            gripper_cmd = float(action[6])
        history.append(prim)
        executed.append(PRIMITIVE_IDS[prim])
        for _ in range(CONTROL_STEPS):
            obs, _, done, _ = env.step(action)
            if done or env.check_success():
                return True, d + 1, executed_oracle
    return False, args.max_decisions, executed_oracle


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--driver", choices=["noisy", "model"], default="noisy")
    ap.add_argument("--epsilon", type=float, nargs="+", default=[0.15, 0.35],
                    help="noisy driver: random-action probabilities, one episode per value and initial state")
    ap.add_argument("--beta", type=float, default=0.0, help="model driver: probability of executing the oracle")
    ap.add_argument("--config", default="configs/train_qwen3.5-4b_v2.yaml")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--rule", default="", help=f"model driver: comma-separated control rules: {', '.join(RULES)}")
    ap.add_argument("--libero-root", default=str(ROOT.parent / "external" / "LIBERO"))
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", type=int, nargs="*", default=None)
    ap.add_argument("--train-inits", type=int, nargs=2, default=[10, 44], help="inclusive range")
    ap.add_argument("--test-inits", type=int, nargs=2, default=[45, 49], help="inclusive range")
    ap.add_argument("--repeats", type=int, default=1, help="model driver: episodes per initial state")
    ap.add_argument("--max-decisions", type=int, default=45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-key", default="liberooracle",
                    help="image prefix in the records; the training config maps it to --out (data.image_roots)")
    ap.add_argument("--shard", default="0/1", help="i/n: only every n-th (task, init) pair")
    args = ap.parse_args()
    args.rules = [r for r in args.rule.split(",") if r]
    if set(args.rules) - set(RULES):
        ap.error(f"unknown rule(s) {sorted(set(args.rules) - set(RULES))}; choose from {RULES}")

    inits = {"train": range(args.train_inits[0], args.train_inits[1] + 1),
             "test": range(args.test_inits[0], args.test_inits[1] + 1)}
    if any(EVAL_INITS & set(r) for r in inits.values()):
        sys.exit("initial states 0..9 are the libero_loop.py evaluation states; do not train on them")
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    suffix = "" if shard_n == 1 else f".{shard_i}"

    libero_setup(args.libero_root)
    decider = None
    if args.driver == "model":
        from libero_loop import Decider

        temps = str(Path(args.adapter) / "eval" / "temperatures.json") if args.adapter else None
        decider = Decider(args.config, args.adapter, temps)

    out = args.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"decisions_{s}{suffix}.jsonl", "w") for s in inits}
    stats, labels = collections.Counter(), collections.Counter()
    pick_no = NoulBalancer(np.random.default_rng([args.seed, shard_i]))
    tag = f"{args.driver}{'' if args.driver == 'noisy' else f'-b{args.beta:g}'}{'-rules' if args.rules else ''}"
    pair = 0
    for tid in args.tasks if args.tasks is not None else [t for t in range(10) if t not in UNSOLVED_TASKS]:
        env, task, all_inits = make_env(args.suite, tid, 256)
        oracle = oracle_for(env, tid)
        t0 = time.time()
        for split, ids in inits.items():
            for i in ids:
                pair += 1
                if (pair - 1) % shard_n != shard_i or i >= len(all_inits):
                    continue
                runs = args.epsilon if decider is None else [0.0] * args.repeats
                for rep, eps in enumerate(runs):
                    rng = np.random.default_rng([args.seed, tid, i, rep])
                    ep = f"{args.suite}-{tag}-t{tid}-i{i}-r{rep}"

                    def emit(obs, closed, label, phase, err, history, d, ep=ep, split=split):
                        key = PRIMITIVE_IDS[label]
                        img_name = f"{ep}_d{d:02d}.jpg"
                        camera_image(obs).save(out / "img" / img_name, quality=90)
                        fields = robot_state_fields(task.language, 1.0 if closed else 0.0, history)
                        questions = {"next_action": next_action_question(legal_primitives(closed)),
                                     should_question_name(label): should_question(label)}
                        golds = {"next_action": gold_for(key), should_question_name(label): gold_for("yes")}
                        wrong = clearly_wrong(label, err, closed)
                        if wrong:
                            other = pick_no(label, wrong)
                            questions[should_question_name(other)] = should_question(other)
                            golds[should_question_name(other)] = gold_for("no")
                        rec = robot_record(source=SOURCE, split=split, rec_id=f"{ep}-d{d}",
                                           image=f"{args.image_key}:img/{img_name}", state_vector=state_vector(obs),
                                           fields=fields, questions=questions, golds=golds,
                                           meta={"episode": ep, "step": d, "task_id": tid, "init_id": i,
                                                 "phase": phase, "driver": tag, "epsilon": eps})
                        files[split].write(dumps(rec) + "\n")
                        stats[f"records_{split}"] += 1
                        stats[f"phase_{phase}"] += 1
                        labels[label] += 1

                    ok, n, n_oracle = play(env, all_inits[i], oracle, args, rng, decider, task.language, emit, eps)
                    stats["episodes"] += 1
                    stats["episodes_success"] += int(ok)
                    stats["decisions_oracle_executed"] += n_oracle
        env.close()
        print(f"task {tid} done ({time.time() - t0:.0f} s): {dict(stats)}", flush=True)
    for f in files.values():
        f.close()
    report = {"source": SOURCE, "config": {k: str(v) for k, v in vars(args).items()}, "stats": dict(stats),
              "labels": dict(labels)}
    (out / f"stats{suffix}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
