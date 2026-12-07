"""Convert EB-ALFRED trajectories (EmbodiedBench) into schema v2 decisions (S3).

State (as System1-Arena does for this source): the instruction, the skill
rules from the episode prompt, and the skills executed so far WITH the
simulator feedback ("... -> Last action is invalid. Soapbottle is not visible
because it is in GarbageCan ..."). The image is the scene BEFORE the action.

Questions per executed action:
  next_skill      choice, 10 options: the executed skill + 3 with the same object
                  + 3 with the same verb + 3 random. Only valid actions of
                  successful episodes. "find" answers are kept with probability
                  --find-keep (they were 47 % of the answers).
  skill_possible  noul: can the skill be executed right now? (`action_success`),
                  all episodes; "yes" is subsampled to balance yes/no per split.
Per episode, one extra record at its end:
  task_completed  noul: has the instruction been completed? (`success`), with the
                  image after the last action. Uses failed episodes as well.

The same task is solved by 11 models, so identical (task, history, skill)
questions are kept once. Never used: the model-written `visual_description`,
`reasoning_and_reflection` and `language_plan`.

Splits: by task (eval_set + episode), ~10 % test.

Usage:
    .venv/bin/python -I <repo>/scripts/convert_eb_alfred.py \
        data/eb_alfred_traj/eb-alfred_dataset_multi_step.json out/v2/s3/eb_alfred
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.decision_v2 import dumps, gold, make_record, question  # noqa: E402

K = 10
HISTORY = 15
ACTION_RE = re.compile(r"action id (\d+): (.+?),?\s*\n")
SKILLS_RE = re.compile(r"## Action Descriptions and Validity Rules\s*(.*?)\s*## ", re.S)
VERBS = ["find a", "pick up the", "put down the", "drop the", "open the", "close the",
         "turn on the", "turn off the", "slice the"]
ROBOT = "A household robot in a simulated home is carrying out the instruction; the image is its current view."
NEXT_SKILL = f"{ROBOT} Which skill should it execute next to complete the instruction?"
TASK_COMPLETED = (f"{ROBOT} It executed the skills listed, in order, and the simulator reported after each "
                  "one whether it could be executed. Has the robot completed the instruction?")


def split_action(name):
    """'pick up the Ladle' -> ('pick up the', 'Ladle')."""
    for v in VERBS:
        if name.lower().startswith(v):
            return v, name[len(v):].strip()
    return name, ""


def distractors(answer, actions, rng, k):
    """k distractors: 3 with the same object, 3 with the same verb, the rest random."""
    verb, obj = split_action(answer)
    same_obj = [a for a in actions if a != answer and obj and split_action(a)[1] == obj]
    same_verb = [a for a in actions if a != answer and split_action(a)[0] == verb]
    rest = [a for a in actions if a != answer]
    out = []
    for pool, quota in ((same_obj, 3), (same_verb, 3), (rest, k)):
        cands = [a for a in pool if a not in out]
        rng.shuffle(cands)
        out += cands[:min(quota, k - len(out))]
    return out[:k]


def task_split(eval_set, episode_id):
    h = int(hashlib.md5(f"{eval_set}/{episode_id}".encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "train"


def history_text(done):
    if not done:
        return "none"
    lines = [f"{i}. {a} -> {fb}" for i, (a, fb) in enumerate(done, 1)]
    if len(lines) > HISTORY:
        lines = [f"({len(lines) - HISTORY} earlier skills not shown)"] + lines[-HISTORY:]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out_dir")
    ap.add_argument("--find-keep", type=float, default=0.5)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(0)
    stats = collections.Counter()
    records = []  # (split, record)
    seen_content, seen_q = set(), set()
    runs = collections.Counter()

    for ep in json.load(open(args.src)):
        content = json.dumps(ep, sort_keys=True)
        if content in seen_content:
            stats["duplicate_episodes_dropped"] += 1
            continue
        seen_content.add(content)
        run_key = (ep["model_name"], ep["eval_set"], ep["episode_id"])
        run = runs[run_key]
        runs[run_key] += 1
        actions = [n.strip() for _, n in ACTION_RE.findall(ep["input"])]
        m = SKILLS_RE.search(ep["input"])
        if not actions or not m:
            stats["episodes_without_action_list"] += 1
            continue
        skills = m.group(1).strip()
        ok_episode = float(ep["success"]) == 1.0
        model = ep["model_name"].split("_")[0]
        split = task_split(ep["eval_set"], ep["episode_id"])
        ep_key = f"{model}-{ep['eval_set']}-{ep['episode_id']}" + (f"-r{run}" if run else "")
        meta_ep = {"eval_set": ep["eval_set"], "model": model, "episode": ep["episode_id"]}
        instruction = ep["instruction"].strip()
        done, n, last_img = [], 0, None
        for t in ep["trajectory"]:
            if "executable_plan" not in t:  # invalid JSON output of the model
                stats["empty_steps"] += 1
                continue
            plan = t["executable_plan"]
            plan = [plan] if isinstance(plan, dict) else plan
            img = t.get("input_image_path")
            for a in plan:
                act = a["action"][1].strip()
                valid = float(a["action_success"]) == 1.0
                hist = history_text(done)
                state = {"instruction": instruction, "skills": skills, "executed_skills_with_feedback": hist}
                questions, golds = {}, {}
                qkey = (ep["eval_set"], ep["episode_id"], hist, act)
                if qkey in seen_q:
                    stats["duplicate_questions_dropped"] += 1
                else:
                    seen_q.add(qkey)
                    questions["skill_possible"] = question(
                        "noul", f"{ROBOT} Can it execute the skill '{act}' right now?")
                    golds["skill_possible"] = gold("yes" if valid else "no")
                    keep_find = split_action(act)[0] != "find a" or rng.random() < args.find_keep
                    if ok_episode and valid and act in actions and keep_find:
                        opts = distractors(act, actions, rng, K - 1) + [act]
                        rng.shuffle(opts)
                        keys = [f"skill_{i + 1}" for i in range(len(opts))]
                        questions["next_skill"] = question("choice", NEXT_SKILL, dict(zip(keys, opts)))
                        golds["next_skill"] = gold(keys[opts.index(act)])
                    elif ok_episode and valid and not keep_find:
                        stats["find_answers_dropped"] += 1
                if questions and img:
                    records.append((split, make_record(
                        "S3/eb-alfred", split, f"ebalfred-{ep_key}-a{n}", f"ebalfred:{img}", state,
                        questions, golds, meta=dict(meta_ep, step=a["step_id"]))))
                n += 1
                done.append((act, (a.get("env_feedback") or "").strip() or "no feedback"))
                img = a.get("img_path", img)
                last_img = img
        if done and last_img:
            state = {"instruction": instruction, "skills": skills,
                     "executed_skills_with_feedback": history_text(done)}
            records.append((split, make_record(
                "S3/eb-alfred", split, f"ebalfred-{ep_key}-end", f"ebalfred:{last_img}", state,
                {"task_completed": question("noul", TASK_COMPLETED)},
                {"task_completed": gold("yes" if ok_episode else "no")},
                meta=dict(meta_ep, step=len(done)))))

    # Balance skill_possible per split by dropping "yes" questions at random.
    for split in ("train", "test"):
        yes = [r for s, r in records if s == split and r["gold"].get("skill_possible", {}).get("label") == "yes"]
        n_no = sum(1 for s, r in records if s == split and r["gold"].get("skill_possible", {}).get("label") == "no")
        rng.shuffle(yes)
        for r in yes[n_no:]:
            del r["questions"]["skill_possible"], r["gold"]["skill_possible"]
    with open(os.path.join(args.out_dir, "decisions_train.jsonl"), "w") as ftr, \
            open(os.path.join(args.out_dir, "decisions_test.jsonl"), "w") as fte:
        for split, r in records:
            if not r["questions"]:
                continue
            (ftr if split == "train" else fte).write(dumps(r) + "\n")
            stats[f"{split}:records"] += 1
            for name, g in r["gold"].items():
                stats[f"{split}:{name}"] += 1
                if name != "next_skill":
                    stats[f"{split}:{name}_{g['label']}"] += 1
                else:
                    opts = r["questions"][name]["criteria"]
                    stats[f"{split}:next_skill_verb:{split_action(opts[g['label']])[0]}"] += 1
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()
