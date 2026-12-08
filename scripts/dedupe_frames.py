"""Remove image-level leaks from one converted v2 source, in place.

Some datasets store the same frames under several episode ids: BridgeData V2 keeps a
trajectory once per language annotation, RT-1 has at least one episode recorded twice, and
RoboVQA cuts several clips (with different questions) that end on the same frame. Episode-based
splits then put identical images in train and test, and the loader's hash split can put them in
train and val. This script, run after the converter:

  1. drops train records whose image file is byte-identical to an image in a non-train file
     (official test, held-out goals, ...);
  2. joins the episodes of one file (eval_set + episode, as the loader keys them) that share an
     identical image into one group (union-find) and writes meta.group ("<eval_set>/<episode>" of
     the group's smallest member) on every record of a joined group, so the loader keeps them in
     one split (src/training/data.py:group_key);
  3. updates the record / question counts in stats.json.

Usage (from the data workspace):
    .venv/bin/python -I <repo>/scripts/dedupe_frames.py out/v2/s2/bridge out/s2/bridge
    .venv/bin/python -I <repo>/scripts/dedupe_frames.py out/v2/s2/rt1 out/s2/rt1
    .venv/bin/python -I <repo>/scripts/dedupe_frames.py out/v2/s3/robovqa out/s3/robovqa
    .venv/bin/python -I <repo>/scripts/dedupe_frames.py out/v2/s3/ebman data/eb_man_traj
"""
import argparse
import collections
import glob
import hashlib
import json
import os


def file_tag(path):
    return os.path.basename(path)[len("decisions_"):-len(".jsonl")]


def image_hash(root, ref, cache):
    path = os.path.join(root, ref.split(":", 1)[1])
    if path not in cache:
        cache[path] = hashlib.md5(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None
    return cache[path]


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def episode_key(rec):
    meta = rec["meta"]
    return f"{meta['eval_set']}/{meta['episode']}" if meta.get("eval_set") is not None else str(meta["episode"])


def update_stats(path, counts):
    """Write the new per-file record / question counts into the converter's stats.json layout."""
    if not os.path.exists(path):
        return
    stats = json.load(open(path))
    for tag, (n_rec, by_type) in counts.items():
        n_q = sum(by_type.values())
        if isinstance(stats.get("stats"), dict) and f"records_{tag}" in stats["stats"]:  # S1/S2 robot sources
            stats["stats"][f"records_{tag}"], stats["stats"][f"questions_{tag}"] = n_rec, n_q
        elif f"records_{tag}" in stats:  # EB-Man
            stats[f"records_{tag}"] = n_rec
        else:  # RoboVQA: train / official_val / heldout_goals
            key = {"train": "train", "test": "official_val", "test_heldout": "heldout_goals"}.get(tag)
            if key and f"{key}:records" in stats:
                stats[f"{key}:records"] = n_rec
                for qtype, n in by_type.items():
                    stats[f"{key}:{qtype}"] = n
    with open(path, "w") as f:
        json.dump(stats, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("v2_dir", help="folder with decisions_<split>.jsonl")
    ap.add_argument("image_root", help="folder the record's image paths are relative to")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.v2_dir, "decisions_*.jsonl")))
    data = {file_tag(p): [json.loads(line) for line in open(p)] for p in files}
    cache = {}
    hashes = {tag: [image_hash(args.image_root, r["image"], cache) if r.get("image") else None for r in recs]
              for tag, recs in data.items()}

    # 1. train records whose image also appears outside train
    held_out = {h for tag, hs in hashes.items() if tag != "train" for h in hs if h}
    report = collections.Counter()
    if "train" in data:
        keep = [h is None or h not in held_out for h in hashes["train"]]
        report["train_dropped_image_in_test"] = keep.count(False)
        data["train"] = [r for r, k in zip(data["train"], keep) if k]
        hashes["train"] = [h for h, k in zip(hashes["train"], keep) if k]

    # 2. group the episodes that share an identical image
    uf, first_episode = UnionFind(), {}
    for tag, recs in data.items():
        for r, h in zip(recs, hashes[tag]):
            ep = episode_key(r)
            uf.find(ep)
            if h:
                if (tag, h) in first_episode:
                    uf.union(first_episode[(tag, h)], ep)
                else:
                    first_episode[(tag, h)] = ep
    sizes = collections.Counter(uf.find(ep) for ep in uf.parent)
    report["episode_groups_joined"] = sum(n > 1 for n in sizes.values())
    report["episodes_in_joined_groups"] = sum(n for n in sizes.values() if n > 1)

    counts = {}
    for tag, recs in data.items():
        by_type = collections.Counter()
        for r in recs:
            r["meta"].pop("group", None)
            root = uf.find(episode_key(r))
            if sizes[root] > 1:
                r["meta"]["group"] = root
            by_type.update(q["type"] for q in r["questions"].values())
        counts[tag] = (len(recs), by_type)
        with open(os.path.join(args.v2_dir, f"decisions_{tag}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    update_stats(os.path.join(args.v2_dir, "stats.json"), counts)
    with open(os.path.join(args.v2_dir, "dedupe_frames.json"), "w") as f:
        json.dump(dict(report), f, indent=1)
    print(json.dumps(dict(report)))


if __name__ == "__main__":
    main()
