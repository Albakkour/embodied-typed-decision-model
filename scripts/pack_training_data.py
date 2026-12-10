"""Pack the data a training config needs into one tar file, to copy it to the GPU machine.

Takes the JSONL files listed in the config streams and every image they
reference (resolved through data.image_roots), leaving out records whose
questions are all removed by data.exclude_questions, with paths relative to
data.root, so the tar unpacks into a folder that can be passed as data.root.
Images are stored, not compressed (JPEG does not compress further).
Also writes MANIFEST.json (file list with sizes, SHA-256 of the JSONL files,
record counts) into the tar.

Usage (from the repository root):
    .venv-train/bin/python scripts/pack_training_data.py configs/train_qwen3.5-4b_v2.yaml \\
        configs/train_qwen3.5-0.8b_v2.yaml --out ../edan70_train_data.tar
On the GPU machine:
    mkdir -p $DATA_ROOT && tar -xf edan70_train_data.tar -C $DATA_ROOT
    .venv-train/bin/python scripts/pack_training_data.py --verify $DATA_ROOT
"""
import argparse
import fnmatch
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.config import load_config  # noqa: E402
from src.data.decision_v2 import flatten, is_v2  # noqa: E402
from src.training.data import ImageResolver  # noqa: E402

MANIFEST = "MANIFEST.json"


def data_root(cfg):
    repo_root = Path(__file__).resolve().parents[1]
    return (repo_root / os.path.expanduser(os.path.expandvars(cfg["data"]["root"]))).resolve()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _kept(question, exclude):
    """Same rule as the loader (src/training/data.py): drop "<source>/<family>" glob matches."""
    family = question.get("family")
    return not (family and any(fnmatch.fnmatch(f"{question['source']}/{family}", p) for p in exclude))


def collect(config_paths):
    """Return (root, {relative path: kind}), kind = 'jsonl' or 'image'."""
    root, files, missing_images = None, {}, 0
    for path in config_paths:
        cfg = load_config(path)
        r = data_root(cfg)
        if root is not None and r != root:
            sys.exit(f"{path}: data.root {r} differs from {root}; pack each root separately")
        root = r
        resolver = ImageResolver(str(root), cfg["data"].get("image_roots"))
        exclude = cfg["data"].get("exclude_questions") or []
        for spec in cfg["data"]["streams"].values():
            for rel in spec["files"]:
                if not (root / rel).exists():
                    print(f"skip missing file {rel}")
                    continue
                used = False
                with open(root / rel) as f:
                    for line in f:
                        raw = json.loads(line)
                        if not any(_kept(q, exclude) for q in (flatten(raw) if is_v2(raw) else [raw])):
                            continue  # every question of this record is excluded by the config
                        used = True
                        imgs = resolver.paths(raw["image"]) if raw.get("image") else None
                        if imgs is not None:
                            for img in imgs:
                                files[os.path.relpath(img, root)] = "image"
                        elif raw.get("image"):
                            missing_images += 1
                if used:
                    files[rel] = "jsonl"
                else:
                    print(f"skip {rel}: all its questions are excluded (data.exclude_questions)")
    print(f"{sum(k == 'jsonl' for k in files.values())} JSONL files, "
          f"{sum(k == 'image' for k in files.values())} images, "
          f"{missing_images} image references not available locally (the loader skips those records)")
    return root, files


def pack(config_paths, out):
    root, files = collect(config_paths)
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "configs": [str(p) for p in config_paths],
                "files": {}}
    total = 0
    for rel, kind in sorted(files.items()):
        size = (root / rel).stat().st_size
        total += size
        entry = {"size": size}
        if kind == "jsonl":
            entry["sha256"] = sha256(root / rel)
            with open(root / rel) as f:
                entry["records"] = sum(1 for _ in f)
        manifest["files"][rel] = entry
    print(f"packing {total / 1e9:.2f} GB into {out}")
    tmp = Path(str(out) + ".part")
    with tarfile.open(tmp, "w") as tar:
        data = json.dumps(manifest, indent=1).encode()
        info = tarfile.TarInfo(MANIFEST)
        info.size, info.mtime = len(data), int(time.time())
        tar.addfile(info, io.BytesIO(data))
        for i, rel in enumerate(sorted(files)):
            tar.add(root / rel, arcname=rel, recursive=False)
            if (i + 1) % 20000 == 0:
                print(f"  {i + 1}/{len(files)}", flush=True)
    tmp.rename(out)
    print(f"wrote {out} ({Path(out).stat().st_size / 1e9:.2f} GB)")


def verify(root):
    root = Path(root)
    manifest = json.loads((root / MANIFEST).read_text())
    bad = []
    for rel, entry in manifest["files"].items():
        p = root / rel
        if not p.exists() or p.stat().st_size != entry["size"]:
            bad.append(rel)
        elif "sha256" in entry and sha256(p) != entry["sha256"]:
            bad.append(rel)
    print(f"{len(manifest['files']) - len(bad)}/{len(manifest['files'])} files ok")
    for rel in bad[:20]:
        print(f"  bad or missing: {rel}")
    return not bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--out", default="../edan70_train_data.tar")
    parser.add_argument("--verify", metavar="DATA_ROOT", help="check an unpacked tar against its manifest")
    args = parser.parse_args()
    if args.verify:
        sys.exit(0 if verify(args.verify) else 1)
    if not args.configs:
        parser.error("give at least one config (or --verify DATA_ROOT)")
    pack(args.configs, args.out)


if __name__ == "__main__":
    main()
