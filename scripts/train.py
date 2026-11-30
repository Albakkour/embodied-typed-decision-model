"""Train LoRA adapters on the typed-decision mixture.

Usage:
    .venv-train/bin/python scripts/train.py configs/train_smoke.yaml
    .venv-train/bin/python scripts/train.py configs/train_qwen3.5-4b.yaml --set train.max_steps=2000

Writes to <output_dir>: config.yaml, data_stats.json, train_log.jsonl,
adapter checkpoints (checkpoint-<step>/ and final/).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.config import load_config  # noqa: E402
from src.training.data import DecisionCollator, DecisionDataset, load_splits, stream_weights  # noqa: E402
from src.training.evaluation import collect_logits, report, to_device  # noqa: E402
from src.training.model import (DTYPES, decision_logits, decision_loss, label_token_ids,  # noqa: E402
                                load_model, load_processor, trainable_summary)


def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=[], help="override, e.g. train.lr=1e-4")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    tcfg = cfg["train"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    random.seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])
    torch.manual_seed(tcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, stats = load_splits(cfg["data"])
    stats.update({f"n_{k}": len(v) for k, v in splits.items()})
    with open(out_dir / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in stats.items() if k.startswith("n_")}))
    if not splits["train"]:
        sys.exit("no training records; check data.streams and image_roots")

    processor = load_processor(cfg["model"])
    collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                include_state=cfg["data"].get("include_state", True),
                                max_length=cfg["data"].get("max_length"))
    model = load_model(cfg["model"], cfg["lora"]).to(device)
    # Trainable (LoRA) weights in fp32; the frozen backbone stays in its dtype.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    summary = trainable_summary(model)
    print(json.dumps(summary))
    assert summary["trainable_in_visual"] == 0, "vision tower must stay frozen"

    total_steps = tcfg["max_steps"]
    accum = tcfg.get("grad_accum", 1)
    weights = stream_weights(splits["train"], {s: v["weight"] for s, v in cfg["data"]["streams"].items()})
    sampler = WeightedRandomSampler(weights, num_samples=total_steps * accum * tcfg["batch_size"],
                                    replacement=True, generator=torch.Generator().manual_seed(tcfg["seed"]))
    train_loader = DataLoader(DecisionDataset(splits["train"], shuffle_choice_options=True, seed=tcfg["seed"]),
                              batch_size=tcfg["batch_size"], sampler=sampler, collate_fn=collator,
                              num_workers=tcfg.get("num_workers", 2))
    # Fixed random subset, so every stream and question type shows up in the val metrics.
    val_records = list(splits["val"])
    random.Random(tcfg["seed"]).shuffle(val_records)
    val_records = val_records[: tcfg.get("max_eval_records", 2000)]
    val_loader = DataLoader(DecisionDataset(val_records), batch_size=tcfg.get("eval_batch_size", tcfg["batch_size"]),
                            collate_fn=collator, num_workers=tcfg.get("num_workers", 2))

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, tcfg.get("warmup_steps", 0), total_steps))
    amp_dtype = DTYPES[cfg["model"].get("dtype", "bfloat16")] if device.type == "cuda" else None
    if amp_dtype == torch.float32:
        amp_dtype = None
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    log = open(out_dir / "train_log.jsonl", "a")
    step, micro, running, t0 = 0, 0, [], time.time()
    model.train()
    for batch, _ in train_loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = decision_loss(decision_logits(model, batch), batch["target"]) / accum
        scaler.scale(loss).backward()
        running.append(loss.item() * accum)
        micro += 1
        if micro % accum:
            continue
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1
        if step % tcfg.get("log_every", 10) == 0 or step == total_steps:
            entry = {"step": step, "loss": float(np.mean(running)), "lr": scheduler.get_last_lr()[0],
                     "sec": round(time.time() - t0, 1)}
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            running = []
        if step % tcfg.get("eval_every", 500) == 0 or step == total_steps:
            rows = collect_logits(model, val_loader, device, amp_dtype)
            metrics = report(rows)
            entry = {"step": step, "val": {k: v for k, v in metrics.items() if k.endswith("/ALL")}}
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            model.save_pretrained(out_dir / f"checkpoint-{step}")
            model.train()
        if step >= total_steps:
            break
    model.save_pretrained(out_dir / "final")
    log.close()
    print(f"done: {out_dir / 'final'}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
