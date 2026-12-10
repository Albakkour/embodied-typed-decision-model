"""Unit tests for the model-independent training code: prompts, targets, metrics, calibration,
checkpoint bookkeeping.

Run with `.venv-train/bin/python -m pytest tests/test_training_core.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.calibration import fit_temperature, softmax  # noqa: E402
from src.training.checkpoint import (STATE_FILE, list_checkpoints, prune_checkpoints,  # noqa: E402
                                     resolve_resume, save_best, validation_score)
from src.training.data import assign_split, group_key, stream_weights  # noqa: E402
from src.training.metrics import expected_calibration_error, summarize  # noqa: E402
from src.training.prompting import (SCORE_BINS, candidate_labels, prompt_text,  # noqa: E402
                                    score_bin_centers, score_target, shuffle_options,
                                    target_distribution)

CHOICE = {"id": "c1", "qtype": "choice", "question": "Which action?", "state": [0.1, 0.2],
          "options": ["move up", "move down", "open", "close"], "answer": "open"}
NOUL = {"id": "n1", "qtype": "noul", "question": "Should it open?", "options": ["yes", "no"],
        "answer": "no"}
SCORE = {"id": "s1", "qtype": "score", "question": "How similar?", "options": None, "answer": 0.5}


def test_choice_labels_and_target():
    assert candidate_labels(CHOICE) == ["A", "B", "C", "D"]
    assert target_distribution(CHOICE) == [0, 0, 1, 0]
    text = prompt_text(CHOICE)
    assert "C. open" in text and text.startswith("Robot state: [0.100, 0.200]")


def test_noul_target():
    assert candidate_labels(NOUL) == ["yes", "no"]
    assert target_distribution(NOUL) == [0, 1]


def test_score_target_is_two_hot_and_preserves_mean():
    for v in (0.0, 0.37, 0.5, 1.0):
        t = score_target(v)
        assert len(t) == SCORE_BINS and abs(sum(t) - 1) < 1e-9
        assert abs(np.dot(t, score_bin_centers()) - v) < 1e-9
    assert target_distribution(SCORE) == score_target(0.5)


def test_shuffle_keeps_answer_valid():
    rng = np.random.default_rng(0)
    for _ in range(20):
        rec = shuffle_options(CHOICE, rng)
        assert sorted(rec["options"]) == sorted(CHOICE["options"])
        assert rec["options"][int(np.argmax(target_distribution(rec)))] == "open"


def test_too_many_options_rejected():
    with pytest.raises(ValueError):
        candidate_labels(dict(CHOICE, options=[str(i) for i in range(11)]))


def test_split_keeps_episodes_together():
    recs = [{"source": "S2/bridge", "split": "train", "episode": f"ep{e}", "id": f"ep{e}-t{t}"}
            for e in range(200) for t in range(5)]
    by_ep = {}
    for r in recs:
        by_ep.setdefault(r["episode"], set()).add(assign_split(r, 0.1, 0.1))
    assert all(len(s) == 1 for s in by_ep.values())
    assert {"train", "val"} <= set.union(*by_ep.values())
    assert assign_split(dict(recs[0], split="test"), 0.1, 0.1) == "test"
    assert group_key({"source": "S4/piqa", "id": "x"}) == "S4/piqa/x"
    # episodes joined by scripts/dedupe_frames.py share one split whatever their own ids
    a = {"source": "S3/eb-man", "split": "train", "eval_set": "base", "episode": 3, "group": "base/1"}
    b = {"source": "S3/eb-man", "split": "train", "eval_set": "visual", "episode": 9, "group": "base/1"}
    assert group_key(a) == group_key(b) == "S3/eb-man/base/1"
    assert group_key(dict(a, group=None)) == "S3/eb-man/base/3"


def test_stream_weights_give_configured_shares():
    recs = [{"_stream": "A"}] * 10 + [{"_stream": "B"}] * 90
    w = stream_weights(recs, {"A": 0.5, "B": 0.5})
    assert abs(sum(w[:10]) - 0.5) < 1e-9 and abs(sum(w[10:]) - 0.5) < 1e-9


def test_metrics_perfect_and_ece():
    probs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    m = summarize(probs, [0, 1])
    assert m["accuracy"] == 1.0 and m["ece"] == 0.0 and m["brier"] == 0.0
    # Always 80% confident, right half of the time -> ECE 0.3.
    assert abs(expected_calibration_error([0.8] * 10, [1] * 5 + [0] * 5) - 0.3) < 1e-9


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(0)
    logits, targets = [], []
    for _ in range(2000):
        true_logits = rng.normal(size=4)
        targets.append(int(rng.choice(4, p=softmax(true_logits))))
        logits.append(true_logits * 3.0)  # model 3x too sharp
    assert abs(fit_temperature(logits, targets) - 3.0) < 0.4


def _fake_checkpoint(out, step, complete=True):
    path = out / f"checkpoint-{step}"
    path.mkdir()
    (path / "adapter_model.safetensors").write_text("x")
    if complete:
        (path / STATE_FILE).write_text("x")
    return path


def test_resume_picks_latest_complete_checkpoint(tmp_path):
    assert resolve_resume(tmp_path, "auto") is None
    _fake_checkpoint(tmp_path, 500)
    _fake_checkpoint(tmp_path, 1000)
    _fake_checkpoint(tmp_path, 1500, complete=False)  # job died while saving
    assert resolve_resume(tmp_path, "auto").name == "checkpoint-1000"
    assert resolve_resume(tmp_path, "none") is None
    with pytest.raises(FileNotFoundError):
        resolve_resume(tmp_path, str(tmp_path / "checkpoint-1500"))


def test_prune_keeps_the_most_recent(tmp_path):
    for step in (500, 1000, 1500, 2000):
        _fake_checkpoint(tmp_path, step)
    assert prune_checkpoints(tmp_path, 2) == ["checkpoint-500", "checkpoint-1000"]
    assert [s for s, _ in list_checkpoints(tmp_path)] == [1500, 2000]
    assert prune_checkpoints(tmp_path, 0) == []


def test_validation_score_averages_question_types(tmp_path):
    metrics = {"choice/ALL": {"nll": 1.0}, "noul/ALL": {"nll": 0.5}, "choice/S2/rt1": {"nll": 9.0}}
    assert validation_score(metrics) == 0.75
    ckpt = _fake_checkpoint(tmp_path, 500)
    save_best(ckpt, tmp_path, 500, 0.75, metrics)
    assert (tmp_path / "best" / "best.json").exists()
    assert not (tmp_path / "best" / STATE_FILE).exists()


def test_scale_lora_interpolates_between_base_and_adapter():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from src.training.model import scale_lora

    def make():
        torch.manual_seed(0)
        base = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
        model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["0", "2"]))
        for name, p in model.named_parameters():
            if "lora_B" in name:  # B starts at zero; make the adapter change the output
                torch.nn.init.normal_(p)
        return model.eval()

    x = torch.randn(5, 8)
    with torch.no_grad():
        full = make()(x)
        m0 = make()
        with m0.disable_adapter():
            base_out = m0(x)
        assert not torch.allclose(full, base_out)
        m = make()
        assert scale_lora(m, 0.0) == 2
        assert torch.allclose(m(x), base_out, atol=1e-6)
        m = make()
        scale_lora(m, 1.0)
        assert torch.allclose(m(x), full, atol=1e-6)
        m = make()
        scale_lora(m, 0.5)
        half = m(x)
        assert not torch.allclose(half, full) and not torch.allclose(half, base_out)
    with pytest.raises(ValueError):
        scale_lora(torch.nn.Linear(2, 2), 0.5)
    with pytest.raises(ValueError):
        scale_lora(make(), -1.0)


def test_collect_results_finds_scaled_eval_folders(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from collect_results import eval_folders

    for name in ("eval", "eval_s0.5", "eval_s0.75", "eval_erqa", "eval_erqa_s0.5", "eval_sx"):
        (tmp_path / name).mkdir()
    assert [(f.name, s) for f, s in eval_folders(tmp_path, "eval")] == \
        [("eval", None), ("eval_s0.5", "0.5"), ("eval_s0.75", "0.75")]
    assert [(f.name, s) for f, s in eval_folders(tmp_path, "eval_erqa")] == \
        [("eval_erqa", None), ("eval_erqa_s0.5", "0.5")]
    assert eval_folders(tmp_path / "missing", "eval") == [(tmp_path / "missing" / "eval", None)]


def test_demo_selection_rule():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_demo import pick_episode, select_examples

    def rec(i, step=None):
        return {"id": f"r{i}/next_action", "source": "S2/bridge", "question_name": "next_action",
                "option_keys": ["a", "b"], "options": ["A", "B"], "answer": "a",
                "_image_paths": ["x.jpg"], "episode": "e1" if step is not None else None, "step": step}

    recs = [rec(0), rec(1), rec(2), rec(3)]
    base = {"r0/next_action": [0.2, 0.8], "r1/next_action": [0.9, 0.1],
            "r2/next_action": [0.3, 0.7], "r3/next_action": [0.6, 0.4]}
    lora = {"r0/next_action": [0.9, 0.1], "r1/next_action": [0.95, 0.05],
            "r2/next_action": [0.1, 0.9], "r3/next_action": [0.4, 0.6]}
    picks = select_examples(recs, [base, lora], per_source=2)
    assert [(r["id"], tag) for r, tag in picks] == [("r0/next_action", "base wrong, LoRA right"),
                                                     ("r2/next_action", "most confident mistake")]
    picks = select_examples(recs, [lora], per_source=3)
    assert [tag for _, tag in picks] == ["confident and right", "most confident mistake", "confident and right"]

    steps = [rec(10, 6), rec(11, 0), rec(12, 3)]
    preds = {r["id"]: [0.5, 0.5] for r in steps}
    episode, ordered = pick_episode(steps, [preds], "S2/bridge")
    assert episode == "e1" and [r["step"] for r in ordered] == [0, 3, 6]
