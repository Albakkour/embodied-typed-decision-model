"""Unit tests for schema v2: validation, flattening, prompts, targets and loading.

Run with `.venv-train/bin/python -m pytest tests/test_decision_v2.py` (no torch needed).
"""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.conversion.shared_contract import (  # noqa: E402
    PRIMITIVE_IDS, gold_for, history_text, legal_primitives, next_action_question, progress_level,
    progress_question, robot_record, robot_state_fields, should_question, should_question_name)
from src.data.decision_v2 import flatten, level_dist, make_record, question, validate  # noqa: E402
from src.training.prompting import (candidate_labels, prompt_text, score_value,  # noqa: E402
                                    shuffle_options, target_distribution)


def robot_example():
    fields = robot_state_fields("move the fork", 0.0, ["down", None, "down"])
    questions = {"next_action": next_action_question(legal_primitives(False)),
                 should_question_name("close"): should_question("close"),
                 "progress": progress_question()}
    golds = {"next_action": gold_for(PRIMITIVE_IDS["close"]),
             should_question_name("close"): gold_for("yes"),
             "progress": gold_for(progress_level(12, 40))}
    return robot_record("S2/bridge", "train", "ep1-t12", "bridge:img/x.jpg", [0.1] * 7, fields,
                        questions, golds, {"episode": "ep1", "step": 12})


def test_robot_record_is_valid_and_flattens():
    rec = robot_example()
    validate(rec)
    assert rec["state"]["task"] == "Move the fork."
    assert rec["state"]["previous_actions"].splitlines()[1] == "2. no clear motion"
    # With an open gripper, "open" is a no-op and is not offered.
    assert "open_gripper" not in rec["questions"]["next_action"]["criteria"]
    flat = {q["question_name"]: q for q in flatten(rec)}
    assert set(flat) == {"next_action", "should_close_gripper", "progress"}
    assert flat["progress"]["answer"] == "1" and flat["next_action"]["episode"] == "ep1"
    assert flat["should_close_gripper"]["family"] == "should"


def test_choice_prompt_target_and_shuffle():
    q = next(x for x in flatten(robot_example()) if x["qtype"] == "choice")
    assert candidate_labels(q) == list("ABCDEFG")
    text = prompt_text(q)
    assert text.startswith("Task: Move the fork.\nGripper: open\nPrevious actions: 1. move the gripper down")
    assert "Robot state: [0.100" in text and "G. Close the gripper" in text
    rng = random.Random(0)
    for _ in range(10):
        s = shuffle_options(q, rng)
        t = target_distribution(s)
        assert s["option_keys"][t.index(1.0)] == "close_gripper"
        assert s["options"][t.index(1.0)].startswith("Close the gripper")


def test_score_levels_prompt_and_value():
    q = next(x for x in flatten(robot_example()) if x["qtype"] == "score")
    assert candidate_labels(q) == ["0", "1", "2", "3", "4"]
    assert "Levels:\n0. Just started" in prompt_text(q)
    assert target_distribution(q) == [0, 1, 0, 0, 0]
    assert score_value(q) == 0.25


def test_soft_dist_target():
    rec = make_record("S4/stsb", "train", "s1", None, {"sentence_1": "a", "sentence_2": "b"},
                      {"sim": question("score", "How similar?", ["x", "y", "z"])},
                      {"sim": {"label": "1", "dist": level_dist(1.25, 3)}})
    q = flatten(rec)[0]
    assert target_distribution(q) == pytest.approx([0.0, 0.75, 0.25])
    assert score_value(q) == pytest.approx(0.625)


def test_validation_errors():
    good = robot_example()
    with pytest.raises(ValueError):
        validate(dict(good, gold=dict(good["gold"], next_action={"label": "fly", "dist": None})))
    with pytest.raises(ValueError):
        validate(dict(good, state={"task": 3}))
    many = {f"o{i}": f"option {i}" for i in range(11)}
    with pytest.raises(ValueError):
        make_record("x", "train", "y", None, {}, {"q": question("choice", "?", many)}, {"q": gold_for("o1")})


def test_history_text():
    assert history_text([]) == "none" and history_text(None) == "not recorded"
    assert len(history_text(["up"] * 9).splitlines()) == 5


def test_loader_flattens_and_excludes(tmp_path):
    from src.training.data import load_splits
    rec = robot_example()
    (tmp_path / "d.jsonl").write_text(json.dumps(dict(rec, image=None)) + "\n")
    cfg = {"root": str(tmp_path), "streams": {"S2": {"files": ["d.jsonl"]}},
           "val_fraction": 0.0, "test_fraction": 0.0, "exclude_questions": ["S2/bridge/progress"]}
    splits, stats = load_splits(cfg)
    names = sorted(r["question_name"] for r in splits["train"])
    assert names == ["next_action", "should_close_gripper"]
    assert stats["S2:excluded:S2/bridge/progress"] == 1


def multi_image_record(positions=None):
    q = {"answer": question("choice", "Frame 1Frame 2Which frame shows the door?",
                            {"A": "frame 1", "B": "frame 2"})}
    return make_record("ERQA/spatial_reasoning", "test", "erqa-1", ["erqa:img/a.jpg", "erqa:img/b.jpg"], {},
                       q, {"answer": {"label": "B", "dist": None}}, image_positions=positions)


def test_image_list_and_positions_validate():
    validate(multi_image_record())
    validate(multi_image_record([0, 7]))
    with pytest.raises(ValueError):
        multi_image_record([0])  # one offset per image
    with pytest.raises(ValueError):
        make_record("X/y", "test", "r", "a:img/a.jpg", {}, {"q": question("noul", "Is it?")},
                    {"q": {"label": "yes", "dist": None}}, image_positions=[0])  # needs an image list


def test_chat_messages_images_first_or_interleaved():
    from src.training.prompting import chat_messages
    plain = flatten(multi_image_record())[0]
    content = chat_messages(plain, 2)[0]["content"]
    assert [c["type"] for c in content] == ["image", "image", "text"]
    assert content[2]["text"] == prompt_text(plain)
    inline = flatten(multi_image_record([0, 7]))[0]
    content = chat_messages(inline, 2)[0]["content"]
    assert [c["type"] for c in content] == ["image", "text", "image", "text"]
    assert content[1]["text"] == "Frame 1"
    assert content[3]["text"].startswith("Frame 2Which frame shows the door?\nOptions:\nA. frame 1")
    assert "".join(c.get("text", "") for c in content) == prompt_text(inline)
    # Single image and text only: unchanged layout (what training used).
    single = flatten(robot_example())[0]
    assert [c["type"] for c in chat_messages(single, 1)[0]["content"]] == ["image", "text"]
    assert [c["type"] for c in chat_messages(single, False)[0]["content"]] == ["text"]


def test_loader_resolves_image_lists(tmp_path):
    from src.training.data import load_splits
    (tmp_path / "img").mkdir()
    for name in ("a.jpg", "b.jpg"):
        (tmp_path / "img" / name).write_bytes(b"x")
    (tmp_path / "d.jsonl").write_text(json.dumps(multi_image_record([0, 7])) + "\n")
    cfg = {"root": str(tmp_path), "image_roots": {"erqa": "."}, "streams": {"E": {"files": ["d.jsonl"]}}}
    splits, _ = load_splits(cfg)
    (rec,) = splits["test"]
    assert [Path(p).name for p in rec["_image_paths"]] == ["a.jpg", "b.jpg"]
    assert rec["_image_path"] == rec["_image_paths"][0] and rec["image_positions"] == [0, 7]


def test_erqa_option_parser():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "convert_erqa", Path(__file__).resolve().parents[1] / "scripts" / "convert_erqa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stem, opts = mod.split_question("Where should the apple move? Choices: A. Arrow 1. B. Arrow 3. C. Arrow 2. "
                                    "Please answer directly with only the letter of the correct option and nothing else.")
    assert stem == "Where should the apple move?" and opts == {"A": "Arrow 1", "B": "Arrow 3", "C": "Arrow 2"}
    _, opts = mod.split_question("Did it? Choices:  A. B. No. C. Yes. D. Please answer directly with only the "
                                 "letter of the correct option and nothing else.")
    assert opts == {"A": "(empty option A)", "B": "No", "C": "Yes", "D": "(empty option D)"}
    stem, opts = mod.split_question("Where to move the cap? You have the following options. A: [638 481] "
                                    "B: [643 397] Please answer directly with only the letter of the correct "
                                    "option and nothing else.")
    assert stem.endswith("following options.") and opts == {"A": "[638 481]", "B": "[643 397]"}
