"""S1-Arena model adapter for the EDAN70 typed-decision model (Qwen3.5 + LoRA).

S1-Arena (https://github.com/TianyuCodings/S1-Arena) discovers model adapters under s1arena/models/. Link this file
there (integrations/s1arena/README.md); it finds the EDAN70 repository through its own resolved path, or through
$EDAN70_REPO.

The model answers every question at one decision token, exactly as in training (src/training/prompting.py): the
S1-Arena request is turned into one flat schema-v2 example per question (state fields as "Field: text", the
question's instructions, lettered options or numbered levels), and the softmax over the candidate label logits is
the answer distribution. S1-Arena requests carry no image, so the prompt is text only.

Spec: edan70:<adapter dir | Hugging Face id>[@key=value,...]
    adapter dir   a LoRA folder written by scripts/train.py (e.g. runs/qwen3.5-4b-lora_v2/best); the base model and
                  dtype come from <adapter dir>/../config.yaml, or from adapter_config.json
    HF id         a base model without LoRA (e.g. Qwen/Qwen3.5-4B), for the baseline row
keys:
    temps   path of a temperatures.json ({qtype: T}, scripts/evaluate.py), or "none"; default
            <adapter dir>/eval/temperatures.json when it exists
    base    override the base model of an adapter
    dtype   bfloat16 | float16 | float32 (default: the run's dtype; float16 on GPUs without bf16)
    batch   questions per forward pass (default 16)
    tokens  token budget per forward pass, rows x padded length (default 32768)
    maxlen  longest prompt accepted, in tokens (default 16384); longer questions are refused and score 0
    tag     name shown in the model id instead of the one derived from the path

Limits of the model, not of S1-Arena: at most 10 choice options (letters A-J) and 10 score levels; a question with
more is refused ("rejected: ..."), so it scores 0 as S1-Arena prescribes for inputs a model cannot take.
One exception: a choice whose options are shifts of the gripper along x/y/z by a few step sizes plus open/close
(embodied/tabletop_loop, 14 options) is asked as two questions, the direction among the eight motion primitives
the model was trained on (forward = +y, right = +x, up = +z) and the step size; an option's probability is
P(direction) x P(size), and P(direction) alone for open/close. Two forward passes per decision.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ..registry import register_model
from ..schema import Answer, DecisionRequest, ModelResponse
from .base import ModelAdapter

REJECTED = "rejected: "  # prefix of final errors (s1arena.runner.is_final): not retried
QTYPE = {"choice": "choice", "boolean": "noul", "score": "score"}  # S1-Arena type -> EDAN70 qtype


MOTION_KEY = re.compile(r"^([xyz])([+-])(\d+)cm$")
AXIS_PRIMITIVE = {("y", "+"): "move_forward", ("y", "-"): "move_backward", ("x", "-"): "move_left",
                  ("x", "+"): "move_right", ("z", "+"): "move_up", ("z", "-"): "move_down"}
GRIP_KEYS = ("open_gripper", "close_gripper")
PRIMITIVE_ORDER = ("move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
                   "open_gripper", "close_gripper")
DIRECTION_TEXT = {
    "move_forward": "Move the gripper forward, away from the robot base (+y).",
    "move_backward": "Move the gripper backward, toward the robot base (-y).",
    "move_left": "Move the gripper to the robot's left (-x).",
    "move_right": "Move the gripper to the robot's right (+x).",
    "move_up": "Raise the gripper, away from the table (+z).",
    "move_down": "Lower the gripper, toward the table (-z).",
    "open_gripper": "Open the gripper to release what it holds.",
    "close_gripper": "Close the gripper to grasp what is between its fingers.",
}
CHOICE_LIMIT = 10  # letters A-J


def motion_factors(question) -> tuple[list[str], list[int], dict[str, tuple[str, int | None]]] | None:
    """(direction keys, step sizes in cm, option -> (direction, size or None)) for a choice with more than
    CHOICE_LIMIT options that are all axis shifts or gripper commands; None for any other question."""
    if question.type != "choice" or len(question.criteria) <= CHOICE_LIMIT:
        return None
    parts: dict[str, tuple[str, int | None]] = {}
    for key in question.criteria:
        if key in GRIP_KEYS:
            parts[key] = (key, None)
            continue
        m = MOTION_KEY.match(key)
        if not m:
            return None
        parts[key] = (AXIS_PRIMITIVE[(m[1], m[2])], int(m[3]))
    directions = [d for d in PRIMITIVE_ORDER if any(p[0] == d for p in parts.values())]
    sizes = sorted({p[1] for p in parts.values() if p[1] is not None})
    if not 2 <= len(sizes) <= CHOICE_LIMIT:
        return None
    return directions, sizes, parts


def factored_examples(fields: dict[str, str], name: str, question, factors) -> dict[str, dict[str, Any]]:
    """The direction and step-size questions that replace one factorable choice."""
    directions, sizes, _ = factors
    base = question.instructions.strip()
    direction = {"id": f"{name}#direction", "qtype": "choice", "state_fields": fields, "state_vector": None,
                 "question": base + " Choose the direction of the next primitive; its step size is asked separately.",
                 "option_keys": directions, "options": [DIRECTION_TEXT[d] for d in directions]}
    size = {"id": f"{name}#size", "qtype": "choice", "state_fields": fields, "state_vector": None,
            "question": base + " If the next primitive shifts the gripper, how long should the step be?",
            "option_keys": [f"{s}cm" for s in sizes], "options": [f"A step of {s / 100:.2f} m." for s in sizes]}
    return {"direction": direction, "size": size}


def combine_factors(factors, p_direction: list[float], p_size: list[float]) -> list[float]:
    """Option probabilities in criteria order from the two factor distributions (they sum to 1)."""
    directions, sizes, parts = factors
    pd = dict(zip(directions, p_direction))
    ps = dict(zip(sizes, p_size))
    return [pd[d] * (1.0 if s is None else ps[s]) for d, s in parts.values()]


def repo_root() -> Path:
    if os.environ.get("EDAN70_REPO"):
        return Path(os.environ["EDAN70_REPO"]).resolve()
    return Path(__file__).resolve().parents[2]  # integrations/s1arena/edan70.py -> repository root


def parse_spec(arg: str) -> tuple[str, dict[str, str]]:
    target, _, opts = arg.partition("@")
    return target, dict(kv.split("=", 1) for kv in opts.split(",") if kv)


def state_fields(state: dict[str, Any]) -> dict[str, str]:
    """S1-Arena state values may be numbers, lists or objects; EDAN70 prompts take text fields."""
    out = {}
    for key, value in state.items():
        if value is None:
            continue
        out[str(key)] = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return out


def flat_example(fields: dict[str, str], name: str, question) -> dict[str, Any]:
    """One S1-Arena question -> the flat schema-v2 example that src/training/prompting.py renders."""
    qtype = QTYPE[question.type]
    rec = {"id": name, "qtype": qtype, "question": question.instructions.strip(),
           "state_fields": fields, "state_vector": None}
    if question.type == "choice":
        rec["option_keys"] = list(question.criteria)
        rec["options"] = list(question.criteria.values())
    elif question.type == "score":
        rec["option_keys"] = [str(i) for i in range(len(question.criteria))]
        rec["options"] = list(question.criteria)
    else:
        rec["option_keys"] = ["yes", "no"]
        rec["options"] = ["yes", "no"]
    return rec


def to_arena_probs(question, probs: list[float]) -> dict[str, float]:
    """Candidate-label probabilities (in candidate_labels order) -> S1-Arena option ids."""
    if question.type == "boolean":
        return {"true": probs[0], "false": probs[1]}  # NOUL_LABELS = ("yes", "no")
    return dict(zip(question.option_ids(), probs))


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    z = [x / temperature for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


@register_model
class Edan70Model(ModelAdapter):
    kind = "edan70"
    native_probs = True
    probability_source = "label-token logits at one decision token (Qwen3.5 + LoRA, EDAN70)"

    def __init__(self, arg: str = "Qwen/Qwen3.5-0.8B") -> None:
        root = str(repo_root())
        if root not in sys.path:
            sys.path.insert(0, root)
        target, opts = parse_spec(arg)
        self.opts = opts
        path = Path(target).expanduser()
        self.adapter = path.resolve() if (path / "adapter_config.json").exists() else None
        self.model_cfg = self._model_cfg(target)
        self.temperatures = self._temperatures()
        self.batch = int(opts.get("batch", 16))
        self.tokens = int(opts.get("tokens", 32768))
        self.maxlen = int(opts.get("maxlen", 16384))
        if "tag" in opts:
            self.name = opts["tag"]
        elif self.adapter:
            self.name = f"{self.adapter.parent.name}/{self.adapter.name}"
        else:
            self.name = self.model_cfg["name"]
        self._lock = threading.Lock()
        self._model = None

    # ---- configuration -------------------------------------------------------------------------------------------

    def _model_cfg(self, target: str) -> dict[str, Any]:
        cfg: dict[str, Any] = {"name": target, "dtype": "bfloat16", "attn_implementation": "sdpa"}
        if self.adapter:
            run_cfg = self.adapter.parent / "config.yaml"
            if run_cfg.exists():
                import yaml

                with open(run_cfg) as f:
                    cfg.update((yaml.safe_load(f) or {}).get("model", {}))
            else:
                with open(self.adapter / "adapter_config.json") as f:
                    cfg["name"] = json.load(f)["base_model_name_or_path"]
        cfg["name"] = self.opts.get("base", cfg["name"])
        if "dtype" in self.opts:
            cfg["dtype"] = self.opts["dtype"]
        cfg.pop("max_image_pixels", None)  # text only
        return cfg

    def _temperatures(self) -> dict[str, float]:
        spec = self.opts.get("temps")
        if spec == "none":
            return {}
        path = Path(spec).expanduser() if spec else (self.adapter / "eval" / "temperatures.json" if self.adapter else None)
        if path is None or not path.exists():
            if spec:
                raise FileNotFoundError(f"temperatures file {path} not found")
            return {}
        with open(path) as f:
            return {k: float(v) for k, v in json.load(f).items()}

    @property
    def model_id(self) -> str:
        suffix = "" if not self.temperatures else "@T=" + ",".join(
            f"{k}:{v:.3g}" for k, v in sorted(self.temperatures.items()))
        return f"edan70/{self.name}{suffix}"

    # ---- model ---------------------------------------------------------------------------------------------------

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch

        from src.training.model import load_model, load_processor, label_token_ids

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda" and self.model_cfg["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            self.model_cfg["dtype"] = "float16"
        if device.type == "cpu":
            self.model_cfg["dtype"] = "float32"
        self._processor = load_processor(self.model_cfg)
        self._label_ids = label_token_ids(self._processor.tokenizer)
        self._model = load_model(self.model_cfg, adapter_path=str(self.adapter) if self.adapter else None).to(device)
        self._model.eval()
        self._device = device

    def _prompt(self, rec: dict[str, Any]) -> str:
        from src.training.prompting import chat_messages

        return self._processor.apply_chat_template(chat_messages(rec, 0), tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)

    def _forward(self, rows: list[dict[str, Any]]) -> list[list[float]]:
        import torch

        from src.training.model import decision_logits

        enc = self._processor(text=[r["text"] for r in rows], padding=True, return_tensors="pt")
        k = max(len(r["labels"]) for r in rows)
        cand_ids = torch.zeros(len(rows), k, dtype=torch.long)
        cand_mask = torch.zeros(len(rows), k, dtype=torch.bool)
        for i, r in enumerate(rows):
            cand_ids[i, :len(r["labels"])] = torch.tensor([self._label_ids[lab] for lab in r["labels"]])
            cand_mask[i, :len(r["labels"])] = True
        enc["cand_ids"], enc["cand_mask"] = cand_ids, cand_mask
        enc = {key: v.to(self._device) for key, v in enc.items()}
        with torch.no_grad():
            logits = decision_logits(self._model, enc)
        return [logits[i, :len(r["labels"])].tolist() for i, r in enumerate(rows)]

    def _batches(self, rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Rows sorted by length, cut so that rows x longest length stays within the token budget."""
        batches: list[list[dict[str, Any]]] = []
        for row in sorted(rows, key=lambda r: r["length"]):
            cur = batches[-1] if batches else None
            if cur and len(cur) < self.batch and (len(cur) + 1) * row["length"] <= self.tokens:
                cur.append(row)
            else:
                batches.append([row])
        return batches

    # ---- S1-Arena interface --------------------------------------------------------------------------------------

    def decide(self, request: DecisionRequest, sample: int = 0) -> ModelResponse:
        started = time.perf_counter()
        response = self.decide_many([(request, sample)])[0]
        response.latency_ms = (time.perf_counter() - started) * 1000
        return response

    def decide_many(self, jobs: list[tuple[DecisionRequest, int]]) -> list[ModelResponse]:
        """Answer every question of every request; the model is deterministic, so the sample number is unused."""
        from src.training.prompting import candidate_labels

        with self._lock:
            self._load()
            started = time.perf_counter()
            rows: list[dict[str, Any]] = []
            refused: list[dict[str, str]] = [{} for _ in jobs]
            failed: list[dict[str, str]] = [{} for _ in jobs]
            factored: dict[tuple[int, str], Any] = {}
            for j, (request, _) in enumerate(jobs):
                fields = state_fields(request.state)
                for name, question in request.questions.items():
                    factors = motion_factors(question)
                    if factors:
                        factored[(j, name)] = factors
                        recs = factored_examples(fields, name, question, factors)
                    else:
                        recs = {None: flat_example(fields, name, question)}
                    staged = []
                    for part, rec in recs.items():
                        try:
                            labels = candidate_labels(rec)
                        except ValueError as error:  # more than 10 options or levels
                            refused[j][name] = str(error).removeprefix(f"{rec['id']}: ")
                            break
                        text = self._prompt(rec)
                        length = len(self._processor.tokenizer(text, add_special_tokens=False)["input_ids"])
                        if length > self.maxlen:
                            refused[j][name] = f"prompt of {length} tokens, more than maxlen={self.maxlen}"
                            break
                        staged.append({"job": j, "name": name, "part": part, "qtype": rec["qtype"], "text": text,
                                       "labels": labels, "length": length})
                    else:
                        rows += staged
            answers: list[dict[str, Answer]] = [{} for _ in jobs]
            parts: dict[tuple[int, str], dict[str, list[float]]] = {}
            for batch in self._batches(rows):
                try:
                    logits = self._forward(batch)
                except Exception as error:  # e.g. out of memory: a failed call, retried on the next run
                    import torch

                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    for r in batch:
                        failed[r["job"]][r["name"]] = f"{type(error).__name__}: {str(error)[:200]}"
                    continue
                for r, lg in zip(batch, logits):
                    question = jobs[r["job"]][0].questions[r["name"]]
                    probs = softmax(lg, self.temperatures.get(r["qtype"], 1.0))
                    if r["part"] is None:
                        answers[r["job"]][r["name"]] = Answer(probs=to_arena_probs(question, probs))
                    else:
                        parts.setdefault((r["job"], r["name"]), {})[r["part"]] = probs
            for (j, name), factors in factored.items():
                got = parts.get((j, name), {})
                if "direction" in got and "size" in got:
                    probs = combine_factors(factors, got["direction"], got["size"])
                    answers[j][name] = Answer(probs=to_arena_probs(jobs[j][0].questions[name], probs))
            per_job = round((time.perf_counter() - started) * 1000 / max(1, len(jobs)), 1)

        responses = []
        for j in range(len(jobs)):
            tokens = sum(r["length"] for r in rows if r["job"] == j and r["name"] in answers[j])
            error = None
            if failed[j]:  # retried later: no "rejected" prefix
                error = "; ".join(f"{n}: {e}" for n, e in failed[j].items())[:300]
            elif refused[j]:
                error = REJECTED + "; ".join(f"{n}: {e}" for n, e in refused[j].items())[:300]
            responses.append(ModelResponse(answers=answers[j], error=error, cost_usd=0.0,
                                           usage={"input_tokens": tokens, "batch_ms_per_request": per_job}))
        return responses
