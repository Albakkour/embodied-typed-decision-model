"""Backbone loading, LoRA setup and the decision-token readout.

The backbone is a Qwen3.5 vision-language model (4B for real runs, 0.8B for
smoke tests). The vision tower and projector (`model.visual.*`) stay frozen;
LoRA adapters go on the language model only: full-attention projections,
linear-attention (Gated DeltaNet) projections and the MLP.
"""
import torch
import torch.nn.functional as F

from .prompting import CHOICE_LABELS, NOUL_LABELS, SCORE_LABELS

# Language-model linear layers only; the regex keeps LoRA out of model.visual.*
LORA_TARGET_REGEX = (r".*language_model\.layers\.\d+\."
                     r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                     r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                     r"|mlp\.(gate_proj|up_proj|down_proj))")

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_processor(cfg):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(cfg["name"])
    processor.tokenizer.padding_side = "left"  # decision token = last position of every row
    if cfg.get("max_image_pixels"):
        # Qwen image processors read the pixel budget from size.longest_edge /
        # size.shortest_edge (total pixels, not edge length).
        ip, max_px = processor.image_processor, cfg["max_image_pixels"]
        ip.size["longest_edge"] = max_px
        ip.size["shortest_edge"] = min(ip.size["shortest_edge"] or max_px, max_px)
    return processor


def label_token_ids(tokenizer):
    """Map every answer label to its single token id; fail loudly otherwise."""
    ids = {}
    for lab in list(CHOICE_LABELS) + list(NOUL_LABELS) + list(SCORE_LABELS):
        toks = tokenizer.encode(lab, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"label {lab!r} is not a single token: {toks}")
        ids[lab] = toks[0]
    if len(set(ids.values())) != len(ids):
        raise ValueError("two labels share a token id")
    return ids


def load_model(cfg, lora_cfg=None, adapter_path=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        cfg["name"], dtype=DTYPES[cfg.get("dtype", "bfloat16")],
        attn_implementation=cfg.get("attn_implementation", "sdpa"))
    for p in model.parameters():
        p.requires_grad_(False)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=lora_cfg is not None)
    elif lora_cfg:
        model = get_peft_model(model, LoraConfig(
            r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"], lora_dropout=lora_cfg.get("dropout", 0.0),
            target_modules=LORA_TARGET_REGEX, bias="none"))
    if lora_cfg and cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def scale_lora(model, scale):
    """Multiply the LoRA update of every adapted layer by `scale` (0 = base model, 1 = adapter as trained).

    A scale below 1 interpolates between the base model and the trained adapter, which can keep
    more of the base model's out-of-domain behaviour. Returns the number of scaled layers.
    """
    from peft.tuners.lora import LoraLayer

    if scale < 0:
        raise ValueError(f"adapter scale must be >= 0, got {scale}")
    n = 0
    for module in model.modules():
        if isinstance(module, LoraLayer):
            for name in module.scaling:
                module.scaling[name] *= scale
            n += 1
    if n == 0:
        raise ValueError("no LoRA layers found: is an adapter loaded?")
    return n


def trainable_summary(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    visual = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ".visual." in n)
    return {"trainable": trainable, "total": total, "trainable_in_visual": visual}


READOUT_KEYS = ("cand_ids", "cand_mask", "target")  # added by DecisionCollator, not model inputs


def decision_logits(model, batch):
    """Logits of the candidate labels at the decision token: [B, K], -inf where padded."""
    # Everything else comes from the processor (input_ids, attention_mask,
    # pixel_values, image_grid_thw, mm_token_type_ids for M-RoPE, ...).
    inputs = {k: v for k, v in batch.items() if k not in READOUT_KEYS}
    out = model(**inputs, logits_to_keep=1, use_cache=False)
    last = out.logits[:, -1, :].float()  # left padding: last position is the decision token
    cand = torch.gather(last, 1, batch["cand_ids"])
    return cand.masked_fill(~batch["cand_mask"], float("-inf"))


def decision_loss(cand_logits, target):
    """Cross-entropy against a (possibly soft) target over the candidate labels."""
    logp = F.log_softmax(cand_logits, dim=-1)
    logp = torch.where(target > 0, logp, torch.zeros_like(logp))  # avoid 0 * -inf
    return -(target * logp).sum(-1).mean()
