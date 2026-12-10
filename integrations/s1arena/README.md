# S1-Arena adapter

`edan70.py` lets [S1-Arena](https://github.com/TianyuCodings/S1-Arena) (arXiv 2610.21244) score the EDAN70 model:
static typed-decision tasks (accuracy, Brier, ECE) and closed-loop environments such as
`embodied/tabletop_loop` (Meta-World MT10 in MuJoCo).

The model answers at one decision token with the same prompt layout as in training
(`src/training/prompting.py`). S1-Arena requests carry no image, so every prompt is text only.

## Install (next to this repository)

```bash
git clone https://github.com/TianyuCodings/S1-Arena.git ../external/S1-Arena
uv pip install --python .venv-train/bin/python -e ../external/S1-Arena        # add [envs] for closed loops
ln -sf "$PWD/integrations/s1arena/edan70.py" ../external/S1-Arena/s1arena/models/edan70.py
```

S1-Arena only discovers adapters under `s1arena/models/`, hence the symlink. The adapter finds this repository
through the symlink target (or `$EDAN70_REPO`).

## Run (from the S1-Arena folder)

```bash
S1=../../embodied-typed-decision-model/.venv-train/bin/s1arena
$S1 check-model edan70:Qwen/Qwen3.5-0.8B                                  # three toy requests
$S1 download                                                              # built requests into data/
$S1 run   --model edan70:Qwen/Qwen3.5-4B --leaf embodied --limit 20        # base model
$S1 run   --model edan70:/abs/path/runs/qwen3.5-4b-lora_v2/best --leaf embodied
$S1 score --models edan70:Qwen/Qwen3.5-4B edan70:/abs/path/runs/qwen3.5-4b-lora_v2/best --leaf embodied
```

Closed loop (needs `uv pip install -e '../external/S1-Arena[envs]'`):

```bash
$S1 play     --model edan70:<adapter> --env embodied/tabletop_loop --episodes 10
$S1 env-score --models edan70:<adapter> --env embodied/tabletop_loop --episodes 10
```

## Spec

`edan70:<adapter dir | Hugging Face id>[@key=value,...]`

| Key | Meaning |
|---|---|
| `temps` | `temperatures.json` to apply, or `none`; default `<adapter>/eval/temperatures.json` if present |
| `base` | base model of an adapter (default: `<adapter>/../config.yaml`, else `adapter_config.json`) |
| `dtype` | `bfloat16` / `float16` / `float32` (bf16 falls back to fp16 on GPUs without it) |
| `batch`, `tokens` | questions and token budget per forward pass (16, 32768) |
| `maxlen` | longest prompt accepted (16384 tokens); longer questions are refused and score 0 |
| `tag` | model id to show instead of the path-derived one |

Pass adapter paths as absolute paths: runs are cached under the model id, which is derived from the last two
path components.

## Known limits

- At most 10 choice options and 10 score levels (letters A-J, digits 0-9, as trained). Larger questions are
  refused (`rejected: ...`) and score 0.
- No image: the model was trained mostly with camera images, so robot tasks here are out of its training
  distribution. `tabletop_loop` gives privileged numeric state (positions in metres) instead.
