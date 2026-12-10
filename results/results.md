# Results

Accuracy, Brier and ECE after temperature scaling (temperatures fitted on the training val split); ece_raw is before scaling. Test questions are never trained on.

### Own test split, by stream

| model | variant | S1 accuracy | S1 ece | S2 accuracy | S2 ece | S3 accuracy | S3 ece | S4 accuracy | S4 ece | ALL accuracy | ALL ece |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | base | 0.435 | 0.129 | 0.431 | 0.072 | 0.664 | 0.125 | 0.800 | 0.138 | 0.573 | 0.053 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | LoRA best | 0.932 | 0.023 | 0.808 | 0.008 | 0.798 | 0.017 | 0.879 | 0.010 | 0.832 | 0.007 |

### Own test split, all streams

| model | variant | ALL n | ALL accuracy | ALL brier | ALL ece_raw | ALL ece |
|---|---|---|---|---|---|---|
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | base | 36343 | 0.573 | 0.511 | 0.226 | 0.053 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | LoRA best | 36343 | 0.832 | 0.236 | 0.025 | 0.007 |

Not found (not evaluated yet): `runs/qwen3.5-4b-lora_v2/eval_erqa`, `runs/qwen3.5-4b-lora_v2/best/eval_erqa`, `runs/qwen3.5-4b-lora_v2/final/eval`, `runs/qwen3.5-4b-lora_v2/final/eval_erqa`
