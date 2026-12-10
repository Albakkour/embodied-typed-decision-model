# Results

Accuracy, Brier and ECE after temperature scaling (temperatures fitted on the training val split); ece_raw is before scaling. Test questions are never trained on.

### Own test split, by stream

| model | variant | S1 accuracy | S1 ece | S2 accuracy | S2 ece | S3 accuracy | S3 ece | S4 accuracy | S4 ece | ALL accuracy | ALL ece |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | base | 0.435 | 0.129 | 0.431 | 0.072 | 0.664 | 0.125 | 0.800 | 0.138 | 0.573 | 0.053 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | LoRA best | 0.932 | 0.023 | 0.808 | 0.008 | 0.798 | 0.017 | 0.879 | 0.010 | 0.832 | 0.007 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | LoRA best | 0.413 | 0.089 | 0.450 | 0.055 | 0.826 | 0.060 | 0.880 | 0.055 | 0.626 | 0.038 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | LoRA final | 0.413 | 0.089 | 0.450 | 0.055 | 0.826 | 0.060 | 0.880 | 0.055 | 0.626 | 0.038 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2) | base | 0.405 | 0.030 | 0.389 | 0.062 | 0.574 | 0.141 | 0.583 | 0.123 | 0.471 | 0.067 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2) | LoRA best | 0.940 | 0.011 | 0.730 | 0.010 | 0.749 | 0.027 | 0.755 | 0.028 | 0.746 | 0.010 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2) | LoRA final | 0.940 | 0.011 | 0.730 | 0.010 | 0.749 | 0.027 | 0.755 | 0.028 | 0.746 | 0.010 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2_noS1S2) | LoRA best | 0.385 | 0.061 | 0.386 | 0.087 | 0.789 | 0.120 | 0.772 | 0.102 | 0.552 | 0.038 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2_noS1S2) | LoRA final | 0.385 | 0.061 | 0.386 | 0.087 | 0.789 | 0.120 | 0.772 | 0.102 | 0.552 | 0.038 |

### Own test split, all streams

| model | variant | ALL n | ALL accuracy | ALL brier | ALL ece_raw | ALL ece |
|---|---|---|---|---|---|---|
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | base | 36343 | 0.573 | 0.511 | 0.226 | 0.053 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | LoRA best | 36343 | 0.832 | 0.236 | 0.025 | 0.007 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | LoRA best | 36343 | 0.626 | 0.439 | 0.118 | 0.038 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | LoRA final | 36343 | 0.626 | 0.439 | 0.118 | 0.038 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2) | base | 36343 | 0.471 | 0.603 | 0.202 | 0.067 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2) | LoRA best | 36343 | 0.746 | 0.342 | 0.026 | 0.010 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2) | LoRA final | 36343 | 0.746 | 0.342 | 0.026 | 0.010 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2_noS1S2) | LoRA best | 36343 | 0.552 | 0.509 | 0.137 | 0.038 |
| Qwen3.5-0.8B (qwen3.5-0.8b-lora_v2_noS1S2) | LoRA final | 36343 | 0.552 | 0.509 | 0.137 | 0.038 |

### ERQA (400 questions), overall

| model | variant | ALL n | ALL accuracy | ALL brier | ALL ece_raw | ALL ece |
|---|---|---|---|---|---|---|
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | base | 400 | 0.403 | 0.706 | 0.301 | 0.071 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | LoRA best | 400 | 0.410 | 0.707 | 0.184 | 0.147 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | base | 400 | 0.407 | 0.850 | 0.305 | 0.305 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | LoRA best | 400 | 0.455 | 0.681 | 0.204 | 0.063 |

### ERQA accuracy by question type

| model | variant | action_reasoning accuracy | multi_view_reasoning accuracy | other accuracy | pointing accuracy | spatial_reasoning accuracy | state_estimation accuracy | task_reasoning accuracy | trajectory_reasoning accuracy | ALL accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | base | 0.361 | 0.297 | 0.286 | 0.559 | 0.405 | 0.418 | 0.421 | 0.424 | 0.403 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2) | LoRA best | 0.389 | 0.324 | 0.071 | 0.471 | 0.452 | 0.527 | 0.421 | 0.364 | 0.410 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | base | 0.375 | 0.324 | 0.214 | 0.559 | 0.405 | 0.400 | 0.474 | 0.424 | 0.407 |
| Qwen3.5-4B (qwen3.5-4b-lora_v2_noS1S2) | LoRA best | 0.431 | 0.216 | 0.143 | 0.500 | 0.571 | 0.491 | 0.500 | 0.455 | 0.455 |

Not found (not evaluated yet): `runs/qwen3.5-4b-lora_v2/final/eval`, `runs/qwen3.5-4b-lora_v2/final/eval_erqa`, `runs/qwen3.5-4b-lora_v2_noS1S2/eval`, `runs/qwen3.5-4b-lora_v2_noS1S2/final/eval_erqa`, `runs/qwen3.5-0.8b-lora_v2/eval_erqa`, `runs/qwen3.5-0.8b-lora_v2/best/eval_erqa`, `runs/qwen3.5-0.8b-lora_v2/final/eval_erqa`, `runs/qwen3.5-0.8b-lora_v2_noS1S2/eval`, `runs/qwen3.5-0.8b-lora_v2_noS1S2/eval_erqa`, `runs/qwen3.5-0.8b-lora_v2_noS1S2/best/eval_erqa`, `runs/qwen3.5-0.8b-lora_v2_noS1S2/final/eval_erqa`
