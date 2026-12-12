#!/usr/bin/env bash
# Rebuild the talk demo page (demo/index.html + demo/videos/) from saved predictions, videos and
# closed-loop episodes. One command for everyone who regenerates the page, so a rebuild never drops a
# section. Run from the repository root: bash scripts/build_demo.sh
# Override PY or OUT if needed, e.g. OUT=/tmp/demo/index.html bash scripts/build_demo.sh
set -euo pipefail

PY=${PY:-.venv-train/bin/python}
OUT=${OUT:-demo/index.html}
V2=runs/qwen3.5-4b-lora_v2
PP=runs/qwen3.5-4b-lora_v2_pp
OR=runs/qwen3.5-4b-lora_v2_oracle/libero_loop

rm -rf "$(dirname "$OUT")/videos"

"$PY" -I scripts/make_demo.py configs/train_qwen3.5-4b_v2_pp.yaml \
  --model "4B base=$V2/eval" --model "4B base=$V2/eval_erqa" \
  --model "4B + LoRA v2=$V2/best/eval" --model "4B + LoRA v2=$V2/best/eval_erqa" \
  --model "4B + LoRA v2_pp (ours)=$PP/best/eval" --model "4B + LoRA v2_pp (ours)=$PP/best/eval_erqa" \
  --data-config configs/eval_erqa.yaml \
  --video "Pick-and-place, scene 5: 4B + LoRA v2_pp (ours) places the cube=$PP/pick_place/lora_replay_servo/videos_overlay/seed05.mp4|JEV servo protocol, MuJoCo gantry arm. At every step the model answers two questions about the top camera image (is the cube left or right of the black dot under the gripper, above or below it); the bars are its probabilities and the gripper moves toward the chosen sides with halving steps. Lowering, grasping and releasing are scripted, as in the JEV model card. Cube placed after 38 decisions. Overall 16 of 20 scenes (95 % Wilson interval 58-92 %); the base model 2 of 20. Replay of the saved answers, so it is exactly what the model did." \
  --video "Same scene 5: the 4B base model misses=$V2/pick_place/base_replay_servo/videos/seed05.mp4|Same protocol and scene, base model without LoRA. The strip at the bottom shows its answers; after 84 decisions its search stops 4.7 cm from the red cube, so the scripted grasp misses. On the same 20 scenes v2_pp succeeds in 14 where the base fails and never the other way round (exact McNemar p = 0.0001)." \
  --video "Pick-and-place, scene 2: one of the 4 failures of v2_pp=$PP/pick_place/lora_replay_servo/videos_overlay/seed02.mp4|The model finds the right cube and moves toward it, but the search stops with the gripper 3.2 cm from the blue cube, so the scripted grasp misses. All 4 failures are of this kind (3.2-3.7 cm): precision of the last fine steps, not understanding of the scene. A simulator oracle with its answers flipped at random needs about 11 % or less error per question to reach 60 % success." \
  --video "LIBERO success: scripted oracle (top) vs 4B + LoRA + oracle data, no rules (bottom)=$OR/lora/videos_compare/task05_init00_stack.mp4|Task 5 (bowl on the ramekin), initial state 0, half speed, both halves in step. Top: a scripted oracle that reads the true bowl and plate positions from the simulator (68 of 100 evaluation episodes). Bottom: the model, which only sees the camera image, the instruction and the robot state, after 800 more fine-tuning steps on 33k decisions labelled by that oracle along noisy trajectories (initial states 10-49, never the evaluation states 0-9). No hand-written rules: it grasps the bowl, lifts it off the ramekin, carries it to the plate and opens the gripper; LIBERO counts the episode as solved at decision 26. Overall 8 of 100 episodes succeed (10 with the no-undo and break-cycle rules); before this data it was 0 of 100. This is a separate adapter (v2_oracle), not v2_pp." \
  --video "LIBERO success, task 1: scripted oracle (top) vs 4B + LoRA + oracle data (bottom)=$OR/lora/videos_compare/task01_init01_stack.mp4|Task 1 (bowl next to the ramekin), initial state 1, half speed, no rules. The model solves it in 27 decisions, faster than the oracle (38). Task 1 is its best task: 4 of 10 initial states." \
  --video "Before the oracle data: closest miss of 4B + LoRA v2=$V2/libero_loop/lora_no_undo/videos_compare/task02_init08_stack.mp4|Task 2, initial state 8, previous model with the no-undo rule (oracle on top). It grasps the bowl, lifts it 10 cm, carries it to the plate and opens the gripper, but the bowl rests 3.8 cm from the plate centre, and LIBERO only counts a bowl within 3 cm. 0 of 100 episodes succeeded with that model; this was the closest of all 500. Accuracy on single demonstration frames (93 %) does not carry over to a policy." \
  --loop "4B + LoRA + oracle data, LIBERO step by step (success)=$OR/lora/demo/task05_init00.json" \
  --loop "4B + LoRA v2, System1-Arena drawer-close (its one success)=demo/loop_lora_drawer_close/episode.json" \
  --loop "4B + LoRA v2, System1-Arena reach=demo/loop_lora_reach/episode.json" \
  --loop "4B base, System1-Arena reach=demo/loop_base_reach/episode.json" \
  --out "$OUT"
