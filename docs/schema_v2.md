# Decision record schema v2

Status: implemented on branch `diego/schema-v2` (2026-12-07). The proposal agreed by the group is in the
data workspace (`docs/schema_v2_proposal.md`); this file describes what was built and what changed
on the way.

## Why

After the December meeting the professor asked for (1) more context for the answers, (2) a format
aligned with System1-Arena (arXiv 2610.21244, data `C-Tianyu/S1-Arena`), and (3) no datasets that
carry no useful data. v2 addresses (1) and (2) with the record format below, and (3) with a
measurable rule (section 5).

## Record format

Code: `src/data/decision_v2.py` (build, `validate`, `flatten`). One JSON object per line. One record
is one decision point (one image, one state) and may hold several questions that share it.

| Field | Content |
|---|---|
| `schema_version` | `"2.0"` |
| `source`, `split`, `id` | as in v1 |
| `image` | `<prefix>:<path>` or null |
| `state` | named text fields shown to the model, in order (`task`, `gripper`, `previous_actions`, ...) |
| `state_vector` | numeric robot state or null; rendered as `Robot state: [...]` only with `include_state` |
| `questions` | `{name: {type, instructions, criteria}}`; `choice` criteria = `{option_id: description}` (2-10), `score` criteria = ordered level descriptions (2-10), `noul` criteria = null |
| `gold` | `{name: {label, dist}}`; label = option id, level index as a string, or `yes`/`no`; `dist` = optional soft target over the same keys |
| `meta` | never shown to the model (episode, step, eval_set, generating model, raw values) |

Never put model-written text in `state` (EB-* `visual_description`, `reasoning_and_reflection`,
`language_plan`): it was written by the agent that played the episode and often states the answer.

### How a record reaches the model

The loader (`src/training/data.py`) flattens each record into one example per question. The prompt
(`src/training/prompting.py`) renders the state fields as `Field name: text`, then the instructions,
then the lettered option descriptions (choice) or numbered levels (score). The answer is still one
decision token: `A`..`J` for choice, `yes`/`no` for noul, `0`..`n-1` for score; with a `dist` the
target is the soft distribution. Choice options are shuffled per example. v1 files still load.

Config keys (v2 only):
- `exclude_questions`: `"<source>/<family>"` glob patterns left out of every split. The family is
  the question name without a trailing index, with all `should_<x>` folded into `should`.
- `hide_state_fields`: `{"<source glob>": [field, ...]}` removed from the prompt.

### Example (real record, S2 Bridge, shortened)

```json
{"schema_version": "2.0", "source": "S2/bridge", "split": "train", "id": "bridge-train-00000-0-t6",
 "image": "bridge:img/bridge-train-00000-0_t006.jpg",
 "state": {"task": "Place the can to the left of the pot.", "gripper": "open",
           "previous_actions": "1. move the gripper backward\n2. no clear motion"},
 "state_vector": [0.2088, -0.0444, 0.0781, 0.0539, -0.1206, 0.6286, 1.0002],
 "questions": {
   "next_action": {"type": "choice", "instructions": "A robot arm with a parallel gripper is carrying out the task shown in the image. Each option is what the robot does during the next 0.6 seconds. Directions are from the robot's point of view: ... Which option should the robot do next to make progress on the task?",
                   "criteria": {"move_forward": "Move the gripper about 2 cm or more forward, away from the robot base.",
                                "move_left": "Move the gripper about 2 cm or more to the robot's left.",
                                "close_gripper": "Close the gripper to grasp what is between its fingers."}},
   "should_move_left": {"type": "noul", "instructions": "Should the robot move the gripper left during the next 0.6 seconds to make progress on the task? ...", "criteria": null},
   "should_close_gripper": {"type": "noul", "instructions": "Should the robot close the gripper during the next 0.6 seconds ...", "criteria": null},
   "progress": {"type": "score", "instructions": "... How far along is it in the episode that completes the task?",
                "criteria": ["Just started: less than 20 % of the episode has passed.", "...", "Almost done: more than 80 % of the episode has passed."]}},
 "gold": {"next_action": {"label": "move_left", "dist": null}, "should_move_left": {"label": "yes", "dist": null},
          "should_close_gripper": {"label": "no", "dist": null}, "progress": {"label": "0", "dist": null}},
 "meta": {"episode": "bridge-train-00000-0", "step": 6, "episode_length": 38, "window_steps": 3}}
```

(The real `next_action` criteria list all 7 legal primitives.)

## What each source contains

| Source | Converter | State fields | Questions | Train / test records |
|---|---|---|---|---|
| S1 LIBERO (demo baseline) | `convert_rlds_actions.py libero` | task, gripper, previous_actions | next_action, should_* (1 yes + 1 no), progress | 2,727 / 310 |
| S1 simulated candidates | `convert_s1_samples.py` | same (history "none" at step 0, else "not recorded") | next_action over target + every candidate verified wrong; should_*; score_<candidate> with `--score-scale-mm` | (teammate's data) |
| S2 Bridge | `convert_rlds_actions.py bridge` | task, gripper, previous_actions | next_action (all 7 legal primitives), should_*, progress | 16,024 / 2,166 |
| S2 RT-1 | `convert_rlds_actions.py rt1` | same | same | 41,414 / 4,480 |
| S3 RoboVQA | `convert_robovqa.py --holdout-goals 15` | none (the goal is in the next_step instructions) | next_step_k (4 options), task_completed_k, action_possible_k | 35,182 / 846 official + 2,551 held-out goals |
| S3 EB-Man | `convert_ebman.py` | instruction, objects (+ coordinates), coordinates note, gripper, previous_actions | next_target (all objects), should_* | 823 / 76 |
| S3 EB-ALFRED | `convert_eb_alfred.py` | instruction, skills (rules), executed_skills_with_feedback (last 15) | next_skill (10 options), skill_possible (balanced), task_completed (per episode) | 21,405 / 3,447 |
| S4 | `convert_s4.py` | goal / passage / question / sentence_1 + sentence_2 | better_solution, answer, correct_answer, similarity (6 levels, soft `dist`) | 41,888 / 11,231 |

Changes against v1 besides the format:
- **S1/S2:** every legal primitive is offered (the `DistractorSampler` pair trick is no longer
  needed); windows are no longer lost to the pair structure (+2-3 % decisions). The "no" Noul primitive is
  picked by `NoulBalancer`, so every primitive is asked about with "yes" as often as with "no"
  (in v1 the question text alone gave 67 % on RT-1).
- **RoboVQA:** `past_description`, `future_prediction` (no context, one frame) and
  `immediate_planning_with_context20` (answer repeated in the context) are dropped. Planning
  distractors are drawn in proportion to how often each text is an answer.
- **EB-ALFRED:** identical (task, history, skill) questions from the 11 models are kept once,
  "find" answers are kept with probability 0.5 (47 % -> 30 % of next_skill), skill_possible is
  balanced yes/no, and task_completed uses failed episodes too.
- **STS-B:** score with 6 described levels; the annotator mean goes into `dist`.
- **RoboVQA goal:** only some clips have a long-horizon goal, and those clips ask other noul
  questions (about the goal's next step: possible = yes, completed = no) than clips without one
  (about the clip's own task: completed = yes, or a random action: possible = no). With the goal as
  a state field, its mere presence answered action_possible 99 % and task_completed 94 % of train.
  The state is now empty for every RoboVQA record; the goal is written into the next_step
  instructions ("... working toward the goal '<goal>' ...") and kept in `meta.goal`.
- **LIBERO images:** `openvla/modified_libero_rlds` stores the simulator renders rotated by 180
  degrees, but the raw renders are only upside down, so the RLDS images were left-right mirrored
  (the robot's left showed on the image left although the camera faces the robot; checked against
  the raw HDF5 renders). `convert_rlds_actions.py libero` mirrors them back into
  `out/v2/s1/libero_demo/img`; the v1 images in `out/s1/libero_demo/img` are still mirrored.
- **EB-Man coordinates note:** only the first image of each plan shows the object numbers, so the
  note no longer says "the objects are numbered in the image".
- **S4 duplicates:** a question is its normalized text and options. Within each split only the
  first copy is kept (52 repeats in train, mostly STS-B pairs; 1 in test), all copies go when their
  labels disagree (3 PIQA records of one question), and the 13 train questions that also appear in
  test are dropped from train. Text is cleaned first (HTML entities, mojibake, whitespace), which
  also removes one PIQA pair whose solutions differ only in spacing.
- **Identical frames** (`scripts/dedupe_frames.py`, run after the converters): BridgeData V2 stores
  91 trajectories twice under different instructions, one RT-1 episode is recorded in train and
  test, RoboVQA cuts several clips that end on the same frame (49 train clips shared their frame
  with held-out-goal clips), and 8 EB-Man train records start from a test episode's scene. Train
  records whose image file is identical to a test image are dropped (16 RT-1, 49 RoboVQA, 8
  EB-Man), and episodes of one file that share a frame get one `meta.group`, so the loader keeps
  them in one of train / val / test. `validate_decisions.py` fails on identical images in two files
  or two loader splits.
- **DROID** is not converted to v2 for training (exterior camera; see the data workspace README).
- **RoboVQA held-out test:** the official val gives only 200 choice / 753 noul questions, so
  `convert_robovqa.py --holdout-goals 15` moves the train clips of ~15 % of the goal groups
  (paraphrases with >= 80 % shared content words are one group) to `decisions_test_heldout.jsonl`:
  96 goal groups, 2,565 choice questions. Its clips all have a goal, so the noul labels were skewed
  (action_possible 99 % yes, task_completed 12 % yes; a constant answer got 88 %); they are
  subsampled to 50/50 per family: 498 noul questions (action_possible 20/20, task_completed
  229/229). No held-out goal is closer than 0.79 word Jaccard to a train goal; scenes can still
  repeat (RoboVQA has no scene id).
- **Bridge label audit:** first vs last frame of 100 random episodes, judged by eye: 87 match the
  instruction, 8 cannot be judged, 2 show no visible change, 3 have a wrong instruction (reversed,
  unrelated, or about another object). `convert_rlds_actions.py --exclude-audit` drops the
  "wrong_label" and "no_change" episodes of `out/audit/bridge_label_audit.json` (6 with the one found
  by hand). Neither the first/last pixel difference nor the gripper closure separates the no-change
  episodes, so there is no automatic filter yet.
- **Bridge instruction audit, second round** (`scripts/bridge_instruction_audit.py`, 2026-12-09):
  300 more random episodes (one per frame group, none from the first audit) plus 36 hidden decoys
  whose instruction was swapped for the most similar instruction of another episode. 232 match,
  58 cannot be judged (the window ends before the object is placed, or the arm hides it), 10 are
  wrong: 4.1 % of the judged episodes (95 % CI 2.3-7.4 %). The 10 are reversed (1), annotator
  notes instead of a task (3), another object moved (1) and the opposite side or direction (5);
  `out/audit/bridge_instruction_audit/exclusions.json` drops them. 17 of 36 decoys were caught;
  13 of the 19 missed ones are paraphrases of the shown instruction ("Open fridge" / "Open low
  fridge"), and only 1 decoy that changes the task was accepted as matching, 5 were rated
  "cannot judge". A small VLM judge (Qwen3.5-0.8B, first + last frame, true instruction against 4
  others) picked the true one in 35 % of 100 episodes (chance 20 %) and is not usable as a filter.
- **Annotator notes as instructions:** the converter drops every episode whose instruction matches
  `NON_TASK_INSTRUCTION` ("Video frames not showing.", "No images are given here.", "NOT MOVING
  ANYTHING." although the robot moves): 12 Bridge episodes, 9 of them not already in an audit. Instructions read as Mac Roman
  ("counter‚Äôs") are repaired.

## Rule for dropping data, and results

A question family stays in training only if its best text-only baseline
(`scripts/check_text_shortcuts.py`: option prior, prior conditioned on the gripper and the last
history line, prior conditioned on which state fields are present, word overlap with the state and
question text) is at most **chance + 15 points** on test.

| Family | Chance | Best text-only, full state | Without `previous_actions` | Decision |
|---|---|---|---|---|
| S2 Bridge next_action | 14 % | 45 % | 25 % | keep, hide history |
| S2 RT-1 next_action | 14 % | 55 % | 28 % | keep, hide history |
| S1 LIBERO next_action | 14 % | 60 % | 29 % | keep, hide history |
| S1/S2 should | 50 % | 70-81 % | 52-59 % | keep, hide history |
| S1/S2 progress | 20 % | 42-68 % | 39-41 % (gripper field) | **exclude** |
| RoboVQA next_step | 25 % | 37 % | n/a | keep |
| RoboVQA task_completed / action_possible, goal as a state field | 50 % | 61 % / 68 % (field presence) | n/a | goal moved out of the state |
| RoboVQA task_completed / action_possible, empty state | 50 % | 52 % / 54 % | n/a | keep |
| EB-Man next_target / should | 28 % / 50 % | 40 % / 45 % | n/a | keep |
| EB-ALFRED next_skill | 10 % | 76 % | 45 % (prior only) | **exclude** |
| EB-ALFRED skill_possible | 50 % | 78 % | 77 % | **exclude** |
| EB-ALFRED task_completed | 50 % | 90 % | n/a | **exclude** |
| S4 (all) | n/a | at most chance + 7 | n/a | keep |

Reading: the action history is a strong shortcut for real-robot actions (repeating the last
primitive already answers about half of next_action), so it stays in the records but is hidden by
`configs/*_v2.yaml`. EB-ALFRED is solvable from text (System1-Arena itself uses it as a text-only
task), so it is excluded from training; its records stay available for text evaluation.

## Validation

`scripts/validate_decisions.py` checks every v2 file and writes `out/audit/validation_report.json`
in the data workspace: schema, unique ids, images, counts against `stats.json`; episodes, goals
and S4 questions shared between splits (also the loader's train/val/test); correct option text in
the visible state or instructions; S1/S2 labels against the displacement and gripper change to the
next window (100 % within the 4-decimal rounding of `state_vector`, on the ~60 % of windows whose
next window is kept), EB-Man labels against the original actions and S4 labels against the
official files (both 100 %); yes/no balance; the shortcut rule; and `load_splits` with the 4B
config. A manual look at 49 montages is in `out/audit/visual_sample_audit.json` (it found the
LIBERO mirror and the EB-Man numbers).

## Open points

1. Keep the history but break the shortcut (e.g. train with and without it, or only show history
   older than the last window)? For now it is hidden.
2. Soft `dist` for S2 (partial credit for a second motion axis) is not used yet.
3. A phase-based progress score (from gripper events) instead of the time-based one, which fails the rule.
4. EB-ALFRED end-of-episode images are not extracted (`scripts/extract_zip_images.py` in the data
   workspace); only needed if EB-ALFRED is used again.
