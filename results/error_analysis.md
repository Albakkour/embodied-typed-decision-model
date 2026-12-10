
### S1/libero next_action: accuracy 0.881 (n=310)

| gold \ predicted | move_forward | move_backward | move_left | move_right | move_up | move_down | open_gripper | close_gripper | n | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| move_forward | 94% | 0% | 0% | 0% | 0% | 4% | 2% | 0% | 50 | 94% |
| move_backward | 0% | 0% | 0% | 0% | 75% | 0% | 0% | 25% | 4 | 0% |
| move_left | 2% | 0% | 90% | 0% | 4% | 0% | 2% | 2% | 48 | 90% |
| move_right | 0% | 0% | 0% | 25% | 75% | 0% | 0% | 0% | 4 | 25% |
| move_up | 0% | 0% | 4% | 0% | 96% | 0% | 0% | 0% | 47 | 96% |
| move_down | 1% | 0% | 0% | 1% | 1% | 88% | 4% | 5% | 81 | 88% |
| open_gripper | 0% | 0% | 0% | 0% | 0% | 15% | 85% | 0% | 33 | 85% |
| close_gripper | 0% | 0% | 0% | 0% | 0% | 12% | 0% | 88% | 43 | 88% |

### S2/bridge next_action: accuracy 0.605 (n=2166)

| gold \ predicted | move_forward | move_backward | move_left | move_right | move_up | move_down | open_gripper | close_gripper | n | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| move_forward | 40% | 3% | 11% | 8% | 8% | 18% | 6% | 5% | 168 | 40% |
| move_backward | 5% | 34% | 10% | 11% | 15% | 15% | 8% | 1% | 138 | 34% |
| move_left | 7% | 3% | 61% | 3% | 7% | 13% | 5% | 1% | 301 | 61% |
| move_right | 5% | 4% | 5% | 50% | 11% | 16% | 6% | 2% | 278 | 50% |
| move_up | 3% | 1% | 7% | 2% | 75% | 5% | 4% | 2% | 405 | 75% |
| move_down | 4% | 5% | 9% | 5% | 3% | 55% | 9% | 11% | 367 | 55% |
| open_gripper | 1% | 3% | 4% | 2% | 3% | 8% | 79% | 0% | 236 | 79% |
| close_gripper | 1% | 1% | 4% | 0% | 8% | 18% | 0% | 67% | 273 | 67% |

### S2/rt1 next_action: accuracy 0.729 (n=4480)

| gold \ predicted | move_forward | move_backward | move_left | move_right | move_up | move_down | open_gripper | close_gripper | n | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| move_forward | 74% | 2% | 7% | 1% | 2% | 10% | 3% | 2% | 813 | 74% |
| move_backward | 3% | 53% | 4% | 3% | 8% | 11% | 14% | 5% | 352 | 53% |
| move_left | 14% | 2% | 68% | 1% | 1% | 12% | 1% | 2% | 565 | 68% |
| move_right | 7% | 10% | 2% | 44% | 14% | 16% | 5% | 2% | 169 | 44% |
| move_up | 6% | 9% | 2% | 4% | 72% | 3% | 2% | 2% | 458 | 72% |
| move_down | 4% | 3% | 4% | 0% | 0% | 83% | 2% | 3% | 1262 | 83% |
| open_gripper | 13% | 7% | 1% | 0% | 4% | 11% | 62% | 0% | 368 | 62% |
| close_gripper | 3% | 2% | 1% | 0% | 1% | 9% | 0% | 84% | 493 | 84% |

### Reliability (model): confidence bin -> mean confidence / accuracy (n)

0.1-0.2: 0.19/0.00 (1), 0.2-0.3: 0.27/0.30 (183), 0.3-0.4: 0.36/0.36 (692), 0.4-0.5: 0.45/0.47 (1319), 0.5-0.6: 0.55/0.55 (3167), 0.6-0.7: 0.65/0.63 (3270), 0.7-0.8: 0.75/0.75 (3509), 0.8-0.9: 0.85/0.85 (4946), 0.9-1.0: 0.97/0.97 (19256)

### Reliability (compare_calibrated): confidence bin -> mean confidence / accuracy (n)

0.1-0.2: 0.19/0.11 (54), 0.2-0.3: 0.26/0.24 (2760), 0.3-0.4: 0.35/0.34 (4696), 0.4-0.5: 0.44/0.50 (2718), 0.5-0.6: 0.56/0.54 (11732), 0.6-0.7: 0.64/0.62 (8515), 0.7-0.8: 0.75/0.91 (3137), 0.8-0.9: 0.84/0.99 (2488), 0.9-1.0: 0.91/1.00 (243)

### Reliability (compare_raw): confidence bin -> mean confidence / accuracy (n)

0.2-0.3: 0.28/0.19 (36), 0.3-0.4: 0.36/0.18 (440), 0.4-0.5: 0.46/0.29 (1278), 0.5-0.6: 0.55/0.40 (3766), 0.6-0.7: 0.65/0.43 (3920), 0.7-0.8: 0.75/0.49 (6949), 0.8-0.9: 0.85/0.52 (7888), 0.9-1.0: 0.97/0.80 (12066)

-> results/error_analysis.json
