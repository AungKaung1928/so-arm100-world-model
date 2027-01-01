# so-arm100-world-model

[![ci](https://github.com/AungKaung1928/so-arm100-world-model/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/so-arm100-world-model/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](.github/workflows/ci.yml)

A learned state-dynamics model for the [so-arm100-sim](https://github.com/AungKaung1928/so-arm100-sim) MuJoCo bench, CPU only. Learn s' = s + f(s, a), then test it: uncertainty (slice 2), planning (3), wrong physics (4, 7, 8), real SO-100 joints (5, 9, 10) and C++ inference (6).

Slice 1 result: on held-out episodes, a 2-layer MLP beats a linear model by 38 % at one step and 26 % over a 10-step open-loop rollout.

| model | 1-step RMSE (mrad) | 10-step RMSE (mrad) |
|---|---|---|
| zero (s' = s) | 19.11 | 152.09 |
| linear least squares | 2.85 | 16.37 |
| MLP 2 × 256, 3 init seeds | 1.78 ± 0.01 | 12.18 ± 0.35 |

- Task `pick_place:red`, nominal physics. Train: 40 episodes (env seed 0), test: 10 other episodes (env seed 1); 10,000 / 2,500 transitions.
- Data: scripted expert + Gaussian action noise (sd 0.3), delta actions in [-1, 1].
- State (18): arm joint positions, velocities × 0.1, and the commanded joint target (the PD servo tracks it, so the next state depends on it).
- Error is on the 6 joint positions only. The cube is not in the state yet. ± on this page is the standard deviation over the seeds, divided by N; for 3 seeds the N − 1 version is 1.22 times larger.
- 58 s wall in the first run on a laptop CPU, 4 torch threads; the rerun in `runs/slice1.json` took 196 s on a busy CPU.

Limits: one task, nominal physics, simulated data only. No real-arm data and no held-out physics yet.

**Correction (2026-12-23).** The 10-step errors of slices 5 and 9 were wrong until this date. A loop variable in `k_step_rmse` overwrote the number of joints to score, so the error for the 5 arm joints also counted the gripper, and in the sim-to-real table three joint velocities too. All of these tables are rerun with the fixed metric. The 1-step errors did not change. One conclusion did: in the two 30 fps real-data tables the MLP does not beat the linear model over 10 steps (in the 20 Hz sim-to-real table it still does). Slice 1 was not affected by the bug, but it was first run on MuJoCo 3.12.0; it is rerun on 3.13.0 like every other slice (MLP 1-step 1.84 before, 1.78 now, same conclusion).

## Slice 2: does an ensemble know when it is wrong?

Five MLPs, same split as slice 1, different init seeds. Disagreement = norm of the across-member std of the 1-step joint prediction. Numbers in `runs/slice2_ensemble.json` (`python scripts/slice2.py`, 94 s, 4 threads).

| | 1-step RMSE (mrad) | 10-step RMSE (mrad) |
|---|---|---|
| single member, 5 seeds | 1.77 ± 0.01 | 12.45 ± 0.49 |
| ensemble mean | 1.66 | 10.15 |

- Disagreement tracks error: Spearman rho 0.610 over 2,500 test transitions. Lowest disagreement decile: mean error 1.44 mrad; highest: 6.31 mrad.
- Unseen tasks raise it: median disagreement 1.06 mrad in distribution, 2.97 on `push:red`, 2.60 on `reach:red`; 77 % and 59 % of their transitions sit above the in-distribution 90th percentile.

![Error vs ensemble disagreement by decile, and disagreement on unseen tasks](docs/slice2_disagreement.png)

Limit: disagreement is about 0.3-0.6x the actual error, so it ranks errors but does not size them. One data split, nominal physics.

## Slice 3: plan with the learned model (CEM-MPC)

Goal: the scripted expert's first waypoint (pregrasp over the red cube) as a joint target, 40 control steps, success = end effector within 2 cm. CEM over 8 steps (64 samples, 8 elites, 3 iterations) on the slice-2 ensemble mean or on the linear model, replanned every step. 20 test episodes (env seeds 2000-2019), 3 planner seeds. The waypoint comes from the cube's true position, and the planner reads the exact joint state, without noise. Numbers in `runs/slice3_mpc.json` (`python scripts/slice3.py`, 111 s, 4 threads).

| controller | success | median end-effector error | worst | planning time |
|---|---|---|---|---|
| scripted joint slew (expert's own move) | 20/20 | 1.9 mm | 3.4 mm | - |
| CEM-MPC, 5-MLP ensemble | 59/60 | 3.8 mm | 26.5 mm | 20.7 ms/step |
| CEM-MPC, linear model | 57/60 | 3.4 mm | 21.5 mm | 0.8 ms/step |

- The planner works on both models, but the learned ensemble gives no clear gain over the linear model here (59/60 vs 57/60, n = 60 each), at 27x the planning time. (Correction, 2026-12-24: this said 26x, the ratio of the two rounded table values; the unrounded times in `runs/slice3_mpc.json` give 26.8.)
- The scripted slew is better than both. This goal is a free-space reach without contact, where the dynamics are close to linear.

Limit: one goal type, no contact, no cube in the state. Timing on a laptop CPU, 4 torch threads, no other job running.

## Slice 4: wrong physics (joint friction x0.5, x2)

Models trained on nominal physics (as above), tested on 10 episodes (env seed 1) and closed loop (slice-3 setup) with the arm's joint friction (`dof_frictionloss`) scaled. Numbers in `runs/slice4_friction.json` (`python scripts/slice4.py`, 300 s, 4 threads).

| friction | 1-step RMSE ensemble / linear (mrad) | median 1-step error (mrad) | median disagreement (mrad) | success slew / ens-MPC / lin-MPC |
|---|---|---|---|---|
| x0.5 | 1.80 / 3.11 | 1.87 | 1.11 | 20/20 / 58/60 / 57/60 |
| x1 | 1.66 / 2.85 | 1.82 | 1.06 | 20/20 / 58/60 / 57/60 |
| x2 | 1.81 / 2.80 | 2.73 | 1.03 | 20/20 / 58/60 / 58/60 |

- Double friction raises the median 1-step error by 50 % (1.82 to 2.73 mrad), but the ensemble disagreement does not rise (1.06 to 1.03). The ensemble does not flag this physics shift, unlike the unseen tasks in slice 2 (2.60-2.97). All five members learned the same nominal friction, so they are wrong in the same way.
- Closed loop is unchanged at all three settings: MPC replans from the measured state every step, and the reach goal tolerates the extra error.
- The x1 row repeats slice 3's settings: 58/60 here vs 59/60 there for the ensemble MPC. The models are the same; the planner's random numbers are not: slice 3 draws one stream per planner seed across the 20 episodes, slice 4 restarts the stream in every episode. (Traced 2026-12-28; until then this said "not traced".)

Limit: one physics parameter, one goal, simulated arm. Members trained on different friction: slice 7 (they do not flag it either). A residual-based detector: slice 8.

## Slice 5: the same models on real SO-100 joints

Data: the public LeRobot dataset `lerobot/svla_so100_stacking` (one parquet file, joint state + action only, no images): 22,900 transitions in 55 episodes, 30 fps, joints in degrees. Split by episode (12 test episodes, a different split per seed, 3 seeds). Error on the 5 arm joints; the gripper is left out because its scale differs. Numbers in `runs/slice5_real.json` (`python scripts/slice5.py --parquet <file>`, 15 s, 2 threads).

| model | 1-step RMSE (deg) | 10-step RMSE (deg) |
|---|---|---|
| zero (s' = s) | 0.620 ± 0.025 | 5.906 ± 0.247 |
| linear | 0.191 ± 0.015 | 0.647 ± 0.019 |
| MLP | 0.172 ± 0.008 | 0.700 ± 0.031 |

- The sim ranking does not carry over: the MLP is 10 % below linear at 1 step, but 8 % above it at 10 steps (0.700 vs 0.647 deg). Linear is lower in 2 of 3 seeds, so on this dataset neither model is a clear winner at 10 steps.
- The units differ from slices 1-4 (degrees at 30 fps here, radians at 20 Hz in sim), so the numbers are not compared across the two.

### Sim-trained models on the real joints

`so_arm100_wm/real.py` maps the real log into the sim model's format: degrees to radians with one zero offset per joint, 30 fps resampled to 20 Hz, absolute targets turned into delta actions (2.7 % of real action entries exceed the sim's 1 rad/s limit and are clipped), gripper columns held at the sim mean. `tests/test_real_map.py` checks units, timing and that state target + action gives the next target. Same 12 real test episodes per seed as above, error on the 5 arm joints at 20 Hz. Numbers in `runs/slice5_transfer_rest.json` and `runs/slice5_transfer_middle.json` (`python scripts/slice5_transfer.py --parquet <file> --offsets rest`, 1 thread, 77 to 94 s), and `runs/slice5_transfer.json` for the fitted offsets.

**Correction (2026-12-31): a conclusion is reversed.** Until this date this section said that the sim-trained MLP is worse than predicting no motion at 10 steps (13.19 vs 8.70 deg) and that the best model in sim is the worst on the real arm. The joint zero offsets caused that: they had been fitted by tracking error only, and the videos of the recordings contradict them ([so-arm100-sim](https://github.com/AungKaung1928/so-arm100-sim), docs/DETAILS.md, correction 2026-12-31). Two candidate sets were then compared with the videos; neither passed the 15 px limit set before that check, so both are reported. With either of them the sim-trained MLP is 62 % or 64 % below no motion (3.30 and 3.14 vs 8.70 deg), in all 3 seeds. `rest` takes the start pose of the recordings as the folded rest pose, `middle` takes degree zero as the middle of each joint range. Which of the two is right is open.

| model | fitted offsets, 1-step / 10-step (contradicted) | `rest` offsets, 1-step / 10-step | `middle` offsets, 1-step / 10-step |
|---|---|---|---|
| zero (s' = s) | 0.931 ± 0.005 / 8.699 ± 0.031 | 0.931 ± 0.005 / 8.699 ± 0.031 | 0.931 ± 0.005 / 8.699 ± 0.031 |
| sim-trained linear | 0.327 ± 0.004 / 5.904 ± 0.073 | 0.186 ± 0.004 / 2.204 ± 0.046 | 0.184 ± 0.003 / 2.159 ± 0.043 |
| sim-trained MLP | 0.771 ± 0.095 / 13.190 ± 2.825 | 0.231 ± 0.010 / 3.297 ± 0.214 | 0.223 ± 0.005 / 3.141 ± 0.125 |
| real-trained linear | 0.152 ± 0.003 / 1.389 ± 0.018 | 0.152 ± 0.003 / 1.389 ± 0.018 | 0.152 ± 0.003 / 1.389 ± 0.018 |
| real-trained MLP | 0.146 ± 0.004 / 1.013 ± 0.069 | 0.146 ± 0.004 / 1.013 ± 0.069 | 0.146 ± 0.004 / 1.013 ± 0.069 |

**Correction (2026-12-27).** Until this date the 1-step errors in this table were too low: 0.096 deg for the real-trained linear model and 0.095 for the MLP. The joint velocity in the state was a central difference, so it held the next position, the value the model has to predict. It is now a backward difference that uses past samples only, and the table is rerun. The sim-trained models moved less at 1 step (0.306 to 0.327 and 0.758 to 0.771, fitted offsets), every 10-step error moved by less than 0.03 deg, and no conclusion changed. No other table uses this velocity.

- Both sim-trained models transfer in part. At 10 steps the MLP is at 3.3x and 3.1x the error of the real-trained MLP (`rest`, `middle`).
- The sim ranking does not carry over: the sim-trained linear model is better than the sim-trained MLP with both sets, in all 3 seeds (2.20 and 2.16 deg).
- Trained on real data in this format (20 Hz, joint velocities and the commanded target in the state), the MLP is 27 % below linear at 10 steps in all 3 seeds, unlike in the 30 fps table above, whose state has joint positions only. Which of the differences matters was not tested.
- Coverage: 25 % (`rest`) and 28 % (`middle`) of the real rows have all 5 arm joints inside the sim training range (1st-99th percentile of the scripted episodes). With the fitted offsets it was 0 %.
- Coverage is not the whole gap: over 10-step windows that stay inside that range, the sim-trained MLP is still at 2.19 to 2.96 deg, 2.6 to 3.2 times the real-trained MLP on the same windows (2 offset sets x 3 seeds). "Inside" looks at joint positions only, not at velocities or commands. What causes the rest is not shown.
- Not tested: the sign of the shoulder pan joint, which is probably opposite to the one used here (so-arm100-sim, same correction).

### Coverage or physics? A MuJoCo twin of the real episodes

`scripts/slice5_twin.py` replays every real episode's commands in MuJoCo (so-arm100-sim `real_replay`, servo parameters fitted on real SO-100 data), so the sim states cover the real range. Models trained on the twin episodes, tested on the same real test episodes as the first slice-5 table (deg, 30 fps). Numbers in `runs/slice5_twin.json` (19 s, 2 threads).

| trained on | 1-step RMSE (deg) | 10-step RMSE (deg) |
|---|---|---|
| MuJoCo twin, linear | 0.254 ± 0.017 | 0.851 ± 0.031 |
| MuJoCo twin, MLP | 0.202 ± 0.014 | 0.770 ± 0.010 |

- With the real state range covered, the sim-trained MLP is 10 % above the real-trained one at 10 steps (0.770 vs 0.700 deg).
- **Correction (2026-12-31):** the sentence "Most of the sim-to-real failure above was coverage, not physics" is withdrawn. The failure came from the contradicted offsets, and inside the covered range a gap stays (see above). The twin itself hardly depends on the offsets: with the `rest` and `middle` sets the twin MLP is at 0.757 and 0.759 deg, the twin linear model at 0.950 and 0.934 (`--offsets`, `runs/slice5_twin_rest.json`, `runs/slice5_twin_middle.json`; servo values unchanged).
- **Servo refit (2026-12-31):** with the `middle` offsets, their own servo fit and the corrected joint signs (so-arm100-sim `runs/zero_offsets_fit.json`), the twin is closer to the real arm: 0.58 deg RMSE instead of 0.89. The models trained on it stay above the real-trained ones at 10 steps: MLP 0.758 vs 0.700 deg, linear 0.696 vs 0.647. The servo was fitted on episodes 0-9, so the RMSE is partly in-sample (`--fit`, `runs/slice5_twin_middle_servo.json`).
- The fitted sim still differs from the real arm: twin and real states differ by 0.80 deg RMSE over whole episodes, and the 1-step error is 18 % higher than real-trained.

Limit: one real dataset, one task. The table uses the fitted offsets.

Limit, added 2026-12-27: the zero offsets were fitted on episodes 0-9 of each dataset, the servo parameters on episodes 0-9 of the pick-place one, and 1 to 4 of the 12 test episodes per seed are among them. Scored only on the test episodes the fit never saw, the twin-trained and the real-trained MLP are at 0.734 vs 0.657 deg on stacking (12 % above) and 0.690 vs 0.571 deg on pick-place (21 % above) at 10 steps, so the gap does not come from those episodes (`scripts/slice5_twin_fit_overlap.py`, `runs/slice5_twin_fit_overlap.json`). With the `rest` and `middle` offsets the twin-trained MLP is at 0.715 and 0.721 deg on stacking and 0.682 and 0.661 on pick-place, still above the real-trained one (2026-12-31).

### Second dataset: `svla_so100_pickplace`

Same scripts on `lerobot/svla_so100_pickplace` (19,581 transitions, 50 episodes), twin with the offsets fitted on this dataset (`--offsets -17.622 -39.892 36.525 -54.88 -89.912`, so-arm100-sim `runs/real2sim_fit.json`). Tested on real episodes. Numbers in `runs/slice5_real_pickplace.json`, `runs/slice5_twin_pickplace.json`.

| trained on | 1-step RMSE (deg) | 10-step RMSE (deg) |
|---|---|---|
| real, zero (s' = s) | 0.692 ± 0.013 | 6.448 ± 0.112 |
| real, linear | 0.166 ± 0.003 | 0.415 ± 0.010 |
| real, MLP | 0.173 ± 0.005 | 0.553 ± 0.042 |
| MuJoCo twin, linear | 0.198 ± 0.003 | 0.531 ± 0.007 |
| MuJoCo twin, MLP | 0.207 ± 0.003 | 0.666 ± 0.021 |

- The twin-trained MLP is 20 % above the real-trained one at 10 steps, a larger gap than on stacking.
- The linear model is the better one here. At 1 step it is slightly better than the MLP here (0.166 vs 0.173 deg); at 10 steps the MLP is 33 % above it (0.553 vs 0.415 deg), in all 3 seeds. The twin-trained models rank the same way.
- With the `rest` and `middle` offsets (added 2026-12-31) the twin MLP is at 0.657 and 0.637 deg at 10 steps, the twin linear model at 0.601 and 0.587: same ranking, still above the real-trained models (`runs/slice5_twin_pickplace_rest.json`, `runs/slice5_twin_pickplace_middle.json`).
- With the `middle` servo refit and signs as well (2026-12-31): 0.44 deg RMSE instead of 0.55, twin MLP 0.608 and twin linear 0.482 deg at 10 steps, still above the real-trained models (`runs/slice5_twin_pickplace_middle_servo.json`).
- Twin and real states differ by 0.49 deg RMSE, lower than on stacking, but the servo parameters were fitted on 10 of these episodes, so this number is partly in-sample.

## Slice 6: the real-data model in C++ (ONNX Runtime)

`scripts/slice6_export.py` retrains the slice-5 MLP (stacking, split seed 0) and exports it to `runs/wm_real_mlp.onnx` with normalisation and the residual folded in, float32: inputs s, a (SO-100 degrees), output s'. 70,662 parameters, 284 kB. `cpp/wm_infer.cpp` loads it with the ONNX Runtime 1.30.0 C++ API, runs 1,000 real test rows one per call on one pinned core, and exits 1 if any output differs from the PyTorch float64 prediction by 1e-3 deg or more (a corrupted reference row exits 1; until 2026-12-28 a NaN output passed the check, now it exits 1 too, and the result below is unchanged). Numbers in `runs/slice6_cpp.json` (`ORT_DIR=... scripts/slice6_cpp.sh`, 3 runs).

| check | result |
|---|---|
| max abs difference C++ float32 vs PyTorch float64 | 7.63e-06 deg |
| latency per call, p50 (3 runs) | 8.0-8.2 µs |
| latency per call, p99 (3 runs) | 24.8-97.9 µs |

- p99 moved 4x between runs: measured on a laptop (Intel(R) Core(TM) Ultra 5 225H) on battery with other jobs running. Only the p50 is stable.
- A model this small costs microseconds, so a 30 Hz control loop could roll it out many steps per tick. Not measured on a Jetson.
- Build note: the prebuilt ORT release here needs a newer libstdc++ than the system has; `cpp/CMakeLists.txt` takes `ORT_LIB` to link the same-version library from the pip wheel instead.

## Slice 7: members trained on different friction

Slice 4's ensemble missed a friction shift because all members saw the same physics. Here ensemble B's five members each train on 40 episodes at their own friction factor (x0.5, x0.75, x1, x1.25, x1.5); ensemble A is five members on x1, as before. Test: 10 episodes (env seed 1) at x0.5, x1, x2, x4; x2 and x4 lie outside B's range. 30 epochs per member (60 in slices 2-4: run on battery, 2 threads). Numbers in `runs/slice7_dr_ensemble.json` (`python scripts/slice7.py --epochs 30`, 257 s).

| friction | 1-step RMSE A / B (mrad) | median error A / B (mrad) | median disagreement A / B (mrad) | Spearman disagreement vs error A / B |
|---|---|---|---|---|
| x0.5 | 1.97 / 1.94 | 1.97 / 1.88 | 1.05 / 1.23 | 0.62 / 0.60 |
| x1 | 1.81 / 1.79 | 1.91 / 1.83 | 1.03 / 1.22 | 0.59 / 0.53 |
| x2 | 1.93 / 1.91 | 2.82 / 2.78 | 0.97 / 1.17 | 0.34 / 0.29 |
| x4 | 2.64 / 2.63 | 5.22 / 5.19 | 1.02 / 1.20 | 0.02 / 0.05 |

- B's disagreement is higher everywhere (1.22 vs 1.03 mrad at x1) but does not rise with the shift: at x4 the median error is 2.8x its x1 value while the disagreement stays at 1.20. Friction-diverse members do not detect a friction shift either.
- At x4 disagreement no longer ranks error at all (Spearman 0.02 / 0.05).
- Likely reason, not measured here: disagreement is a function of (state, action) only, so it can flag a shift only if the visited states move, and the members' spread looks the same at every test friction. The prediction residual (predicted vs measured next state) does rise with the shift (the median error column). Using it as an online detector is not built yet.

## Slice 8: detect the shift from the residual

Slice 7's ensembles never flagged the friction change, but their prediction error did rise with it. Here one nominal MLP (40 episodes at x1, 30 epochs) is the detector: residual = |predicted - measured| next joint positions. Thresholds come from 10 nominal calibration episodes (env seed 1); alarms are counted on 10 fresh episodes (env seed 2) per friction. Numbers in `runs/slice8_residual_detector.json` (`python scripts/slice8.py`, 94 s, 2 threads).

| friction | windows over threshold (10-step mean, 95th pct = 8.57 mrad) | median window score (mrad) | episodes flagged (episode median > 2.56 mrad) |
|---|---|---|---|
| x0.5 | 5.3 % | 2.26 | 1/10 |
| x1 | 6.7 % | 2.22 | 1/10 |
| x2 | 5.4 % | 3.00 | 10/10 |
| x4 | 6.3 % | 5.29 | 10/10 |

- The 10-step window mean fails: its threshold is set by the heavy tail of nominal errors, so the alarm rate stays at 5-7 % at every friction even though the median score more than doubles at x4.
- The episode median works for higher friction: 10/10 episodes flagged at x2 and x4, 1/10 false alarm at x1. Lower friction (x0.5) is not detected (1/10): its error barely moves.
- Decision speed: on the first 25 / 50 / 100 steps only (thresholds from the calibration episodes' same prefix: 5.31 / 5.57 / 4.82 mrad), x2 is flagged in 0 / 0 / 0 of 10 episodes and x4 in 5 / 5 / 7, with 0 false alarms. Early steps have about twice the nominal residual of the full episode, so x2 needs the whole episode.
- Sequential test (CUSUM on residuals clipped at the nominal 90th percentile, drift = nominal median, threshold = largest value on any calibration episode): x4 flagged in 10/10 episodes after 94-132 steps (median 114, 5.7 s), x2 in 6/10 after 134-242 steps, 0 false alarms at x1. Faster than waiting for the episode for large shifts, weaker than the episode median for x2.
- Limit: the episode-median test needs a whole episode (250 steps, 12.5 s at 20 Hz) per decision, 10 episodes per cell, one parameter, simulated arm.

### On real data

`scripts/slice8_real.py`: the slice-5 MLP trained on real stacking episodes, the episode-median test, threshold = largest median of 6 held-out stacking episodes (0.387 deg). Numbers in `runs/slice8_real.json` (about 1 min, 2 threads).

- Other 6 held-out stacking episodes: 0 flagged (median residual 0.29 deg).
- `svla_so100_pickplace` episodes (same arm type, another calibration and task): 49/50 flagged (median residual 0.46 deg).
- Limit: the test says "not the data the model knows", not why: calibration, task and operator all change at once here. 6 calibration episodes.

## Slice 9: how much real data does the sim model save?

`scripts/slice9_finetune.py`: the MuJoCo-twin MLP (slice 5c), then N real stacking episodes. (a) MLP from scratch on the N episodes, (b) the twin MLP fine-tuned on the same N (all weights, its normalisation kept). Both get 3,000 gradient steps. Test: the 12 real held-out episodes, 3 seeds. Numbers in `runs/slice9_finetune.json` (194 s, 2 threads).

| real episodes N | 10-step RMSE from scratch (deg) | 10-step RMSE twin + fine-tune (deg) |
|---|---|---|
| 0 (twin only, from the commands of all 43 training episodes) | - | 0.770 ± 0.010 |
| 2 | 6.501 ± 1.638 | 3.208 ± 0.676 |
| 5 | 1.515 ± 0.342 | 1.294 ± 0.248 |
| 10 | 0.993 ± 0.138 | 0.985 ± 0.108 |
| 43 | 0.673 ± 0.023 | 0.613 ± 0.021 |

**Correction (2026-12-31): a conclusion is withdrawn.** This section said that the twin model with no real data (0.770) beats a model trained from scratch on 10 real episodes (0.993). The twin is not without real data: it needs the recorded commands, the first state and the gripper readings of the real episodes it replays, here all 43 training episodes, and its offsets and servo values were fitted on real episodes too. The fair comparison gives both the same N episodes (`scripts/slice9_same_episodes.py`, 3,000 gradient steps each, 10-step RMSE in deg, `runs/slice9_same_episodes_*.json`):

| real episodes N | from scratch on the real states | twin of the same N, fitted offsets | twin, `rest` | twin, `middle` |
|---|---|---|---|---|
| 2 | 6.501 ± 1.638 | 7.890 ± 0.754 | 7.958 ± 0.696 | 7.856 ± 0.724 |
| 5 | 1.515 ± 0.342 | 1.201 ± 0.228 | 1.206 ± 0.232 | 1.199 ± 0.225 |
| 10 | 0.993 ± 0.138 | 0.994 ± 0.106 | 0.983 ± 0.103 | 0.986 ± 0.106 |
| 43 | 0.673 ± 0.023 | 0.738 ± 0.016 | 0.748 ± 0.015 | 0.740 ± 0.017 |

- With the same episodes the twin gives no steady gain, and this does not depend on the offset set: worse at N = 2 and at N = 43 (all 3 seeds), better at N = 5 (all 3 seeds), level at N = 10 (better in 1 of 3 seeds).
- What the first row of the table above does show: commands, first states and gripper readings of 43 episodes, replayed in the simulator, train a better model than full recordings of 10 episodes.
- Fine-tuning on 2, 5 or 10 episodes makes it worse than not fine-tuning: 3,000 steps on a few episodes overfit them. With a 10x smaller fine-tune learning rate (1e-4, `--ft-lr 1e-4`, `runs/slice9_finetune_lr1e-4.json`) the damage shrinks (1.542 / 0.954 / 0.758 for N = 2 / 5 / 10) but only ties the twin alone at N = 10 (0.758 vs 0.770, inside the seed spread) and stays worse at N = 2 and 5, and at N = 43 it is worse (0.665). Fine-tuning only the output layer (`--last-only`, `runs/slice9_finetune_last_layer.json`, lr 1e-3): 1.440 / 0.874 / 0.746 for N = 2 / 5 / 10, so still worse than the twin alone at 2 and 5 and level with it at 10 (± 0.031 across seeds); 0.666 at N = 43. With 300 instead of 3,000 steps (`--steps 300`, `runs/slice9_finetune_300steps.json`): 1.382 / 0.917 / 0.767 for N = 2 / 5 / 10. None of the three variants beats the twin alone by more than the seed spread with 10 or fewer real episodes.
- With all 43 training episodes fine-tuning is best: 0.613 vs 0.673 from scratch (9 % lower). From scratch on 43 episodes is below slice 5's 0.700 because it gets more gradient steps than slice 5's 30 epochs.
- Compared with slice 5's linear model on the same 43 episodes (0.647), the MLP from scratch is worse and the fine-tuned one is 5 % better, in 2 of 3 seeds.

## Slice 10: why the MLP loses over 10 steps on real joints

In slice 5 the MLP beats linear at one step and loses over a 10-step rollout on real data. Two possible causes, tested 2 x 2 on slice 5's episode splits (`scripts/slice10_rollout.py`, 3 seeds, 30 epochs, error on the 5 arm joints):

- the state has joint positions only (no velocity): add the previous positions to the state ("+ previous");
- the MLP is trained on one step and then fed its own predictions: train it on its own 10-step rollout (`RolloutMLP`).

`lerobot/svla_so100_stacking` (22,845 rows, 726 s; `runs/slice10_rollout.json`):

| model | 1-step RMSE (deg) | 10-step RMSE (deg) | 1-step, + previous | 10-step, + previous |
|---|---|---|---|---|
| linear | 0.189 ± 0.011 | 0.646 ± 0.019 | 0.114 ± 0.003 | 0.731 ± 0.021 |
| MLP, 1-step loss (slice 5) | 0.171 ± 0.006 | 0.710 ± 0.029 | 0.150 ± 0.005 | 0.761 ± 0.020 |
| MLP, 10-step rollout loss | 0.171 ± 0.007 | 0.578 ± 0.013 | 0.150 ± 0.006 | 0.598 ± 0.011 |

`lerobot/svla_so100_pickplace` (19,531 rows, 610 s; `runs/slice10_rollout_pickplace.json`):

| model | 1-step RMSE (deg) | 10-step RMSE (deg) | 1-step, + previous | 10-step, + previous |
|---|---|---|---|---|
| linear | 0.166 ± 0.002 | 0.416 ± 0.010 | 0.132 ± 0.001 | 0.403 ± 0.013 |
| MLP, 1-step loss (slice 5) | 0.171 ± 0.004 | 0.539 ± 0.027 | 0.154 ± 0.003 | 0.657 ± 0.025 |
| MLP, 10-step rollout loss | 0.166 ± 0.003 | 0.402 ± 0.013 | 0.149 ± 0.002 | 0.459 ± 0.013 |

- The loss is the cause. Trained on its own rollout, the MLP's 10-step error is 19 % below the 1-step-loss MLP and 11 % below linear (0.578 vs 0.710 and 0.646 deg, below linear in 3 of 3 seeds) on stacking, and 25 % below the 1-step-loss MLP and 3 % below linear (0.402 vs 0.539 and 0.416 deg, below linear in 3 of 3 seeds) on pick-place. Its 1-step error does not get worse.
- On pick-place the gain over linear is the size of the seed spread, so there the rollout MLP ties the linear model; on stacking it is clearly lower.
- The missing velocity is not the cause. Previous positions lower the 1-step error of every model, but at 10 steps they make 5 of the 6 cases worse; the one gain (linear on pick-place) is inside the seed spread. Stacking: linear 0.189 to 0.114 deg at 1 step, 0.646 to 0.731 at 10 steps; rollout MLP 0.578 to 0.598 at 10 steps. Pick-place: linear 0.166 to 0.132 deg at 1 step, 0.416 to 0.403 at 10 steps; rollout MLP 0.402 to 0.459 at 10 steps.
- Cost: every training step runs the network 10 times.

### Longer rollouts

The same models (10-step loss, positions-only state) scored over 30 and 60 steps, 1 and 2 s at 30 fps (`--eval-k 10 30 60`, `runs/slice10_horizon.json`, `runs/slice10_horizon_pickplace.json`; the 10-step column repeats the tables above). Mean of 3 seeds, deg:

| dataset | model | 10-step | 30-step | 60-step |
|---|---|---|---|---|
| stacking | linear | 0.646 | 0.724 | 0.742 |
| stacking | MLP, 1-step loss (slice 5) | 0.710 | 1.102 | 1.369 |
| stacking | MLP, 10-step rollout loss | 0.578 | 0.657 | 0.675 |
| pick-place | linear | 0.416 | 0.446 | 0.457 |
| pick-place | MLP, 1-step loss (slice 5) | 0.539 | 0.719 | 0.800 |
| pick-place | MLP, 10-step rollout loss | 0.402 | 0.429 | 0.440 |

- The gain holds past the rollout length of the loss: stacking: 9 % below linear at 60 steps (3 of 3 seeds), 1-step-loss MLP at 1.8x linear; pick-place: 4 % below linear at 60 steps (3 of 3 seeds), 1-step-loss MLP at 1.7x linear.
- The 1-step-loss MLP keeps drifting, while the linear and the rollout-loss model flatten after 30 steps.
- With the previous positions in the state the rollout-loss MLP falls behind linear at 30 and 60 steps on both datasets (numbers in the run files).

Where it ran: a Kaggle CPU notebook (`scripts/kaggle_slice10.py`, Intel Xeon 2.20 GHz, 4 threads, torch 2.11.0, no GPU), because one dataset takes an estimated 28 CPU-minutes on the laptop (4.6 s per rollout epoch measured there). The script checks the SHA-256 of both dataset files against the files the other slices used.

Limit: one rollout length of the loss (10 steps); other lengths are not trained. 3 seeds, two datasets of one arm type. The rows are slice 5's minus the first row of each episode (it has no previous row), so the linear and 1-step-loss numbers differ from slice 5's in the third decimal.

## Slice 11: does predicting the future help a small policy?

The policy of [so-arm100-il](https://github.com/AungKaung1928/so-arm100-il) maps one image and the joint state to the next 20 actions. Here the same network must also predict, during training only, what the camera (12 x 16 cells) or the joints will show 20 steps later. Task `lift:red`, 200 demonstrations, 16 training seeds per version, 100 episodes per run on scenes outside the demonstrations. The [plan and the decision rule](docs/slice11_plan.md) were written before the first run.

| training loss | success, mean of 16 runs | lowest to highest run | runs below 0.25 | minus action loss only (95 % interval) |
|---|---|---|---|---|
| action loss only | 0.46 | 0.07 to 0.88 | 7 of 16 |  |
| + future coarse image | 0.54 | 0.08 to 0.83 | 5 of 16 | +0.08 (-0.01 to 0.20) |
| + future joint state | 0.50 | 0.06 to 0.78 | 5 of 16 | +0.05 (-0.02 to 0.13) |

**By the rule: no difference shown.** The interval of the main comparison (future image) contains 0. That does not prove there is no effect: with this spread between seeds, a gain below about 0.2 can be missed.

Two of the 16 pairs carry the +0.08: seeds 5 and 11 gain 0.62 and 0.68, the other 14 average 0.00. The extra head did learn: its validation error on the future image is 0.31 against 0.80 untrained, while the action error stays at 0.15 against 0.15.

The larger effect here is the training seed: every run ends either between 0.06 and 0.21 or between 0.44 and 0.88. With 3 seeds per version, such a comparison could easily show a gain or a loss by chance.

All 48 runs ran on Kaggle CPU machines (Intel Xeon 2.20 GHz, 4 cores), four notebooks of 6 to 6.5 h side by side. One task, one simulator, one loss weight, no real arm.

## Run

Python 3.12+ (the slice 11 package needs it), CPU only. Ubuntu 22.04 has 3.10 as `python3`: use `python3.12` in the venv line there.

```bash
git clone https://github.com/AungKaung1928/so-arm100-world-model
cd so-arm100-world-model
python3 -m venv .venv && . .venv/bin/activate                                       # first time only
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt   # first time only
pip install --no-deps "so-arm100-il @ git+https://github.com/AungKaung1928/so-arm100-il@8860709"   # slice 11
python -m pytest -q tests       # 85 passed; run it before the scripts below
python scripts/slice1.py        # about 1 min, writes runs/slice1.json
python scripts/slice2.py        # about 1.5 min, writes runs/slice2_ensemble.json
python scripts/plot_slice2.py   # writes docs/slice2_disagreement.png
python scripts/slice3.py        # about 2 min, writes runs/slice3_mpc.json
python scripts/slice4.py        # about 5 min, writes runs/slice4_friction.json
python scripts/slice7.py --epochs 30   # about 4 min, writes runs/slice7_dr_ensemble.json
python scripts/slice8.py        # about 1.5 min, writes runs/slice8_residual_detector.json
python scripts/slice8_real.py --stacking svla_so100_stacking.parquet --pickplace svla_so100_pickplace.parquet
python scripts/slice9_finetune.py --parquet svla_so100_stacking.parquet   # 10 to 25 min: 609 s with 2 threads on a busy laptop, 1523 s in the tracked run
for o in fitted rest middle; do python scripts/slice9_same_episodes.py --parquet svla_so100_stacking.parquet --offsets $o; done   # about 9 min
python scripts/slice10_rollout.py --parquet svla_so100_stacking.parquet --eval-k 10 30 60 --out runs/slice10_horizon.json   # an estimated 28 CPU-minutes; ran on Kaggle (scripts/kaggle_slice10.py)
python scripts/slice5.py --parquet svla_so100_stacking.parquet   # 15 s, needs the dataset file
python scripts/slice5_transfer.py --parquet svla_so100_stacking.parquet   # 76 s
for o in rest middle; do python scripts/slice5_transfer.py --parquet svla_so100_stacking.parquet --threads 1 --offsets $o --out runs/slice5_transfer_$o.json; done   # about 3 min
python scripts/slice5_twin.py --parquet svla_so100_stacking.parquet       # 19 s
python scripts/slice5_twin_fit_overlap.py --stacking svla_so100_stacking.parquet --pickplace svla_so100_pickplace.parquet   # about 3 min on a busy CPU
python scripts/slice6_export.py --parquet svla_so100_stacking.parquet   # writes runs/wm_real_mlp.onnx
python scripts/slice11.py merge --out <run files>   # table from the 48 runs; training them: kaggle/make_slice11.py
ORT_DIR=<onnxruntime 1.30.0> scripts/slice6_cpp.sh                      # C++ check, writes runs/slice6_cpp.json
```

The slice scripts overwrite tracked files in `runs/` and `docs/`. A rerun repeats every result number; the timing fields (`wall_s`, `ms_per_step`) change with the machine, and two README tests then fail because they compare the text with those files. `git checkout runs docs` restores the tracked files (it drops every uncommitted change there).

The commands with a `.parquet` file need two files of real SO-100 joints (LeRobot, Apache-2.0, 1 MB together). Download them into the repo folder first:

```bash
curl -fL -o svla_so100_stacking.parquet https://huggingface.co/datasets/lerobot/svla_so100_stacking/resolve/933bcc61148b1b560d1a13753b47eac54a085561/data/chunk-000/file-000.parquet
curl -fL -o svla_so100_pickplace.parquet https://huggingface.co/datasets/lerobot/svla_so100_pickplace/resolve/728583b5eaf9e739a7f119e2def466fa1d552402/data/chunk-000/file-000.parquet
echo "d0e5798df848e8b1eeaddf87054cff2e44a7afa7775a6d4d6dc9a41ba474ed6a  svla_so100_stacking.parquet
e74b2786f24bc5bb8d9e6b82f5f16cc4ae921fcaf42cabdcb9bf939ca78767e1  svla_so100_pickplace.parquet" | sha256sum -c
```

## Next slices

1. ~~dynamics MLP vs linear, 1-step and 10-step error~~
2. ~~ensemble of 5, disagreement as uncertainty~~
3. ~~CEM-MPC on the learned model vs the scripted expert~~
4. ~~held-out physics (joint friction), error and disagreement under a wrong model~~
5. ~~1-step joint error on public real SO-100 LeRobot episodes~~
6. ~~ONNX export and a C++ inference check~~
7. ~~ensemble members trained on different friction~~
8. ~~shift detection from the prediction residual~~
9. ~~sim pretraining vs real data size~~
10. ~~rollout loss and a velocity state on real joints~~
11. ~~a policy that must also predict the future image or joint state~~

## License

MIT
