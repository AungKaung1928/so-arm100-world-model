# Slice 11 plan: does predicting the future help a small policy?

Written on 2026-12-27, before the policy code and before any training. Status: **run on 2026-12-28**, all 48 runs; result: no difference shown ([README](../README.md), `runs/slice11.json`). Nothing below was changed after the first run except this line and the first words under Cost.

## Question

`ACTLite` from [so-arm100-il](https://github.com/AungKaung1928/so-arm100-il) maps one camera image and the joint state to
the next 20 actions. If the same network must also predict what it will see after those 20 steps, does it lift the cube
more often? This is a small policy with a future-prediction loss. It is not a world action model: nothing is generated
or planned with at run time, and the extra outputs are thrown away after training.

## What to predict

Checked first with linear fits on the 200 demonstrations (160 to fit, 40 to test; `scripts/slice11_targets.py`,
`runs/slice11_targets.json`), 20 steps ahead, share of variance explained (R²):

| Target | from state + the 20 actions | with the current image added |
|---|---|---|
| joint state (15 numbers) | 0.95 | not computed |
| camera image averaged to 12 x 16 cells | 0.31 | 0.53 |

The recorded actions are joint targets, so the future joint state is almost a copy of the actions the policy already
learns. A loss on it should add little. The coarse image holds the cube, so it is the main target.

## Design

| | |
|---|---|
| Arms | `none`: action loss only. `image`: + 0.5 x L1 on the coarse image 20 steps ahead. `state`: + 0.5 x L1 on the joint state 20 steps ahead |
| Same in all arms | network with both extra heads, initial weights, batch order, train/validation split and every other setting of a training seed; only the two loss weights differ |
| Loss weight | 0.5, fixed now, not tuned. Targets are scaled to unit variance with training statistics; image cells that hardly change (sd up to 0.01) and frames without a frame 20 steps later are left out |
| Training seeds | 0-15 in every arm, 48 runs. No seeds are added after looking at a result |
| Data | the 200 demonstrations of `lift:red` recorded with seed 0, front camera 96 x 128 |
| Training | 30 epochs, batch 64, lr 1e-3, 80/20 split by episode, last epoch kept |
| Evaluation | nominal physics, evaluation seeds 1-4, 25 episodes each = 100 per run. Seed 0 is left out: it repeats the scenes of the demonstrations |
| Unit of analysis | the training run |

## Decision rule

Main comparison: success of `image` minus `none`, paired by training seed, mean with a 95 % percentile bootstrap
interval over training seeds. Applied only when all runs of both arms exist.

| 95 % interval | Conclusion |
|---|---|
| lower end above 0 | the future-image loss helps in this setup |
| contains 0 | no difference shown |
| upper end below 0 | it hurts |

`state` minus `none` is computed the same way and reported as secondary. Expected: no difference shown. The prediction
error of the extra heads is reported, but it decides nothing.

## Why 16 seeds and not 3

Six earlier `ACTLite` runs that differ only in the training seed have a standard deviation of 0.24 in success rate. If
pairing removes none of it, a true difference must be about 0.54 to be found 4 times out of 5 with 3 seeds, 0.33 with 8
and 0.23 with 16. So "no difference shown" will not mean "no effect": a gain below about 0.2 can be missed.

## Cost

Estimate made before the runs; on Kaggle a run took 28 to 36 min. Timed on 2026-12-28 on a laptop CPU, 4 threads, all 200 demonstrations, 2 epochs and 8 episodes per arm, with
training seed 99, which is not part of the experiment:

| Step | Measured, three arms | One full run (estimate) |
|---|---|---|
| Training | 32 to 42 s for 2 epochs | about 9 min for 30 epochs |
| Evaluation, 4 processes, start included | 27 to 31 s for 8 episodes | about 6 min for 100 episodes |

So 48 runs are about 12 hours on this laptop, the 32 runs of the main comparison about 8, if it never slows down for
heat. The script stops after `--budget-h` hours and continues with the same command. All arms
must run on one machine with one set of demonstrations. `run` also needs `lerobot`, to read them.

    python -m so_arm100_sim.record --root data/lift_red --repo-id local/so_arm100_lift_red --tasks lift:red --episodes 200 --height 96 --width 128
    python scripts/slice11.py run --data data/lift_red --jobs 4 --budget-h 7
    python scripts/slice11.py merge

**Added 2026-12-28, before any run of the experiment.** All 48 runs are done on one Kaggle machine type (`kaggle/slice11.ipynb`),
not on the laptop. The demonstrations are recorded there again, so that training and evaluation images come from the
same renderer. They must have the laptop's 200 episode lengths, and the same joint states and actions at each episode's first and last
frame to 0.001, or the notebook stops (`scripts/slice11_check_demos.py`). Training seed 99 is run first as a smoke test and is not part of
the result. Success rates are not printed while runs are missing. Design, seeds and decision rule are unchanged.

**Changed 2026-12-28, still before any run of the experiment.** The first smoke test stopped at the check above: Kaggle recorded
200 episodes with 14,537 frames, the laptop 14,487. The first 5 episodes are equal, then a rounding difference between
the processors (0.00002 at first contact) grows and episode 5 ends differently. Therefore the laptop's own files are used, as a
private dataset. Both machines draw images with the software renderer llvmpipe: over the first frames of the 5 equal
episodes the mean difference is 0.001 of 255 (largest single value 42). Nothing had been trained.

**Machine chosen 2026-12-28, by time only, still before any run of the experiment.** Smoke test with seed 99 on a Kaggle CPU
machine (AMD EPYC 7B12, 4 cores): 200 demonstrations recorded there had exactly the laptop's episode lengths and compared values, so the
difference above belongs to the processor of the GPU machine, not to Kaggle in general. One run took 13 to 14 min of
training and 6 to 7 min of evaluation. All 48 runs use Kaggle CPU machines, in four notebooks with four training
seeds each. The three arms of a seed always run in the same notebook, so the paired comparison never crosses machines.
Kaggle may give the notebooks different processors; each prints its model. The laptop's files stay the input.

## What the result cannot show

- Anything beyond lifting one red cube in this simulator. No real arm, no other task.
- That other loss weights, horizons or targets behave the same.
- Why it helps, if it does: any extra image loss may act as a regulariser. A target that is not the future (the current
  image) would be the next control.
