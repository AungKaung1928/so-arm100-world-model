# so-arm100-world-model

A learned state-dynamics model for the [so-arm100-sim](https://github.com/AungKaung1928/so-arm100-sim) MuJoCo bench, CPU only. Slice 1 of a world-model track: learn s' = s + f(s, a), then use it for uncertainty and planning in later slices.

Slice 1 result: on held-out episodes, a 2-layer MLP beats a linear model by 37 % at one step and 23 % over a 10-step open-loop rollout.

| model | 1-step RMSE (mrad) | 10-step RMSE (mrad) |
|---|---|---|
| zero (s' = s) | 19.07 | 151.08 |
| linear least squares | 2.92 | 16.65 |
| MLP 2 × 256, 3 init seeds | 1.84 ± 0.02 | 12.76 ± 0.36 |

- Task `pick_place:red`, nominal physics. Train: 40 episodes (env seed 0), test: 10 other episodes (env seed 1); 10,000 / 2,500 transitions.
- Data: scripted expert + Gaussian action noise (sd 0.3), delta actions in [-1, 1].
- State (18): arm joint positions, velocities × 0.1, and the commanded joint target (the PD servo tracks it, so the next state depends on it).
- Error is on the 6 joint positions only. The cube is not in the state yet.
- 58 s wall on a laptop CPU, 4 torch threads. Numbers in `runs/slice1.json`.

Limits: one task, nominal physics, simulated data only. No real-arm data and no held-out physics yet.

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

## Run

Python 3.10+, CPU only.

```bash
git clone https://github.com/AungKaung1928/so-arm100-world-model
cd so-arm100-world-model
python3 -m venv .venv && . .venv/bin/activate                                       # first time only
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt   # first time only
python scripts/slice1.py        # about 1 min, writes runs/slice1.json
python scripts/slice2.py        # about 1.5 min, writes runs/slice2_ensemble.json
python scripts/plot_slice2.py   # writes docs/slice2_disagreement.png
python -m pytest -q tests       # 9 passed
```

## Next slices

1. ~~dynamics MLP vs linear, 1-step and 10-step error~~
2. ~~ensemble of 5, disagreement as uncertainty~~
3. CEM-MPC on the learned model vs the scripted expert
4. held-out physics (friction, kp), so error under a wrong model can be measured
5. 1-step joint error on public real SO-100 LeRobot episodes
6. ONNX export and a C++ inference check

## License

MIT
