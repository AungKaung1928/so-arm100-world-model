"""Slice 9, fair row: the twin made from the same N real episodes that the model from scratch is trained on.
The twin needs the recorded commands, first states and gripper readings of its episodes, so slice 9's "twin only" row
(commands of all 43 training episodes) is not a model without real data. Same splits, seeds, 3,000 gradient steps and
metric as slice 9. Writes runs/slice9_same_episodes_<offsets>.json.
Usage: python scripts/slice9_same_episodes.py --parquet PATH [--offsets fitted|rest|middle]
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm import real as R
from so_arm100_wm.models import MLPModel
from so_arm100_wm.metrics import k_step_rmse
from slice5 import load, subset, ARM
from slice5_twin import twin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--offsets", choices=["fitted", *R.LIKELIER_OFFSETS], default="fitted")
    ap.add_argument("--n", type=int, nargs="+", default=[2, 5, 10, 43])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000, help="gradient steps per fit, as in slice 9")
    a = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    offset = R.OFFSET_DEG if a.offsets == "fitted" else R.LIKELIER_OFFSETS[a.offsets]
    data = {"scratch": load(a.parquet), "twin_same_episodes": twin(a.parquet, offset)}
    eps = np.unique(data["scratch"]["ep"])
    res = {name: {str(n): [] for n in a.n} for name in data}
    for s in range(a.seeds):
        test = np.random.default_rng(s).choice(eps, 12, replace=False)                      # slice 9's splits
        train_eps = np.random.default_rng(100 + s).permutation(np.setdiff1d(eps, test))
        te = subset(data["scratch"], test)
        for n in a.n:
            for name, d in data.items():
                tr = subset(d, train_eps[:n])
                epochs = math.ceil(a.steps / math.ceil(len(tr["S"]) / 256))
                m = MLPModel(epochs=epochs, seed=s).fit(tr["S"], tr["A"], tr["S1"])
                res[name][str(n)].append(k_step_rmse(m, te, 10, j=ARM))
            print(f"seed {s} N {n}: " + ", ".join(f"{k} {v[str(n)][-1]:.3f}" for k, v in res.items()), flush=True)
    out = {"args": dict(vars(a), parquet=os.path.basename(a.parquet)), "offset_deg": offset.tolist(),
           "unit": "deg, 5 arm joints, 30 fps, 10-step RMSE", "results": res, "wall_s": round(time.time() - t0, 1)}
    with open(f"runs/slice9_same_episodes_{a.offsets}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
