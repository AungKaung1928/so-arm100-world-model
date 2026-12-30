"""Slice 5c check: the twin's zero offsets (and, on pick-place, its servo parameters) were fitted on real episodes
0-9, and the random test episodes contain some of them. Same models as slice5_twin.py and slice5.py, 10-step error
on all test episodes and on the test episodes the fit never saw. Writes runs/slice5_twin_fit_overlap.json.
Usage: python scripts/slice5_twin_fit_overlap.py --stacking PATH --pickplace PATH
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm import real as R
from so_arm100_wm.models import MLPModel
from so_arm100_wm.metrics import k_step_rmse
from slice5 import ARM, load, subset
from slice5_twin import twin

FIT_EPISODES = range(10)
PICKPLACE_OFFSETS = {"fitted": [-17.622, -39.892, 36.525, -54.88, -89.912],   # so-arm100-sim runs/real2sim_fit.json
                     "rest": [-17.622, -103.6, 103.4, -4.9, -89.912], "middle": [-17.622, -90.0, 85.0, 0.0, -89.912]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stacking", required=True)
    ap.add_argument("--pickplace", required=True)
    ap.add_argument("--offsets", choices=list(PICKPLACE_OFFSETS), default="fitted")
    ap.add_argument("--out", default="runs/slice5_twin_fit_overlap.json")
    a = ap.parse_args()
    stacking_offsets = R.OFFSET_DEG if a.offsets == "fitted" else R.LIKELIER_OFFSETS[a.offsets]
    torch.set_num_threads(2)
    t0, res = time.time(), {}
    for name, path, off in [("stacking", a.stacking, stacking_offsets), ("pickplace", a.pickplace, PICKPLACE_OFFSETS[a.offsets])]:
        real, tw = load(path), twin(path, np.array(off))
        eps = np.unique(real["ep"])
        r = res[name] = {"fit_episodes_in_test": [], "twin MLP": {"all": [], "unseen": []}, "real MLP": {"all": [], "unseen": []}}
        for s in range(3):
            test = np.random.default_rng(s).choice(eps, 12, replace=False)     # slice 5's split
            unseen = np.setdiff1d(test, FIT_EPISODES)
            r["fit_episodes_in_test"].append(len(test) - len(unseen))
            for n, d in [("twin MLP", tw), ("real MLP", real)]:
                tr = subset(d, np.setdiff1d(eps, test))
                m = MLPModel(epochs=30, seed=s).fit(tr["S"], tr["A"], tr["S1"])
                for k, e in [("all", test), ("unseen", unseen)]:
                    r[n][k].append(k_step_rmse(m, subset(real, e), 10, j=ARM))
        print(name, r, flush=True)
    json.dump({"unit": "deg, 5 arm joints, 30 fps, 10-step RMSE", "results": res, "wall_s": round(time.time() - t0, 1)},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
