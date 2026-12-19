"""Slice 8b: the episode-median residual detector on REAL data.
Model: slice-5 real MLP trained on svla_so100_stacking (split seed 0). Calibration: 6 of its 12 held-out
stacking episodes (threshold = largest episode median residual). Test: the other 6 held-out stacking episodes
(false alarms) and every svla_so100_pickplace episode (same arm type, other calibration and task).
Residual on the 5 arm joints, degrees, 30 fps. Writes runs/slice8_real.json.
Usage: python scripts/slice8_real.py --stacking PATH --pickplace PATH
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.models import MLPModel
from slice5 import load, subset, ARM


def ep_medians(m, d):
    r = np.linalg.norm(m.predict(d["S"], d["A"])[:, :ARM] - d["S1"][:, :ARM], axis=1)
    return np.array([np.median(r[d["ep"] == e]) for e in np.unique(d["ep"])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stacking", required=True)
    ap.add_argument("--pickplace", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    torch.set_num_threads(2)
    st, pp = load(a.stacking), load(a.pickplace)
    eps = np.unique(st["ep"])
    test = np.random.default_rng(0).choice(eps, 12, replace=False)  # = slice 5 seed 0
    m = MLPModel(epochs=a.epochs, seed=0).fit(*(subset(st, np.setdiff1d(eps, test))[k] for k in ("S", "A", "S1")))
    cal, held = ep_medians(m, subset(st, test[:6])), ep_medians(m, subset(st, test[6:]))
    ppm = ep_medians(m, pp)
    thr = float(cal.max())
    out = {"args": {"epochs": a.epochs}, "unit": "deg, 5 arm joints, 30 fps", "threshold": thr,
           "calibration_medians": cal.tolist(), "stacking_heldout_medians": held.tolist(),
           "pickplace_medians": ppm.tolist(),
           "stacking_false_alarms": int((held > thr).sum()), "stacking_episodes": int(len(held)),
           "pickplace_flagged": int((ppm > thr).sum()), "pickplace_episodes": int(len(ppm))}
    json.dump(out, open("runs/slice8_real.json", "w"), indent=1)
    print({k: v for k, v in out.items() if not k.endswith("medians")},
          "pickplace median of medians", round(float(np.median(ppm)), 3), "stacking", round(float(np.median(held)), 3))


if __name__ == "__main__":
    main()
