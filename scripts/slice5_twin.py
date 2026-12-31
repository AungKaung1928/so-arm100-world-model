"""Slice 5c: coverage gap or physics gap? Replay each REAL episode's commands in MuJoCo (so-arm100-sim
real_replay, fitted servo params, stacking offsets) -> a sim twin with the same state range. Train on twin
episodes, test on the REAL test episodes of slice 5 (same splits, deg, 30 fps, 5 arm joints; gripper input
copied from the real log). Writes runs/slice5_twin.json.
Usage: python scripts/slice5_twin.py --parquet PATH [--seeds 3]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_sim import real_replay as RR
from so_arm100_wm import real as R
from so_arm100_wm.models import LinearModel, MLPModel
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse
from slice5 import load, subset, ARM

FITTED = dict(kp=38.7682, dampratio=0.7589, armature=0.1032, frictionloss=0.2494, damping=0.1063)  # so-arm100-sim runs/real2sim_fit.json


def twin(path, offset_deg, servo=FITTED, sign=np.ones(5)):
    model, off = RR.build(RR.Params(**servo)), np.deg2rad(offset_deg)
    S, A, S1, ep = [], [], [], []
    for e, (act, st) in RR.load_episodes(path).items():
        q = RR.replay(model, RR.to_sim(act, sign, off), RR.to_sim(st, sign, off)[0])
        s = np.hstack([np.rad2deg(q[:, :5] - off) * sign, st[:, 5:6]])
        S.append(s[:-1]); A.append(act[:-1]); S1.append(s[1:]); ep.append(np.full(len(s) - 1, e))
    return {"S": np.vstack(S), "A": np.vstack(A), "S1": np.vstack(S1), "ep": np.concatenate(ep)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--test-eps", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--offsets", type=float, nargs=5, default=R.OFFSET_DEG.tolist(),
                    help="real->sim zero offsets (deg) fitted for this dataset; default = stacking")
    ap.add_argument("--fit", nargs=2, metavar=("FILE", "CELL"),
                    help="offsets, joint signs and servo values of one cell of so-arm100-sim runs/zero_offsets_fit.json")
    ap.add_argument("--out", default="runs/slice5_twin.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    t0 = time.time()
    servo, sign = FITTED, np.ones(5)
    if a.fit:
        fit = json.load(open(a.fit[0]))["cells"][a.fit[1]]["fit"]
        a.offsets, servo, sign = fit["offset_deg"], fit["fitted"], np.array(fit["sign"], float)
        a.fit[0] = os.path.basename(a.fit[0])
    real, tw = load(a.parquet), twin(a.parquet, np.array(a.offsets), servo, sign)
    eps = np.unique(real["ep"])
    rows = {}
    for s in range(a.seeds):
        test = np.random.default_rng(s).choice(eps, a.test_eps, replace=False)  # = slice 5 splits
        te, tr = subset(real, test), subset(tw, np.setdiff1d(eps, test))
        for n, m in [("twin linear", LinearModel()), ("twin MLP", MLPModel(epochs=a.epochs, seed=s))]:
            m.fit(tr["S"], tr["A"], tr["S1"])
            r = rows.setdefault(n, {"one_step": [], f"k{a.k}": []})
            r["one_step"].append(one_step_rmse(m, te, j=ARM)); r[f"k{a.k}"].append(k_step_rmse(m, te, a.k, j=ARM))
    for n, r in rows.items():
        print(n, f"{np.mean(r['one_step']):.3f} ± {np.std(r['one_step']):.3f}", f"{np.mean(r['k10']):.3f} ± {np.std(r['k10']):.3f}")
    tw_err = float(np.sqrt(((tw["S"][:, :5] - subset(real, eps)["S"][:, :5]) ** 2).mean())) if len(tw["S"]) == len(real["S"]) else None
    out = {"args": dict(vars(a), parquet=os.path.basename(a.parquet)), "fitted": servo, "offset_deg": list(a.offsets), "sign": sign.tolist(),
           "twin_rows": int(len(tw["S"])), "twin_vs_real_state_rmse_deg": tw_err, "unit": "deg, 5 arm joints, 30 fps",
           "results": rows, "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"twin rows {out['twin_rows']} twin-vs-real state rmse {tw_err}, {out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
