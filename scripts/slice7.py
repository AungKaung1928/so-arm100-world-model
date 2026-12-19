"""Slice 7: slice 4 found the nominal ensemble blind to a friction shift (error +50 %, disagreement flat).
Does an ensemble whose members each saw a different friction do better?
  A = 5 members, all trained on friction x1 (as slices 2-4)
  B = member i trained on its own friction factor (--train-friction, default 0.5..1.5), same data size
Test episodes (env seed 1) at friction x0.5 / x1 / x2 / x4 (x2, x4 outside B's training range).
Per ensemble and test friction: 1-step RMSE of the mean, median error, median disagreement, Spearman
(disagreement vs error). Open loop only. Writes runs/slice7_dr_ensemble.json.
Usage: python scripts/slice7.py [--epochs 60 --threads 2]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.data import collect
from so_arm100_wm.models import MLPModel
from so_arm100_wm.metrics import one_step_rmse
from slice2 import Ensemble


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_place:red")
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--train-friction", default="0.5,0.75,1,1.25,1.5")
    ap.add_argument("--test-friction", default="0.5,1,2,4")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/slice7_dr_ensemble.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    tf = [float(x) for x in a.train_friction.split(",")]
    nom = collect(a.task, a.train, seed=0)
    A = Ensemble([MLPModel(epochs=a.epochs, seed=s).fit(nom["S"], nom["A"], nom["S1"]) for s in range(len(tf))])
    Bm = []
    for s, f in enumerate(tf):
        d = nom if f == 1 else collect(a.task, a.train, seed=0, physics={"frictionloss": f})
        Bm.append(MLPModel(epochs=a.epochs, seed=s).fit(d["S"], d["A"], d["S1"]))
    B = Ensemble(Bm)
    res = {}
    for f in [float(x) for x in a.test_friction.split(",")]:
        te = collect(a.task, a.test, seed=1, physics={"frictionloss": f})
        for name, ens in [("A_nominal", A), ("B_friction_members", B)]:
            err, dis = ens.per_row(te)
            r = {"one_step": one_step_rmse(ens, te), "err_median": float(np.median(err)),
                 "dis_median": float(np.median(dis)), "spearman": spearman(dis, err)}
            res.setdefault(name, {})[f"x{f:g}"] = r
            print(f"x{f:g} {name}: 1-step {1e3*r['one_step']:.2f} err med {1e3*r['err_median']:.2f} "
                  f"dis med {1e3*r['dis_median']:.2f} mrad, rho {r['spearman']:.3f}", flush=True)
    out = {"args": vars(a), "train_rows": int(len(nom["S"])), "unit": "rad, joint positions",
           "results": res, "wall_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
