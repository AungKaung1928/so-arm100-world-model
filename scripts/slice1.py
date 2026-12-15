"""Slice 1: does a learned dynamics model beat a linear one on so-arm100-sim?

Train on expert+noise episodes (seed 0), test on held-out episodes (seed 1).
Writes runs/slice1.json.  Usage: python scripts/slice1.py [--train 40 --test 10 --seeds 3]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.data import collect
from so_arm100_wm.models import ZeroModel, LinearModel, MLPModel
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_place:red")
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3, help="MLP init seeds")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="runs/slice1.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    tr = collect(a.task, a.train, seed=0)
    te = collect(a.task, a.test, seed=1)
    rows = {}
    for name, mk in [("zero", ZeroModel), ("linear", LinearModel)]:
        m = mk().fit(tr["S"], tr["A"], tr["S1"])
        rows[name] = {"one_step": [one_step_rmse(m, te)], f"k{a.k}": [k_step_rmse(m, te, a.k)]}
    rows["mlp"] = {"one_step": [], f"k{a.k}": []}
    for s in range(a.seeds):
        m = MLPModel(epochs=a.epochs, seed=s).fit(tr["S"], tr["A"], tr["S1"])
        rows["mlp"]["one_step"].append(one_step_rmse(m, te))
        rows["mlp"][f"k{a.k}"].append(k_step_rmse(m, te, a.k))
    print(f"| model | 1-step RMSE (mrad) | {a.k}-step RMSE (mrad) |\n|---|---|---|")
    for n, r in rows.items():
        f = lambda v: f"{1e3*np.mean(v):.2f}" + (f" ± {1e3*np.std(v):.2f}" if len(v) > 1 else "")
        print(f"| {n} | {f(r['one_step'])} | {f(r[f'k{a.k}'])} |")
    out = {"args": vars(a), "train_rows": len(tr["S"]), "test_rows": len(te["S"]),
           "unit": "rad, joint positions", "results": rows, "wall_s": round(time.time() - t0, 1),
           "torch_threads": 4}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"rows train {len(tr['S'])} test {len(te['S'])}, {out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
