"""Slice 4: the models were trained on nominal physics. What happens when the arm's joint
friction (dof_frictionloss) is x0.5 or x2?  Per friction factor:
  - 1-step error of the 5-MLP ensemble and the linear model on test episodes (env seed 1)
  - ensemble disagreement (does it flag the shift?)
  - closed loop: slice-3 controllers on the same goal (pregrasp waypoint)
Writes runs/slice4_friction.json.  Usage: python scripts/slice4.py [--seeds 3 --episodes 20]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.data import collect
from so_arm100_wm.models import LinearModel, MLPModel
from so_arm100_wm.metrics import one_step_rmse
from slice2 import Ensemble
from slice3 import episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_place:red")
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--friction", default="0.5,1,2")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elites", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--out", default="runs/slice4_friction.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    tr = collect(a.task, a.train, seed=0)
    members = [MLPModel(epochs=a.epochs, seed=s).fit(tr["S"], tr["A"], tr["S1"])
               for s in range(a.members)]
    ens, lin = Ensemble(members), LinearModel().fit(tr["S"], tr["A"], tr["S1"])
    res = {}
    for f in [float(x) for x in a.friction.split(",")]:
        phys = {"frictionloss": f}
        te = collect(a.task, a.test, seed=1, physics=phys)
        err, dis = ens.per_row(te)
        r = {"one_step_ens": one_step_rmse(ens, te), "one_step_linear": one_step_rmse(lin, te),
             "dis_median": float(np.median(dis)), "err_median": float(np.median(err))}
        for ctrl, models in [("slew", None), ("mpc_ens", members), ("mpc_linear", [lin])]:
            r[ctrl] = [[episode(ctrl, models, 2000 + e, a, np.random.default_rng(ps), phys)
                        for e in range(a.episodes)]
                       for ps in range(a.seeds if ctrl != "slew" else 1)]
            ee = [x["ee_err_m"] for run in r[ctrl] for x in run]
            sr = np.mean([x["success"] for run in r[ctrl] for x in run])
            print(f"friction x{f} {ctrl}: success {sr:.2f}, median ee {1e3*np.median(ee):.1f} mm",
                  flush=True)
        print(f"friction x{f}: 1-step ens {1e3*r['one_step_ens']:.2f} lin "
              f"{1e3*r['one_step_linear']:.2f} mrad, dis median {1e3*r['dis_median']:.2f}", flush=True)
        res[f"x{f:g}"] = r
    out = {"args": vars(a), "results": res, "wall_s": round(time.time() - t0, 1),
           "torch_threads": 4}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
