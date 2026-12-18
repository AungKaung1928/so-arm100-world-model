"""Slice 2: does a 5-MLP ensemble know when it is wrong?

Same data split as slice 1 (train seed 0, test seed 1, pick_place:red). Members differ only in
init/shuffle seed. Disagreement = norm over the 6 joints of the across-member std of the 1-step
qpos prediction. Out-of-distribution probe: test episodes of tasks the model never saw.
Writes runs/slice2_ensemble.json.  Usage: python scripts/slice2.py [--members 5]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.data import collect
from so_arm100_wm.models import MLPModel
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse


class Ensemble:
    def __init__(self, members):
        self.members = members

    def predict(self, S, A):
        return np.mean([m.predict(S, A) for m in self.members], axis=0)

    def per_row(self, d):
        """Per-transition actual qpos error of the ensemble mean, and member disagreement (rad)."""
        P = np.stack([m.predict(d["S"], d["A"])[:, :6] for m in self.members])
        err = np.linalg.norm(P.mean(0) - d["S1"][:, :6], axis=1)
        dis = np.linalg.norm(P.std(0), axis=1)
        return err, dis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_place:red")
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ood", default="push:red,reach:red")
    ap.add_argument("--out", default="runs/slice2_ensemble.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    tr = collect(a.task, a.train, seed=0)
    te = collect(a.task, a.test, seed=1)
    members = [MLPModel(epochs=a.epochs, seed=s).fit(tr["S"], tr["A"], tr["S1"])
               for s in range(a.members)]
    ens = Ensemble(members)
    single = {"one_step": [one_step_rmse(m, te) for m in members],
              f"k{a.k}": [k_step_rmse(m, te, a.k) for m in members]}
    mean = {"one_step": one_step_rmse(ens, te), f"k{a.k}": k_step_rmse(ens, te, a.k)}
    err, dis = ens.per_row(te)
    rank = lambda v: np.argsort(np.argsort(v))   # continuous values: no ties
    rho = float(np.corrcoef(rank(dis), rank(err))[0, 1])
    edges = np.quantile(dis, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, dis, side="right") - 1, 0, 9)
    deciles = [{"dis_mean": float(dis[b == i].mean()), "err_mean": float(err[b == i].mean()),
                "n": int((b == i).sum())} for i in range(10)]
    ood = {"in_dist": {"dis_median": float(np.median(dis)), "err_median": float(np.median(err)),
                       "rows": len(err)}}
    for t in [x for x in a.ood.split(",") if x]:
        d = collect(t, a.test, seed=1)
        e, s = ens.per_row(d)
        ood[t] = {"dis_median": float(np.median(s)), "err_median": float(np.median(e)),
                  "rows": len(e), "one_step": one_step_rmse(ens, d),
                  "frac_above_in_dist_p90": float((s > np.quantile(dis, 0.9)).mean())}
    out = {"args": vars(a), "train_rows": len(tr["S"]), "test_rows": len(te["S"]),
           "unit": "rad, joint positions", "single_members": single, "ensemble_mean": mean,
           "spearman_dis_vs_err": rho, "deciles": deciles, "ood": ood,
           "wall_s": round(time.time() - t0, 1), "torch_threads": 4}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    f = lambda v: f"{1e3*np.mean(v):.2f} ± {1e3*np.std(v):.2f}"
    print(f"single 1-step {f(single['one_step'])} mrad, k{a.k} {f(single[f'k{a.k}'])}")
    print(f"ensemble 1-step {1e3*mean['one_step']:.2f}, k{a.k} {1e3*mean[f'k{a.k}']:.2f} mrad")
    print(f"spearman(dis, err) = {rho:.3f}")
    for t, r in ood.items():
        print(f"{t}: dis median {1e3*r['dis_median']:.2f} mrad, err median {1e3*r['err_median']:.2f}")
    print(f"{out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
