"""Slice 10: why does the MLP lose to the linear model over 10 steps on real SO-100 joints (slice 5)?

Two candidate causes, tested 2 x 2 on the same rows and episode splits:
  state  "q"      joint positions only (slice 5)        vs  "q+prev"  positions and the previous positions
  loss   1-step (slice 5's MLP)                           vs  10-step rollout loss (models.RolloutMLP)
The linear model gets both states. Rows: slice 5's, minus the first row of every episode (it has no previous
position), so the "q" numbers are close to slice 5's but not equal. Error on the 5 arm joints, degrees, 30 fps.
Usage: python scripts/slice10_rollout.py --parquet PATH [--out runs/slice10_rollout.json]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.models import LinearModel, MLPModel, RolloutMLP
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse
from slice5 import ARM, load, subset


def with_previous(d):
    """Rows that have a previous row in the same episode; state "q+prev" = [q_t, q_{t-1}]."""
    keep = np.flatnonzero(d["ep"][1:] == d["ep"][:-1]) + 1
    q = {k: v[keep] for k, v in d.items()}
    prev = d["S"][keep - 1]
    return q, dict(q, S=np.hstack([q["S"], prev]), S1=np.hstack([q["S1"], q["S"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--seeds", type=int, default=3, help="episode split + MLP init seeds, as in slice 5")
    ap.add_argument("--test-eps", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--k", type=int, default=10, help="rollout length of the loss and of the k-step error")
    ap.add_argument("--eval-k", type=int, nargs="+", default=None,
                    help="rollout lengths to score (default: --k only); the loss always uses --k")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/slice10_rollout.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    states = dict(zip(("q", "q+prev"), with_previous(load(a.parquet))))
    eps = np.unique(states["q"]["ep"])
    names = [f"{m} {s}" for s in states for m in ("linear", "mlp 1-step loss", "mlp rollout loss")]
    ks = a.eval_k or [a.k]
    rows = {n: {"one_step": [], **{f"k{k}": [] for k in ks}} for n in names}
    for s in range(a.seeds):
        test = np.random.default_rng(s).choice(eps, a.test_eps, replace=False)   # slice 5's split
        for state, d in states.items():
            tr, te = subset(d, np.setdiff1d(eps, test)), subset(d, test)
            fits = {"linear": LinearModel().fit(tr["S"], tr["A"], tr["S1"]),
                    "mlp 1-step loss": MLPModel(epochs=a.epochs, seed=s).fit(tr["S"], tr["A"], tr["S1"]),
                    "mlp rollout loss": RolloutMLP(horizon=a.k, epochs=a.epochs, seed=s).fit(
                        tr["S"], tr["A"], tr["S1"], tr["ep"])}
            for n, m in fits.items():
                rows[f"{n} {state}"]["one_step"].append(one_step_rmse(m, te, j=ARM))
                for k in ks:
                    rows[f"{n} {state}"][f"k{k}"].append(k_step_rmse(m, te, k, j=ARM))
    print("| model | 1-step RMSE (deg) | " + " | ".join(f"{k}-step" for k in ks) + " |")
    for n, r in rows.items():
        f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
        print(f"| {n} | {f(r['one_step'])} | " + " | ".join(f(r[f'k{k}']) for k in ks) + " |")
    out = {"args": dict(vars(a), parquet=os.path.basename(a.parquet)), "rows": int(len(states["q"]["S"])),
           "episodes": int(len(eps)), "fps": 30, "unit": "deg, 5 arm joints (gripper excluded)",
           "results": rows, "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"rows {out['rows']} episodes {out['episodes']}, {out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
