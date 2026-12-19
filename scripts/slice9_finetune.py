"""Slice 9: how much real data does a sim-pretrained model save?
Pretrain = MLP on the MuJoCo twin of all non-test stacking episodes (slice 5c). Then, for N real
training episodes: (a) MLP from scratch on N real episodes, (b) the twin MLP fine-tuned on the same N
(its twin normalisation kept). Both get the same number of gradient steps (--steps). Test = the
12 real held-out episodes of slice 5 (split seed = run seed). 10-step / 1-step RMSE, deg, 5 arm joints.
Writes runs/slice9_finetune.json.  Usage: python scripts/slice9_finetune.py --parquet PATH
"""
import argparse, copy, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.models import MLPModel
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse
from slice5 import load, subset, ARM
from slice5_twin import twin
from so_arm100_wm import real as R


def finetune(m, d, epochs, seed, lr=1e-3, batch=256, last_only=False):
    """Fine-tune all weights, or only the output layer (last_only)."""
    m = copy.deepcopy(m)
    params = list(m.net[-1].parameters()) if last_only else list(m.net.parameters())
    X = torch.from_numpy((np.hstack([d["S"], d["A"]]) - m.xm) / m.xs)
    Y = torch.from_numpy((d["S1"] - d["S"] - m.ym) / m.ys)
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=g).split(batch):
            loss = ((m.net(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--n", default="2,5,10,43")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000, help="gradient steps per (a)/(b) fit")
    ap.add_argument("--pre-epochs", type=int, default=30)
    ap.add_argument("--ft-lr", type=float, default=1e-3, help="fine-tune learning rate")
    ap.add_argument("--last-only", action="store_true", help="fine-tune only the output layer")
    ap.add_argument("--out", default="runs/slice9_finetune.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    t0 = time.time()
    real, tw = load(a.parquet), twin(a.parquet, R.OFFSET_DEG)
    eps = np.unique(real["ep"])
    res = {}
    for s in range(a.seeds):
        test = np.random.default_rng(s).choice(eps, 12, replace=False)
        train_eps = np.random.default_rng(100 + s).permutation(np.setdiff1d(eps, test))
        te = subset(real, test)
        twd = subset(tw, train_eps)
        pre = MLPModel(epochs=a.pre_epochs, seed=s).fit(twd["S"], twd["A"], twd["S1"])
        for n in [int(x) for x in a.n.split(",")]:
            tr = subset(real, train_eps[:n])
            ep_n = math.ceil(a.steps / math.ceil(len(tr["S"]) / 256))
            for name, m in [("scratch", MLPModel(epochs=ep_n, seed=s).fit(tr["S"], tr["A"], tr["S1"])),
                            ("twin_finetuned", finetune(pre, tr, ep_n, s, lr=a.ft_lr, last_only=a.last_only))]:
                r = res.setdefault(name, {}).setdefault(str(n), {"one_step": [], "k10": []})
                r["one_step"].append(one_step_rmse(m, te, j=ARM)); r["k10"].append(k_step_rmse(m, te, 10, j=ARM))
            print(f"seed {s} N {n}: scratch k10 {res['scratch'][str(n)]['k10'][-1]:.3f} "
                  f"finetuned {res['twin_finetuned'][str(n)]['k10'][-1]:.3f}", flush=True)
        r = res.setdefault("twin_only", {"one_step": [], "k10": []})
        r["one_step"].append(one_step_rmse(pre, te, j=ARM)); r["k10"].append(k_step_rmse(pre, te, 10, j=ARM))
    out = {"args": dict(vars(a), parquet=os.path.basename(a.parquet)), "unit": "deg, 5 arm joints, 30 fps",
           "results": res, "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{out['wall_s']} s")


if __name__ == "__main__":
    main()
