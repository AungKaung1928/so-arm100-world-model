"""Slice 5: zero / linear / MLP dynamics models on REAL SO-100 joint data (no images).

Data: lerobot/svla_so100_stacking parquet (observation.state, action; 6 joints, degrees, 30 fps).
Rows (s_t, a_t) -> s_{t+1} inside one episode. Split by EPISODE (never by frame), one split per seed.
Error on the 5 arm joints in degrees (gripper excluded: different scale). Writes runs/slice5_real.json.
Usage: python scripts/slice5.py --parquet PATH [--seeds 3 --test-eps 12 --epochs 30]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import torch
from so_arm100_wm.models import ZeroModel, LinearModel, MLPModel
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse

ARM = 5  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll; index 5 = gripper


def load(path):
    df = pd.read_parquet(path, columns=["observation.state", "action", "episode_index", "frame_index"])
    df = df.sort_values(["episode_index", "frame_index"])
    S = np.stack(df["observation.state"].to_numpy()).astype(float)
    A = np.stack(df["action"].to_numpy()).astype(float)
    ep = df["episode_index"].to_numpy()
    same = ep[1:] == ep[:-1]  # drop the pair that crosses an episode boundary
    return {"S": S[:-1][same], "A": A[:-1][same], "S1": S[1:][same], "ep": ep[:-1][same]}


def subset(d, eps):
    m = np.isin(d["ep"], eps)
    return {k: v[m] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--seeds", type=int, default=3, help="episode split + MLP init seeds")
    ap.add_argument("--test-eps", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/slice5_real.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    d = load(a.parquet)
    eps = np.unique(d["ep"])
    rows = {n: {"one_step": [], f"k{a.k}": []} for n in ("zero", "linear", "mlp")}
    splits = []
    for s in range(a.seeds):
        test = np.random.default_rng(s).choice(eps, a.test_eps, replace=False)
        tr, te = subset(d, np.setdiff1d(eps, test)), subset(d, test)
        assert not set(np.unique(tr["ep"])) & set(np.unique(te["ep"]))
        splits.append(sorted(int(e) for e in test))
        for n, m in [("zero", ZeroModel()), ("linear", LinearModel()),
                     ("mlp", MLPModel(epochs=a.epochs, seed=s))]:
            m.fit(tr["S"], tr["A"], tr["S1"])
            rows[n]["one_step"].append(one_step_rmse(m, te, j=ARM))
            rows[n][f"k{a.k}"].append(k_step_rmse(m, te, a.k, j=ARM))
    print(f"| model | 1-step RMSE (deg) | {a.k}-step RMSE (deg) |\n|---|---|---|")
    for n, r in rows.items():
        f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
        print(f"| {n} | {f(r['one_step'])} | {f(r[f'k{a.k}'])} |")
    args = dict(vars(a), parquet=os.path.basename(a.parquet))  # no local paths in tracked output
    out = {"args": args, "rows": int(len(d["S"])), "episodes": int(len(eps)), "fps": 30,
           "unit": "deg, 5 arm joints (gripper excluded)", "test_episodes": splits,
           "results": rows, "wall_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"rows {out['rows']} episodes {out['episodes']}, {out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
