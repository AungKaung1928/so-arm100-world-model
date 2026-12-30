"""Slice 5b: do models trained in sim predict the REAL arm? Same real test episodes, same units.

Real svla_so100_stacking episodes -> sim format (so_arm100_wm.real: rad, 20 Hz, delta actions,
5 arm joints; gripper columns filled with the sim training mean, gripper action 0).
Sim-trained = slice-1 data (40 expert+noise episodes). Real-trained = the other real episodes,
episode split as in slice 5. Error on the 5 arm joints, reported in degrees. Writes runs/slice5_transfer.json.
Usage: python scripts/slice5_transfer.py --parquet PATH [--seeds 3]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import torch
from so_arm100_wm import real as R
from so_arm100_wm.data import collect
from so_arm100_wm.models import ZeroModel, LinearModel, MLPModel
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse

ARM = 5


def window_errors(m, d, inside, k):
    """RMS joint error (deg) k steps ahead, over the windows whose real states all lie inside the sim range, and the others."""
    sq, ok = [], []
    for e in np.unique(d["ep"]):
        i = np.flatnonzero(d["ep"] == e)
        t = np.arange(len(i) - k + 1)
        s = d["S"][i][t]
        for h in range(k):
            s = m.predict(s, d["A"][i][t + h])
        sq.append(((s[:, :ARM] - d["S1"][i][t + k - 1, :ARM]) ** 2).mean(1))
        ok.append(np.array([inside[i][j:j + k].all() for j in t]))
    sq, ok = np.concatenate(sq), np.concatenate(ok)
    rms = lambda x: float(np.rad2deg(np.sqrt(x.mean()))) if len(x) else None
    return {"inside": rms(sq[ok]), "outside": rms(sq[~ok]), "windows_inside": int(ok.sum()), "windows": int(len(ok))}


def real_sim_format(path, grip_q, grip_t, offset_deg=R.OFFSET_DEG):
    df = pd.read_parquet(path, columns=["observation.state", "action", "episode_index", "frame_index"])
    S, A, S1, ep, clip = [], [], [], [], []
    for e, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        if len(g) < 30:
            continue
        s, a, s1, c = R.episode_to_sim(np.stack(g["observation.state"]), np.stack(g["action"]), offset_deg)
        fill = lambda x: np.hstack([x[:, 0:5], np.full((len(x), 1), grip_q), x[:, 5:10],
                                    np.zeros((len(x), 1)), x[:, 10:15], np.full((len(x), 1), grip_t)])
        S.append(fill(s)); S1.append(fill(s1)); A.append(np.hstack([a, np.zeros((len(a), 1))]))
        ep.append(np.full(len(s), e)); clip.append(c * a.size)
    d = {"S": np.vstack(S), "A": np.vstack(A), "S1": np.vstack(S1), "ep": np.concatenate(ep)}
    return d, float(sum(clip) / (len(d["A"]) * 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--test-eps", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--offsets", choices=["fitted", *R.LIKELIER_OFFSETS], default="fitted",
                    help="real->sim zero offsets; the two others agree with the videos (so_arm100_wm/real.py)")
    ap.add_argument("--out", default="runs/slice5_transfer.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    offset = R.OFFSET_DEG if a.offsets == "fitted" else R.LIKELIER_OFFSETS[a.offsets]
    sim = collect("pick_place:red", 40, seed=0)
    real, clipped = real_sim_format(a.parquet, sim["S"][:, 5].mean(), sim["S"][:, 17].mean(), offset)
    eps = np.unique(real["ep"])
    lo, hi = np.percentile(sim["S"][:, :5], 1, 0), np.percentile(sim["S"][:, :5], 99, 0)
    q = real["S"][:, :5]
    coverage = {"sim_q_p1_p99_deg": np.round(np.rad2deg([lo, hi]), 1).tolist(),
                "real_q_p1_p99_deg": np.round(np.rad2deg(np.percentile(q, [1, 99], 0)), 1).tolist(),
                "real_rows_inside_per_joint": np.round(((q >= lo) & (q <= hi)).mean(0), 3).tolist(),
                "real_rows_inside_all": round(float(np.all((q >= lo) & (q <= hi), 1).mean()), 3)}
    deg = lambda v: float(np.rad2deg(v))
    sub = lambda d, m: {k: v[m] for k, v in d.items()}
    inside_all = np.all((q >= lo) & (q <= hi), 1)
    rows, split = {}, {}
    sim_models = {"zero": ZeroModel().fit(sim["S"], sim["A"], sim["S1"]),
                  "sim linear": LinearModel().fit(sim["S"], sim["A"], sim["S1"])}
    for s in range(a.seeds):
        test = np.random.default_rng(s).choice(eps, a.test_eps, replace=False)
        te, tr = sub(real, np.isin(real["ep"], test)), sub(real, ~np.isin(real["ep"], test))
        models = dict(sim_models)
        models["sim MLP"] = MLPModel(epochs=a.epochs, seed=s).fit(sim["S"], sim["A"], sim["S1"])
        models["real linear"] = LinearModel().fit(tr["S"], tr["A"], tr["S1"])
        models["real MLP"] = MLPModel(epochs=a.epochs, seed=s).fit(tr["S"], tr["A"], tr["S1"])
        for n, m in models.items():
            r = rows.setdefault(n, {"one_step": [], f"k{a.k}": []})
            r["one_step"].append(deg(one_step_rmse(m, te, j=ARM)))
            r[f"k{a.k}"].append(deg(k_step_rmse(m, te, a.k, j=ARM)))
            if a.offsets != "fitted":
                split.setdefault(n, []).append(window_errors(m, te, inside_all[np.isin(real["ep"], test)], a.k))
    print(f"| model | 1-step RMSE (deg) | {a.k}-step RMSE (deg) |\n|---|---|---|")
    for n, r in rows.items():
        f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
        print(f"| {n} | {f(r['one_step'])} | {f(r[f'k{a.k}'])} |")
    args = dict(vars(a), parquet=os.path.basename(a.parquet))
    out = {"args": args, "sim_rows": int(len(sim["S"])), "real_rows": int(len(real["S"])),
           "real_episodes": int(len(eps)), "real_action_clipped_frac": round(clipped, 4), "coverage": coverage,
           "unit": "deg, 5 arm joints, 20 Hz", "offset_deg": offset.tolist(),
           "results": rows, "wall_s": round(time.time() - t0, 1)}
    if split:
        out[f"k{a.k}_inside_outside_sim_range"] = split
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"sim rows {out['sim_rows']} real rows {out['real_rows']} clipped {clipped:.4f}, {out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
