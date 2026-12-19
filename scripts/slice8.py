"""Slice 8: detect a friction shift from the prediction residual instead of ensemble disagreement.
Score = mean over a W-step window of |predicted - measured| next joint positions (one nominal MLP).
Threshold = 95th percentile of the score on nominal calibration episodes (env seed 1).
Alarm rate on fresh episodes (env seed 2) at friction x0.5 / x1 / x2 / x4; x1 = false-alarm rate.
Second detector, per episode: median residual of the episode; alarm if above the largest calibration-episode median.
Same on the first T = 25 / 50 / 100 steps only (threshold from the calibration episodes' first T steps): decision speed.
Third, sequential: CUSUM on residuals clipped at the nominal 90th pct, drift k = nominal median, threshold h = the
largest CUSUM value on any calibration episode; delay = first step over h.
Writes runs/slice8_residual_detector.json.  Usage: python scripts/slice8.py [--epochs 30]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_wm.data import collect
from so_arm100_wm.models import MLPModel


def residuals(model, d):
    return np.linalg.norm(model.predict(d["S"], d["A"])[:, :6] - d["S1"][:, :6], axis=1)


def episode_medians(model, d, T=None):
    """Median residual of each episode's first T steps (all steps if T is None)."""
    r = residuals(model, d)
    return np.array([np.median(r[d["ep"] == e][:T]) for e in np.unique(d["ep"])])


def cusum_runs(model, d, k, clip):
    """Per episode: CUSUM S_t = max(0, S_{t-1} + min(r_t, clip) - k) over the episode's residuals."""
    r = np.minimum(residuals(model, d), clip)
    out = []
    for e in np.unique(d["ep"]):
        s, c = 0.0, []
        for x in r[d["ep"] == e]:
            s = max(0.0, s + x - k)
            c.append(s)
        out.append(np.array(c))
    return out


def window_scores(model, d, W):
    r = residuals(model, d)
    out = []
    for e in np.unique(d["ep"]):
        x = r[d["ep"] == e]
        out.append(np.convolve(x, np.ones(W) / W, mode="valid"))  # windows inside one episode only
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_place:red")
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--W", type=int, default=10)
    ap.add_argument("--q", type=float, default=95)
    ap.add_argument("--test-friction", default="0.5,1,2,4")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/slice8_residual_detector.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    tr = collect(a.task, a.train, seed=0)
    m = MLPModel(epochs=a.epochs, seed=0).fit(tr["S"], tr["A"], tr["S1"])
    cal = collect(a.task, a.episodes, seed=1)
    thr = float(np.percentile(window_scores(m, cal, a.W), a.q))
    thr_ep = float(episode_medians(m, cal).max())
    r_cal = residuals(m, cal)
    clip, k = float(np.percentile(r_cal, 90)), float(np.median(r_cal))
    h = max(float(c.max()) for c in cusum_runs(m, cal, k, clip))  # no alarm on any calibration episode
    prefixes = [25, 50, 100]
    thr_T = {T: float(episode_medians(m, cal, T).max()) for T in prefixes}
    res = {}
    for f in [float(x) for x in a.test_friction.split(",")]:
        te = collect(a.task, a.episodes, seed=2, physics={"frictionloss": f})
        sc, em = window_scores(m, te, a.W), episode_medians(m, te)
        res[f"x{f:g}"] = {"alarm_rate": float((sc > thr).mean()), "score_median": float(np.median(sc)),
                          "windows": int(len(sc)), "episode_alarms": int((em > thr_ep).sum()),
                          "episodes": int(len(em)), "episode_medians": em.tolist(),
                          "cusum_delays": [int(np.argmax(c > h)) + 1 if (c > h).any() else None
                                           for c in cusum_runs(m, te, k, clip)],
                          "prefix_alarms": {str(T): int((episode_medians(m, te, T) > thr_T[T]).sum()) for T in prefixes}}
        print(f"x{f:g}: alarm rate {res[f'x{f:g}']['alarm_rate']:.3f}, median score "
              f"{1e3*np.median(sc):.2f} mrad (threshold {1e3*thr:.2f}); episodes flagged "
              f"{int((em > thr_ep).sum())}/{len(em)} (threshold {1e3*thr_ep:.2f})", flush=True)
    out = {"args": vars(a), "threshold": thr, "threshold_episode": thr_ep, "cusum": {"k": k, "clip": clip, "h": h}, "threshold_prefix": {str(T): v for T, v in thr_T.items()}, "unit": "rad, joint positions", "results": res,
           "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
