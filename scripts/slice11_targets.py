"""How much of a future-prediction target do the state and the action chunk already explain? (docs/slice11_plan.md)

    python scripts/slice11_targets.py --data ../so-arm100-il/data/lift_red

Linear fits on the first 160 episodes, R2 on the other 40, 20 steps ahead.
"""
import argparse
import glob
import io
import json

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

K = 20


def r2(Y, P, train_mean):
    return 1 - ((Y - P) ** 2).sum(0) / ((Y - train_mean) ** 2).sum(0)


def fit_predict(X, Y, test, ridge=1.0):
    X = np.hstack([X, np.ones((len(X), 1))])
    A = X[~test]
    return X[test] @ np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ Y[~test])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root of the LeRobot dataset")
    ap.add_argument("--out", default="runs/slice11_targets.json")
    a = ap.parse_args()
    t = pq.read_table(sorted(glob.glob(f"{a.data}/data/**/*.parquet", recursive=True))).to_pandas()
    ep = t.episode_index.to_numpy()
    z = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    S, A = (z(np.stack(t[c]).astype(float)) for c in ("observation.state", "action"))
    img = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t["observation.images.front"]])
    n, h, w, _ = img.shape
    F = img.reshape(n, 12, h // 12, 16, w // 16, 3).mean((2, 4)).reshape(n, -1) / 255.0
    moving = F.std(0) > 0.01
    F = F[:, moving] - F[:, moving].mean(0)

    i = np.array([j for j in range(n - K) if ep[j] == ep[j + K]])
    test = ep[i] >= 160
    sa = np.hstack([S[i]] + [A[i + j] for j in range(K)])
    # the image is one block with a common scale, so its R2 is over all cells together
    whole = lambda Y, P: float(1 - ((Y[test] - P) ** 2).sum() / ((Y[test] - Y[~test].mean(0)) ** 2).sum())
    Ys, Yf = S[i + K], F[i + K]
    out = {"horizon": K, "episodes": int(ep.max()) + 1, "frames": int(n), "pairs": len(i), "test_pairs": int(test.sum()),
           "image_cells": int(moving.sum()), "image_cells_total": int(moving.size),
           "state_r2_from_state_actions": float(r2(Ys[test], fit_predict(sa, Ys, test), Ys[~test].mean(0)).mean()),
           "image_r2_from_state_actions": whole(Yf, fit_predict(sa, Yf, test)),
           "image_r2_from_state_actions_image": whole(Yf, fit_predict(np.hstack([sa, 10 * F[i]]), Yf, test))}
    print(json.dumps(out, indent=1))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
