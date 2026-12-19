"""Slice 6a: export the real-data MLP (slice 5, stacking, split seed 0) to ONNX for C++ inference.

The graph takes s [N,6], a [N,6] (SO-100 degrees) and returns s' [N,6]: normalisation and the residual
s + dY are folded in, weights cast to float32. Writes runs/wm_real_mlp.onnx, runs/slice6_ref.bin
(N test rows: s, a, torch float64 prediction; float32 little-endian, row = 18 values) and runs/slice6_export.json.
Usage: python scripts/slice6_export.py --parquet PATH
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from torch import nn
from so_arm100_wm.models import MLPModel
from slice5 import load, subset


class Folded(nn.Module):
    def __init__(self, m):
        super().__init__()
        f = lambda v: torch.tensor(v, dtype=torch.float32)
        self.net = m.net.float()
        self.xm, self.xs, self.ym, self.ys = f(m.xm), f(m.xs), f(m.ym), f(m.ys)

    def forward(self, s, a):
        y = self.net((torch.cat([s, a], 1) - self.xm) / self.xs)
        return s + y * self.ys + self.ym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--rows", type=int, default=1000)
    a = ap.parse_args()
    torch.set_num_threads(2)
    d = load(a.parquet)
    eps = np.unique(d["ep"])
    test = np.random.default_rng(0).choice(eps, 12, replace=False)  # = slice 5 seed 0 split
    tr, te = subset(d, np.setdiff1d(eps, test)), subset(d, test)
    m = MLPModel(epochs=a.epochs, seed=0).fit(tr["S"], tr["A"], tr["S1"])
    S, A = te["S"][: a.rows], te["A"][: a.rows]
    P64 = m.predict(S, A)
    g = Folded(m).eval()
    with torch.no_grad():
        P32 = g(torch.tensor(S, dtype=torch.float32), torch.tensor(A, dtype=torch.float32)).numpy()
    torch.onnx.export(g, (torch.zeros(1, 6), torch.zeros(1, 6)), "runs/wm_real_mlp.onnx",
                      input_names=["s", "a"], output_names=["s1"], opset_version=17, dynamo=False,
                      dynamic_axes={"s": {0: "n"}, "a": {0: "n"}, "s1": {0: "n"}})
    np.hstack([S, A, P64]).astype("<f4").tofile("runs/slice6_ref.bin")
    out = {"args": dict(vars(a), parquet=os.path.basename(a.parquet)), "ref_rows": int(len(S)),
           "params": int(sum(p.numel() for p in g.net.parameters())),
           "onnx_bytes": os.path.getsize("runs/wm_real_mlp.onnx"),
           "torch_f32_vs_f64_max_abs_deg": float(np.abs(P32 - P64).max())}
    json.dump(out, open("runs/slice6_export.json", "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
