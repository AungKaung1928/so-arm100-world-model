"""The exported graph reproduces the PyTorch float64 predictions it was checked against."""
import pathlib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_onnx_matches_reference():
    ort = pytest.importorskip("onnxruntime")
    ref = np.fromfile(ROOT / "runs/slice6_ref.bin", "<f4").reshape(-1, 18)
    sess = ort.InferenceSession(str(ROOT / "runs/wm_real_mlp.onnx"), providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {"s": ref[:, :6], "a": ref[:, 6:12]})
    assert np.abs(out - ref[:, 12:]).max() < 1e-3
    assert np.abs(out - ref[:, :6]).max() > 0.01  # predicts motion, not s' = s
