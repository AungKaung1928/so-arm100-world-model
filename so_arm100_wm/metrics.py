"""One-step and open-loop k-step error on joint positions (state[:j], default 6), in the data's units."""
import numpy as np


def one_step_rmse(model, d, j=6):
    P = model.predict(d["S"], d["A"])
    return float(np.sqrt(((P[:, :j] - d["S1"][:, :j]) ** 2).mean()))


def k_step_rmse(model, d, k=10, j=6):
    """Roll the model k steps from every start inside an episode, feeding its own predictions."""
    errs = []
    for e in np.unique(d["ep"]):
        idx = np.flatnonzero(d["ep"] == e)
        S, A, S1 = d["S"][idx], d["A"][idx], d["S1"][idx]
        starts = np.arange(0, len(idx) - k + 1)
        s = S[starts]
        for i in range(k):
            s = model.predict(s, A[starts + i])
        errs.append((s[:, :j] - S1[starts + k - 1, :j]) ** 2)
    return float(np.sqrt(np.concatenate(errs).mean()))
