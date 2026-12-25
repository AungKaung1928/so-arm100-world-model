"""Delta models s' = s + f(s, a). Inputs and outputs are standardised on the training set."""
import numpy as np
import torch
from torch import nn


class _Norm:
    def fit(self, S, A, S1):
        X, Y = np.hstack([S, A]), S1 - S
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        return (X - self.xm) / self.xs, (Y - self.ym) / self.ys


class ZeroModel:
    """s' = s. The floor every model must beat."""
    def fit(self, S, A, S1): return self
    def predict(self, S, A): return np.array(S, dtype=float)


class LinearModel(_Norm):
    """Least squares on [s, a, 1] -> standardised delta."""
    def fit(self, S, A, S1):
        X, Y = super().fit(S, A, S1)
        X1 = np.hstack([X, np.ones((len(X), 1))])
        self.W = np.linalg.lstsq(X1, Y, rcond=None)[0]
        return self

    def predict(self, S, A):
        X = (np.hstack([S, A]) - self.xm) / self.xs
        Y = np.hstack([X, np.ones((len(X), 1))]) @ self.W
        return S + Y * self.ys + self.ym


class MLPModel(_Norm):
    def __init__(self, hidden=256, layers=2, epochs=60, batch=256, lr=1e-3, seed=0):
        self.cfg = dict(hidden=hidden, layers=layers, epochs=epochs, batch=batch, lr=lr, seed=seed)

    def fit(self, S, A, S1):
        X, Y = super().fit(S, A, S1)
        c = self.cfg
        torch.manual_seed(c["seed"])
        dims = [X.shape[1]] + [c["hidden"]] * c["layers"]
        mods = []
        for i, o in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(i, o), nn.SiLU()]
        self.net = nn.Sequential(*mods, nn.Linear(dims[-1], Y.shape[1])).double()
        opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"])
        Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
        g = torch.Generator().manual_seed(c["seed"])
        for _ in range(c["epochs"]):
            for idx in torch.randperm(len(Xt), generator=g).split(c["batch"]):
                loss = ((self.net(Xt[idx]) - Yt[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def predict(self, S, A):
        X = (np.hstack([S, A]) - self.xm) / self.xs
        Y = self.net(torch.from_numpy(X)).numpy()
        return S + Y * self.ys + self.ym


def rollout_starts(ep, horizon):
    """Row indices from which `horizon` consecutive rows stay inside one episode (rows are in time order)."""
    ep = np.asarray(ep)
    i = np.arange(len(ep) - horizon + 1)
    return i[ep[i] == ep[i + horizon - 1]]


class RolloutMLP(MLPModel):
    """The same MLP trained on its own `horizon`-step rollout: the loss is the standardised error of every
    step of an open-loop rollout from a real state, so the model sees the inputs it produces itself."""
    def __init__(self, horizon=10, **kw):
        super().__init__(**kw)
        self.horizon = horizon

    def fit(self, S, A, S1, ep):
        _Norm.fit(self, S, A, S1)
        c, h = self.cfg, self.horizon
        torch.manual_seed(c["seed"])
        dims = [S.shape[1] + A.shape[1]] + [c["hidden"]] * c["layers"]
        mods = []
        for i, o in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(i, o), nn.SiLU()]
        self.net = nn.Sequential(*mods, nn.Linear(dims[-1], S.shape[1])).double()
        opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"])
        St, At, S1t = (torch.from_numpy(np.asarray(v, float)) for v in (S, A, S1))
        xm, xs, ym, ys = (torch.from_numpy(v) for v in (self.xm, self.xs, self.ym, self.ys))
        starts = torch.from_numpy(rollout_starts(ep, h))
        g = torch.Generator().manual_seed(c["seed"])
        for _ in range(c["epochs"]):
            for b in starts[torch.randperm(len(starts), generator=g)].split(c["batch"]):
                s, loss = St[b], 0.0
                for i in range(h):
                    s = s + self.net((torch.cat([s, At[b + i]], 1) - xm) / xs) * ys + ym
                    loss = loss + (((s - S1t[b + i]) / ys) ** 2).mean()
                opt.zero_grad(); (loss / h).backward(); opt.step()
        return self
