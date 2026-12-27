"""ACTLite with two extra outputs that predict the future, used only by the training loss (slice 11).

The policy inside stays a plain ACTLite: `model.act` is what is saved and evaluated.
"""
import numpy as np
import torch
import torch.nn as nn

from so_arm100_il.data import FrameDataset, STATE_DIM, compute_stats, split_episodes
from so_arm100_il.models import ACTLite, masked_l1

GRID = (12, 16)
MIN_CELL_SD = 0.01
ARMS = {"none": (0.0, 0.0), "image": (0.5, 0.0), "state": (0.0, 0.5)}      # loss weights (image, state)


def coarse(images):
    """uint8 (T, 3, H, W) -> float32 (T, 3 * 12 * 16), each cell the mean of its pixels in [0, 1]."""
    t, c, h, w = images.shape
    gh, gw = GRID
    return images.reshape(t, c, gh, h // gh, gw, w // gw).mean((3, 5)).reshape(t, -1).astype(np.float32) / 255.0


class FuturePolicy(nn.Module):
    """The decoder output of the last action query also feeds one linear layer per future target."""

    def __init__(self, chunk=20):
        super().__init__()
        self.act = ACTLite(chunk=chunk)
        self.act.init_kwargs = {"chunk": chunk}
        d = self.act.out.in_features
        self.image_head = nn.Linear(d, 3 * GRID[0] * GRID[1])
        self.state_head = nn.Linear(d, STATE_DIM)
        self.act.out.register_forward_pre_hook(self._keep)

    def _keep(self, _, args):
        self._last = args[0][:, -1]

    def forward(self, state, image):
        actions = self.act(state, image)
        last, self._last = self._last, None
        return actions, self.image_head(last), self.state_head(last)


def future_targets(episodes, stats, cell_mean, cell_sd, k):
    """Per frame t: normalised coarse image and state at t + k, and whether that frame exists."""
    img, st, ok = [], [], []
    for e in episodes:
        T = len(e)
        j = np.minimum(np.arange(T) + k, T - 1)
        img.append(((coarse(e.image) - cell_mean) / cell_sd)[j])
        st.append(((e.state - stats.state_mean) / stats.state_std)[j])
        ok.append(np.arange(T) + k < T)
    return [torch.from_numpy(np.concatenate(x)) for x in (img, st, ok)]


def l1(pred, target, ok, cells=None):
    """Mean absolute error over the frames that have a future (and over the image cells that move)."""
    err = (pred - target).abs()
    if cells is not None:
        err = err[:, cells]
    return (err.mean(1) * ok).sum() / ok.sum().clamp(min=1)


class _Data:
    def __init__(self, episodes, stats, cell_mean, cell_sd, k):
        self.frames = FrameDataset(episodes, stats, chunk=k)
        self.future = future_targets(episodes, stats, cell_mean, cell_sd, k)

    def batch(self, i, device):
        f = self.frames
        return [x[i].to(device) for x in (f.state, f.image, f.action, f.mask, *self.future)]


def _losses(model, b, cells):
    state, image, action, pad, img_f, st_f, ok = b
    a, i, s = model(state, image)
    return masked_l1(a, action, pad), l1(i, img_f, ok, cells), l1(s, st_f, ok)


def train(episodes, arm, seed, epochs=30, chunk=20, batch_size=64, lr=1e-3, device="cpu", log=print):
    """Settings as so_arm100_il.training.train; returns (model on the CPU, stats, history)."""
    w_img, w_state = ARMS[arm]
    torch.manual_seed(seed)
    tr_idx, va_idx = split_episodes(len(episodes), 0.2, seed)
    tr, va = [episodes[i] for i in tr_idx], [episodes[i] for i in va_idx]
    stats = compute_stats(tr)
    c = np.concatenate([coarse(e.image) for e in tr])
    cell_mean, cell_sd = c.mean(0), c.std(0)
    cells = torch.from_numpy(cell_sd > MIN_CELL_SD).to(device)
    cell_sd = np.maximum(cell_sd, MIN_CELL_SD)
    d_tr, d_va = (_Data(x, stats, cell_mean, cell_sd, chunk) for x in (tr, va))
    model = FuturePolicy(chunk).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        order, tot = torch.randperm(len(d_tr.frames)), 0.0
        for i in order.split(batch_size):
            la, li, ls = _losses(model, d_tr.batch(i, device), cells)
            opt.zero_grad(set_to_none=True)
            (la + w_img * li + w_state * ls).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += la.item() * len(i)
        sched.step()
        history.append({"epoch": ep, "train_action_l1": tot / len(order), **validate(model, d_va, cells, device)})
        log(f"  {arm} seed {seed} epoch {ep}: " + "  ".join(f"{k} {v:.4f}" for k, v in history[-1].items() if k != "epoch"))
    return model.to("cpu").eval(), stats, history


@torch.no_grad()
def validate(model, data, cells, device):
    model.eval()
    n, tot = len(data.frames), np.zeros(3)
    for i in torch.arange(n).split(256):
        tot += np.array([x.item() for x in _losses(model, data.batch(i, device), cells)]) * len(i)
    return dict(zip(("val_action_l1", "val_image_l1", "val_state_l1"), (tot / n).tolist()))
