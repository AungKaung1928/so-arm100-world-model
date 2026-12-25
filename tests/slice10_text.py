"""Slice 10 README text from the two run files (used once to write the section, and by the test)."""
import json, pathlib
import numpy as np

NAMES = [("linear", "linear"), ("mlp 1-step loss", "MLP, 1-step loss (slice 5)"), ("mlp rollout loss", "MLP, 10-step rollout loss")]


def lines(root):
    out = []
    for f in ("slice10_rollout.json", "slice10_rollout_pickplace.json"):
        d = json.loads((pathlib.Path(root) / "runs" / f).read_text())
        r = d["results"]
        m = lambda n, k: float(np.mean(r[n][k]))
        f3 = lambda n, k: f"{np.mean(r[n][k]):.3f} ± {np.std(r[n][k]):.3f}"
        for key, name in NAMES:
            out.append(f"| {name} | {f3(key + ' q', 'one_step')} | {f3(key + ' q', 'k10')} | "
                       f"{f3(key + ' q+prev', 'one_step')} | {f3(key + ' q+prev', 'k10')} |")
        ro, li, one = (m(n + " q", "k10") for n in ("mlp rollout loss", "linear", "mlp 1-step loss"))
        wins = sum(a < b for a, b in zip(r["mlp rollout loss q"]["k10"], r["linear q"]["k10"]))
        out.append(f"{100 * (1 - ro / one):.0f} % below the 1-step-loss MLP and {100 * (1 - ro / li):.0f} % below linear "
                   f"({ro:.3f} vs {one:.3f} and {li:.3f} deg, below linear in {wins} of 3 seeds)")
        out.append(f"linear {m('linear q', 'one_step'):.3f} to {m('linear q+prev', 'one_step'):.3f} deg at 1 step, "
                   f"{li:.3f} to {m('linear q+prev', 'k10'):.3f} at 10 steps; rollout MLP {ro:.3f} to "
                   f"{m('mlp rollout loss q+prev', 'k10'):.3f} at 10 steps")
        out.append(f"{d['rows']:,} rows, {d['wall_s']:.0f} s")
    return out


def horizon_lines(root):
    """Rows of the longer-rollout table (positions-only state) and the per-dataset finding."""
    out = []
    for f, name in (("slice10_horizon.json", "stacking"), ("slice10_horizon_pickplace.json", "pick-place")):
        r = json.loads((pathlib.Path(root) / "runs" / f).read_text())["results"]
        m = lambda n, k: float(np.mean(r[n + " q"][k]))
        for key, label in NAMES:
            out.append(f"| {name} | {label} | " + " | ".join(f"{m(key, k):.3f}" for k in ("k10", "k30", "k60")) + " |")
        wins = sum(a < b for a, b in zip(r["mlp rollout loss q"]["k60"], r["linear q"]["k60"]))
        out.append(f"{name}: {100 * (1 - m('mlp rollout loss', 'k60') / m('linear', 'k60')):.0f} % below linear at 60 steps "
                   f"({wins} of 3 seeds), 1-step-loss MLP at {m('mlp 1-step loss', 'k60') / m('linear', 'k60'):.1f}x linear")
    return out
