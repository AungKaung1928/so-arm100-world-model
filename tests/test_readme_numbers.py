"""README numbers (slice 1 table, slice 2 section) must match runs/*.json."""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_readme_slice2_matches_json():
    d = json.loads((ROOT / "runs/slice2_ensemble.json").read_text())
    readme = (ROOT / "README.md").read_text()
    sm, em, o = d["single_members"], d["ensemble_mean"], d["ood"]
    m = lambda v: f"{1e3 * v:.2f}"
    want = [
        f"| single member, 5 seeds | {m(np.mean(sm['one_step']))} ± {m(np.std(sm['one_step']))} "
        f"| {m(np.mean(sm['k10']))} ± {m(np.std(sm['k10']))} |",
        f"| ensemble mean | {m(em['one_step'])} | {m(em['k10'])} |",
        f"Spearman rho {d['spearman_dis_vs_err']:.3f} over {d['test_rows']:,} test transitions",
        f"mean error {m(d['deciles'][0]['err_mean'])} mrad; highest: {m(d['deciles'][-1]['err_mean'])} mrad",
        f"median disagreement {m(o['in_dist']['dis_median'])} mrad in distribution, "
        f"{m(o['push:red']['dis_median'])} on `push:red`, {m(o['reach:red']['dis_median'])} on `reach:red`",
        f"{100 * o['push:red']['frac_above_in_dist_p90']:.0f} % and "
        f"{100 * o['reach:red']['frac_above_in_dist_p90']:.0f} % of their transitions",
    ]
    for w in want:
        assert w in readme, w
    # the stated limit: disagreement is smaller than the error it ranks
    for r in d["deciles"]:
        assert 0.3 <= r["dis_mean"] / r["err_mean"] <= 0.6


def test_readme_slice1_matches_json():
    d = json.loads((ROOT / "runs/slice1.json").read_text())
    readme = (ROOT / "README.md").read_text()
    r, m = d["results"], lambda v: f"{1e3 * np.mean(v):.2f}"
    s = lambda v: f"{1e3 * np.std(v):.2f}"
    for row in [f"| zero (s' = s) | {m(r['zero']['one_step'])} | {m(r['zero']['k10'])} |",
                f"| linear least squares | {m(r['linear']['one_step'])} | {m(r['linear']['k10'])} |",
                f"| {m(r['mlp']['one_step'])} ± {s(r['mlp']['one_step'])} | "
                f"{m(r['mlp']['k10'])} ± {s(r['mlp']['k10'])} |",
                f"{d['train_rows']:,} / {d['test_rows']:,} transitions"]:
        assert row in readme, row
    gain = lambda k: 100 * (1 - np.mean(r["mlp"][k]) / np.mean(r["linear"][k]))
    assert f"by {gain('one_step'):.0f} % at one step and {gain('k10'):.0f} % over a 10-step" in readme
