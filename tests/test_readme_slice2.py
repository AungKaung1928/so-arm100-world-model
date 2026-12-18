"""README slice-2 numbers must match runs/slice2_ensemble.json."""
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
