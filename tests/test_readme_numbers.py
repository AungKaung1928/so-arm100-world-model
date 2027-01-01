"""README numbers (slice 1-4 sections) must match runs/*.json."""
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from so_arm100_wm import real as R  # noqa: E402
from slice5_twin_fit_overlap import PICKPLACE_OFFSETS  # noqa: E402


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
    assert f"MLP 1-step 1.84 before, {m(r['mlp']['one_step'])} now" in readme
    # every ± in this file is np.std (divided by N); the page has to say so, with the factor for 3 seeds
    assert f"divided by N; for 3 seeds the N − 1 version is {np.std([0, 1, 2], ddof=1) / np.std([0, 1, 2]):.2f} times larger" in readme


def _ee(rows_per_seed):
    return np.array([[r["ee_err_m"] for r in run] for run in rows_per_seed]) * 1e3


def test_readme_slice3_matches_json():
    d = json.loads((ROOT / "runs/slice3_mpc.json").read_text())
    readme = (ROOT / "README.md").read_text()
    names = {"slew": "scripted joint slew (expert's own move)", "mpc_ens": "CEM-MPC, 5-MLP ensemble",
             "mpc_linear": "CEM-MPC, linear model"}
    for key, name in names.items():
        runs = d["results"][key]
        ee = _ee(runs)
        ms = np.mean([r["ms_per_step"] for run in runs for r in run])
        t = "-" if key == "slew" else f"{ms:.1f} ms/step"
        row = (f"| {name} | {int((ee < 20).sum())}/{ee.size} | {np.median(ee):.1f} mm "
               f"| {ee.max():.1f} mm | {t} |")
        assert row in readme, row
    assert f"`python scripts/slice3.py`, {d['wall_s']:.0f} s, 4 threads" in readme


def test_readme_slice4_matches_json():
    d = json.loads((ROOT / "runs/slice4_friction.json").read_text())
    readme = (ROOT / "README.md").read_text()
    m = lambda v: f"{1e3 * v:.2f}"
    for f, r in d["results"].items():
        ok = [f"{int((_ee(r[c]) < 20).sum())}/{_ee(r[c]).size}" for c in ("slew", "mpc_ens", "mpc_linear")]
        row = (f"| {f} | {m(r['one_step_ens'])} / {m(r['one_step_linear'])} | {m(r['err_median'])} "
               f"| {m(r['dis_median'])} | {' / '.join(ok)} |")
        assert row in readme, row
    # the stated finding: error rises under x2 friction, disagreement does not
    x1, x2 = d["results"]["x1"], d["results"]["x2"]
    assert x2["err_median"] > 1.4 * x1["err_median"] and x2["dis_median"] <= x1["dis_median"]
    assert f"`python scripts/slice4.py`, {d['wall_s']:.0f} s, 4 threads" in readme


def test_readme_slice5_matches_json():
    d = json.loads((ROOT / "runs/slice5_real.json").read_text())
    readme = (ROOT / "README.md").read_text()
    r = d["results"]
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    for name, label in [("zero", "zero (s' = s)"), ("linear", "linear"), ("mlp", "MLP")]:
        w = f"| {label} | {f(r[name]['one_step'])} | {f(r[name]['k10'])} |"
        assert w in readme, w
    assert f"{d['rows']:,} transitions in {d['episodes']} episodes" in readme
    lin, mlp = r["linear"], r["mlp"]
    ratio = lambda k: np.mean(mlp[k]) / np.mean(lin[k])
    assert ratio("one_step") < 1 < ratio("k10")  # the MLP wins at 1 step, not at 10
    assert (f"{100 * (1 - ratio('one_step')):.0f} % below linear at 1 step, but {100 * (ratio('k10') - 1):.0f} % above it "
            f"at 10 steps ({np.mean(mlp['k10']):.3f} vs {np.mean(lin['k10']):.3f} deg)") in readme
    wins = int((np.array(lin["k10"]) < mlp["k10"]).sum())
    assert 0 < wins < len(lin["k10"]) and f"Linear is lower in {wins} of {len(lin['k10'])} seeds" in readme
    # each split holds test_eps distinct episodes
    assert all(len(set(t)) == d["args"]["test_eps"] for t in d["test_episodes"])


OFFSET_SETS = ("rest", "middle")      # so_arm100_wm.real.LIKELIER_OFFSETS


def _run(name):
    return json.loads((ROOT / f"runs/{name}.json").read_text())


def test_readme_slice5_transfer_matches_json():
    runs = [_run("slice5_transfer")] + [_run(f"slice5_transfer_{o}") for o in OFFSET_SETS]
    readme = (ROOT / "README.md").read_text()
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    for name, label in [("zero", "zero (s' = s)"), ("sim linear", "sim-trained linear"),
                        ("sim MLP", "sim-trained MLP"), ("real linear", "real-trained linear"),
                        ("real MLP", "real-trained MLP")]:
        cells = [d["results"][name] for d in runs]
        w = f"| {label} | " + " | ".join(f"{f(c['one_step'])} / {f(c['k10'])}" for c in cells) + " |"
        assert w in readme, w
    k = lambda d, n: np.mean(d["results"][n]["k10"])
    old, new = runs[0], runs[1:]
    assert f"({k(old, 'sim MLP'):.2f} vs {k(old, 'zero'):.2f} deg) and that the best model in sim is the worst" in readme
    below = [round(100 * (1 - k(d, "sim MLP") / k(d, "zero"))) for d in new]
    assert f"the sim-trained MLP is {below[0]} % or {below[1]} % below no motion ({k(new[0], 'sim MLP'):.2f} and " \
           f"{k(new[1], 'sim MLP'):.2f} vs {k(new[0], 'zero'):.2f} deg), in all 3 seeds" in readme
    for d in new:
        r = {n: np.array(v["k10"]) for n, v in d["results"].items()}
        assert (r["sim MLP"] < r["zero"]).all() and (r["sim linear"] < r["sim MLP"]).all()
        assert (r["real MLP"] < r["real linear"]).all()
    assert "at {:.1f}x and {:.1f}x the error of the real-trained MLP".format(*(k(d, "sim MLP") / k(d, "real MLP") for d in new)) in readme
    assert "({:.2f} and {:.2f} deg)".format(*(k(d, "sim linear") for d in new)) in readme
    assert f"{100 * old['real_action_clipped_frac']:.1f} % of real action entries" in readme
    assert f"the MLP is {100 * (1 - k(old, 'real MLP') / k(old, 'real linear')):.0f} % below linear at 10 steps in all 3 seeds" in readme


def test_readme_slice5_coverage_matches_json():
    readme = (ROOT / "README.md").read_text()
    assert _run("slice5_transfer")["coverage"]["real_rows_inside_all"] == 0.0 and "With the fitted offsets it was 0 %" in readme
    new = [_run(f"slice5_transfer_{o}") for o in OFFSET_SETS]
    assert "- Coverage: {:.0f} % (`rest`) and {:.0f} % (`middle`) of the real rows".format(
        *(100 * d["coverage"]["real_rows_inside_all"] for d in new)) in readme
    sim, real = ([w["inside"] for d in new for w in d["k10_inside_outside_sim_range"][n]] for n in ("sim MLP", "real MLP"))
    ratio = np.array(sim) / real
    assert (f"still at {min(sim):.2f} to {max(sim):.2f} deg, {ratio.min():.1f} to {ratio.max():.1f} times the real-trained MLP "
            "on the same windows (2 offset sets x 3 seeds)") in readme


def test_readme_other_offsets_of_the_twin_match_json():
    readme = (ROOT / "README.md").read_text()
    k = lambda d, n: f"{np.mean(d['results'][n]['k10']):.3f}"
    for name, linear in [("slice5_twin", "the twin linear model"), ("slice5_twin_pickplace", "the twin linear model")]:
        a, b = (_run(f"{name}_{o}") for o in OFFSET_SETS)
        assert f"the twin MLP is at {k(a, 'twin MLP')} and {k(b, 'twin MLP')} deg" in readme
        assert f"{linear} at {k(a, 'twin linear')} and {k(b, 'twin linear')}" in readme
        assert a["fitted"] == b["fitted"] == _run(name)["fitted"]                       # only the offsets differ
    o = [_run(f"slice5_twin_fit_overlap_{x}")["results"] for x in OFFSET_SETS]
    u = lambda r, d, n="twin MLP": np.mean(r[d][n]["unseen"])
    assert (f"at {u(o[0], 'stacking'):.3f} and {u(o[1], 'stacking'):.3f} deg on stacking and {u(o[0], 'pickplace'):.3f} and "
            f"{u(o[1], 'pickplace'):.3f} on pick-place") in readme
    assert all(u(r, d) > u(r, d, "real MLP") for r in o for d in r)


def test_offset_sets_of_the_run_files():
    for o in OFFSET_SETS:
        want = R.LIKELIER_OFFSETS[o].tolist()
        for name in ("slice5_transfer", "slice5_twin", "slice9_same_episodes"):
            assert _run(f"{name}_{o}")["offset_deg"] == want
        assert _run(f"slice5_twin_pickplace_{o}")["offset_deg"] == PICKPLACE_OFFSETS[o]


def test_readme_slice5_twin_servo_refit_matches_json():
    readme = (ROOT / "README.md").read_text()
    k = lambda f, m: np.mean(_run(f)["results"][m]["k10"])
    rmse = lambda f: _run(f)["twin_vs_real_state_rmse_deg"]
    s, p = "slice5_twin_middle", "slice5_twin_pickplace_middle"
    assert f"{rmse(s + '_servo'):.2f} deg RMSE instead of {rmse(s):.2f}." in readme
    assert (f"MLP {k(s + '_servo', 'twin MLP'):.3f} vs {k('slice5_real', 'mlp'):.3f} deg, "
            f"linear {k(s + '_servo', 'twin linear'):.3f} vs {k('slice5_real', 'linear'):.3f}.") in readme
    assert (f"{rmse(p + '_servo'):.2f} deg RMSE instead of {rmse(p):.2f}, twin MLP {k(p + '_servo', 'twin MLP'):.3f} "
            f"and twin linear {k(p + '_servo', 'twin linear'):.3f} deg at 10 steps") in readme
    for f, real in ((s, "slice5_real"), (p, "slice5_real_pickplace")):
        assert k(f + "_servo", "twin MLP") > k(real, "mlp") and k(f + "_servo", "twin linear") > k(real, "linear")


def test_readme_slice5_twin_matches_json():
    t = json.loads((ROOT / "runs/slice5_twin.json").read_text())
    real = json.loads((ROOT / "runs/slice5_real.json").read_text())["results"]
    readme = (ROOT / "README.md").read_text()
    r = t["results"]
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    for name, label in [("twin linear", "MuJoCo twin, linear"), ("twin MLP", "MuJoCo twin, MLP")]:
        w = f"| {label} | {f(r[name]['one_step'])} | {f(r[name]['k10'])} |"
        assert w in readme, w
    m = lambda d, k: np.mean(d["mlp" if d is real else "twin MLP"][k])
    assert f"{round(100 * (m(r, 'k10') / m(real, 'k10') - 1))} % above the real-trained one at 10 steps " \
           f"({m(r, 'k10'):.3f} vs {m(real, 'k10'):.3f} deg)" in readme
    assert f"1-step error is {round(100 * (m(r, 'one_step') / m(real, 'one_step') - 1))} % higher" in readme
    assert f"differ by {t['twin_vs_real_state_rmse_deg']:.2f} deg RMSE" in readme


def test_readme_slice5_twin_fit_overlap_matches_json():
    o = json.loads((ROOT / "runs/slice5_twin_fit_overlap.json").read_text())["results"]
    readme = (ROOT / "README.md").read_text()
    for name, label, twin_file, real_file in [("stacking", "stacking", "slice5_twin", "slice5_real"),
                                              ("pickplace", "pick-place", "slice5_twin_pickplace", "slice5_real_pickplace")]:
        r = o[name]
        published = [json.loads((ROOT / f"runs/{f}.json").read_text())["results"] for f in (twin_file, real_file)]
        assert np.allclose(r["twin MLP"]["all"], published[0]["twin MLP"]["k10"])
        assert np.allclose(r["real MLP"]["all"], published[1]["mlp"]["k10"])
        t, m = np.mean(r["twin MLP"]["unseen"]), np.mean(r["real MLP"]["unseen"])
        assert f"{t:.3f} vs {m:.3f} deg on {label} ({round(100 * (t / m - 1))} % above)" in readme
    n = o["stacking"]["fit_episodes_in_test"] + o["pickplace"]["fit_episodes_in_test"]
    assert f"{min(n)} to {max(n)} of the 12 test episodes" in readme


def test_readme_slice5_pickplace_matches_json():
    r = json.loads((ROOT / "runs/slice5_real_pickplace.json").read_text())
    t = json.loads((ROOT / "runs/slice5_twin_pickplace.json").read_text())
    readme = (ROOT / "README.md").read_text()
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    R, T = r["results"], t["results"]
    for label, d in [("real, zero (s' = s)", R["zero"]), ("real, linear", R["linear"]), ("real, MLP", R["mlp"]),
                     ("MuJoCo twin, linear", T["twin linear"]), ("MuJoCo twin, MLP", T["twin MLP"])]:
        w = f"| {label} | {f(d['one_step'])} | {f(d['k10'])} |"
        assert w in readme, w
    inc = round(100 * (np.mean(T["twin MLP"]["k10"]) / np.mean(R["mlp"]["k10"]) - 1))
    assert f"twin-trained MLP is {inc} % above the real-trained one" in readme
    assert f"({r['rows']:,} transitions, {r['episodes']} episodes)" in readme
    assert f"differ by {t['twin_vs_real_state_rmse_deg']:.2f} deg RMSE, lower than on stacking" in readme
    assert t["offset_deg"] == [-17.622, -39.892, 36.525, -54.88, -89.912]
    lin, mlp = np.mean(R["linear"]["one_step"]), np.mean(R["mlp"]["one_step"])
    assert lin < mlp and f"slightly better than the MLP here ({lin:.3f} vs {mlp:.3f} deg)" in readme
    lin, mlp = R["linear"]["k10"], R["mlp"]["k10"]
    assert (np.array(lin) < mlp).all() and "in all 3 seeds" in readme
    assert (f"at 10 steps the MLP is {100 * (np.mean(mlp) / np.mean(lin) - 1):.0f} % above it "
            f"({np.mean(mlp):.3f} vs {np.mean(lin):.3f} deg)") in readme
    assert (np.array(T["twin linear"]["k10"]) < T["twin MLP"]["k10"]).all()  # "rank the same way"
    stack = [json.loads((ROOT / f"runs/{f}.json").read_text())["results"] for f in ("slice5_twin", "slice5_real")]
    assert inc > 100 * (np.mean(stack[0]["twin MLP"]["k10"]) / np.mean(stack[1]["mlp"]["k10"]) - 1)  # "a larger gap"


def test_readme_slice6_matches_json():
    e = json.loads((ROOT / "runs/slice6_export.json").read_text())
    c = json.loads((ROOT / "runs/slice6_cpp.json").read_text())
    readme = (ROOT / "README.md").read_text()
    R = c["runs"]
    p50, p99 = [r["p50_us"] for r in R], [r["p99_us"] for r in R]
    assert all(r["max_abs_deg"] < 1e-3 for r in R)
    for w in [f"{e['params']:,} parameters, {round(e['onnx_bytes'] / 1000)} kB",
              f"| {max(r['max_abs_deg'] for r in R):.3g} deg |",
              f"| {min(p50):.1f}-{max(p50):.1f} µs |", f"| {min(p99):.1f}-{max(p99):.1f} µs |",
              f"p99 moved {round(max(p99) / min(p99))}x between runs"]:
        assert w in readme, w


def test_readme_slice7_matches_json():
    d = json.loads((ROOT / "runs/slice7_dr_ensemble.json").read_text())
    readme = (ROOT / "README.md").read_text()
    A, B = d["results"]["A_nominal"], d["results"]["B_friction_members"]
    m = lambda v: f"{1e3 * v:.2f}"
    for f in ["x0.5", "x1", "x2", "x4"]:
        a, b = A[f], B[f]
        w = (f"| {f} | {m(a['one_step'])} / {m(b['one_step'])} | {m(a['err_median'])} / {m(b['err_median'])} "
             f"| {m(a['dis_median'])} / {m(b['dis_median'])} | {a['spearman']:.2f} / {b['spearman']:.2f} |")
        assert w in readme, w
    # the claim: B's disagreement stays flat (within 10 %) while its error grows > 2x
    assert abs(B["x4"]["dis_median"] / B["x1"]["dis_median"] - 1) < 0.1
    assert B["x4"]["err_median"] / B["x1"]["err_median"] > 2
    assert f"{B['x4']['err_median'] / B['x1']['err_median']:.1f}x its x1 value" in readme


def test_readme_slice8_matches_json():
    d = json.loads((ROOT / "runs/slice8_residual_detector.json").read_text())
    readme = (ROOT / "README.md").read_text()
    R = d["results"]
    m = lambda v: f"{1e3 * v:.2f}"
    for f in ["x0.5", "x1", "x2", "x4"]:
        r = R[f]
        w = f"| {f} | {100 * r['alarm_rate']:.1f} % | {m(r['score_median'])} | {r['episode_alarms']}/{r['episodes']} |"
        assert w in readme, w
    assert f"95th pct = {m(d['threshold'])} mrad" in readme and f"episode median > {m(d['threshold_episode'])} mrad" in readme
    # the claims: window alarms flat 5-7 %, episode median flags all of x2 and x4
    assert all(0.05 <= R[f]["alarm_rate"] < 0.075 for f in R)
    assert R["x2"]["episode_alarms"] == R["x2"]["episodes"] == R["x4"]["episode_alarms"]
    steps = R["x1"]["windows"] // R["x1"]["episodes"] + d["args"]["W"] - 1
    assert f"a whole episode ({steps} steps, {steps / 20:g} s at 20 Hz)" in readme
    pa = lambda f, T: R[f]["prefix_alarms"][T]
    w = (f"x2 is flagged in {pa('x2', '25')} / {pa('x2', '50')} / {pa('x2', '100')} of 10 episodes and x4 in "
         f"{pa('x4', '25')} / {pa('x4', '50')} / {pa('x4', '100')}, with {pa('x1', '100')} false alarms")
    assert w in readme, w
    assert all(d["threshold_prefix"][T] > 1.8 * d["threshold_episode"] for T in ("25", "50", "100"))  # "about twice"
    det = lambda f: [x for x in R[f]["cusum_delays"] if x is not None]
    x2, x4 = det("x2"), det("x4")
    w = (f"x4 flagged in {len(x4)}/10 episodes after {min(x4)}-{max(x4)} steps (median {np.median(x4):g}, "
         f"{np.median(x4) / 20:.1f} s), x2 in {len(x2)}/10 after {min(x2)}-{max(x2)} steps, "
         f"{len(det('x1'))} false alarms at x1")
    assert w in readme, w
    assert len(x2) < R["x2"]["episode_alarms"]  # "weaker than the episode median for x2"


def test_readme_slice8_real_matches_json():
    d = json.loads((ROOT / "runs/slice8_real.json").read_text())
    readme = (ROOT / "README.md").read_text()
    for w in [f"held-out stacking episodes ({d['threshold']:.3f} deg)",
              f"Other {d['stacking_episodes']} held-out stacking episodes: {d['stacking_false_alarms']} flagged "
              f"(median residual {np.median(d['stacking_heldout_medians']):.2f} deg)",
              f"{d['pickplace_flagged']}/{d['pickplace_episodes']} flagged "
              f"(median residual {np.median(d['pickplace_medians']):.2f} deg)"]:
        assert w in readme, w
    assert d["threshold"] == max(d["calibration_medians"])


def test_readme_slice9_matches_json():
    d = json.loads((ROOT / "runs/slice9_finetune.json").read_text())
    readme = (ROOT / "README.md").read_text()
    R = d["results"]
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    assert f"| 0 (twin only, from the commands of all 43 training episodes) | - | {f(R['twin_only']['k10'])} |" in readme
    for n in ["2", "5", "10", "43"]:
        w = f"| {n} | {f(R['scratch'][n]['k10'])} | {f(R['twin_finetuned'][n]['k10'])} |"
        assert w in readme, w
    k = lambda name, n: np.mean(R[name][n]["k10"])
    t = np.mean(R["twin_only"]["k10"])
    assert t < k("scratch", "10")  # the twin of 43 episodes' commands, not a model without real data
    assert all(k("twin_finetuned", n) > t for n in ["2", "5", "10"])  # fine-tuning on few episodes hurts
    assert k("twin_finetuned", "43") < k("scratch", "43")
    assert f"({round(100 * (1 - k('twin_finetuned', '43') / k('scratch', '43')))} % lower)" in readme
    lin = json.loads((ROOT / "runs/slice5_real.json").read_text())["results"]["linear"]["k10"]  # same splits
    ft = R["twin_finetuned"]["43"]["k10"]
    assert k("scratch", "43") > np.mean(lin)
    assert (f"on the same 43 episodes ({np.mean(lin):.3f}), the MLP from scratch is worse and the fine-tuned one is "
            f"{100 * (1 - np.mean(ft) / np.mean(lin)):.0f} % better, in {(np.array(ft) < lin).sum()} of 3 seeds") in readme


def test_readme_slice9_same_episodes_matches_json():
    readme = (ROOT / "README.md").read_text()
    runs = [_run(f"slice9_same_episodes_{o}")["results"] for o in ("fitted", *OFFSET_SETS)]
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    old = _run("slice9_finetune")["results"]
    for n, wins in [("2", 0), ("5", 3), ("10", 1), ("43", 0)]:       # seeds in which the twin is better, as the text says
        scratch = runs[0]["scratch"][n]
        assert np.allclose(scratch, old["scratch"][n]["k10"])        # the same models as in slice 9
        w = f"| {n} | {f(scratch)} | " + " | ".join(f(r["twin_same_episodes"][n]) for r in runs) + " |"
        assert w in readme, w
        for r in runs:
            assert (np.array(r["twin_same_episodes"][n]) < r["scratch"][n]).sum() == wins
    assert "worse at N = 2 and at N = 43 (all 3 seeds), better at N = 5 (all 3 seeds), level at N = 10 (better in 1 of 3 seeds)" in readme


def test_readme_slice9_lr_matches_json():
    d = json.loads((ROOT / "runs/slice9_finetune_lr1e-4.json").read_text())["results"]
    base = json.loads((ROOT / "runs/slice9_finetune.json").read_text())["results"]
    readme = (ROOT / "README.md").read_text()
    k = lambda r, n: np.mean(r["twin_finetuned"][n]["k10"])
    t = np.mean(base["twin_only"]["k10"])
    assert f"({k(d, '2'):.3f} / {k(d, '5'):.3f} / {k(d, '10'):.3f} for N = 2 / 5 / 10)" in readme
    assert f"at N = 43 it is worse ({k(d, '43'):.3f})" in readme
    assert all(k(d, n) < k(base, n) for n in ["2", "5", "10"]) and k(d, "43") > k(base, "43")
    assert all(k(d, n) > t for n in ["2", "5"])  # worse than the twin alone at N = 2, 5
    sd = np.std(d["twin_finetuned"]["10"]["k10"])
    assert abs(k(d, "10") - t) < sd and f"({k(d, '10'):.3f} vs {t:.3f}, inside the seed spread)" in readme


def test_readme_slice9_last_layer_matches_json():
    d = json.loads((ROOT / "runs/slice9_finetune_last_layer.json").read_text())["results"]
    base = json.loads((ROOT / "runs/slice9_finetune.json").read_text())["results"]
    readme = (ROOT / "README.md").read_text()
    k = lambda n: np.mean(d["twin_finetuned"][n]["k10"])
    t = np.mean(base["twin_only"]["k10"])
    sd = np.std(d["twin_finetuned"]["10"]["k10"])
    assert (f"{k('2'):.3f} / {k('5'):.3f} / {k('10'):.3f} for N = 2 / 5 / 10, so still worse than the twin alone "
            f"at 2 and 5 and level with it at 10 (± {sd:.3f} across seeds); {k('43'):.3f} at N = 43") in readme
    assert k("2") > t and k("5") > t and abs(k("10") - t) < sd
    assert k("43") > np.mean(base["twin_finetuned"]["43"]["k10"])


def test_readme_slice9_300_steps_matches_json():
    d = json.loads((ROOT / "runs/slice9_finetune_300steps.json").read_text())["results"]
    readme = (ROOT / "README.md").read_text()
    k = lambda n: np.mean(d["twin_finetuned"][n]["k10"])
    assert f"{k('2'):.3f} / {k('5'):.3f} / {k('10'):.3f} for N = 2 / 5 / 10. None of the three variants" in readme
    t = np.mean(d["twin_only"]["k10"])
    for f in ["slice9_finetune_lr1e-4", "slice9_finetune_last_layer", "slice9_finetune_300steps"]:
        r = json.loads((ROOT / f"runs/{f}.json").read_text())["results"]["twin_finetuned"]
        sd = lambda n: np.std(r[n]["k10"])
        # "none beats the twin alone": no variant is better by more than its seed spread
        assert all(np.mean(r[n]["k10"]) > t - sd(n) for n in ["2", "5", "10"]), f


def test_readme_finding_sentences_match_json():
    """The sentences under the tables repeat table numbers in their own words: tie those to the run files too."""
    load = lambda name: json.loads((ROOT / f"runs/{name}.json").read_text())
    readme = (ROOT / "README.md").read_text()
    m = lambda v: f"{1e3 * v:.2f}"
    want = []

    s1, s2 = load("slice1"), load("slice2_ensemble")
    want += [f"the rerun in `runs/slice1.json` took {s1['wall_s']:.0f} s",
             f"`python scripts/slice2.py`, {s2['wall_s']:.0f} s, {s2['torch_threads']} threads"]

    s3 = load("slice3_mpc")["results"]
    ok = lambda runs: f"{int((_ee(runs) < 20).sum())}/{_ee(runs).size}"
    ms = lambda runs: np.mean([r["ms_per_step"] for run in runs for r in run])
    want.append(f"({ok(s3['mpc_ens'])} vs {ok(s3['mpc_linear'])}, n = {_ee(s3['mpc_ens']).size} each), "
                f"at {ms(s3['mpc_ens']) / ms(s3['mpc_linear']):.0f}x the planning time")

    s4 = load("slice4_friction")["results"]
    x1, x2, ood = s4["x1"], s4["x2"], s2["ood"]
    tasks = sorted(ood[t]["dis_median"] for t in ("push:red", "reach:red"))
    want += [f"by {100 * (x2['err_median'] / x1['err_median'] - 1):.0f} % ({m(x1['err_median'])} to {m(x2['err_median'])} mrad)",
             f"does not rise ({m(x1['dis_median'])} to {m(x2['dis_median'])})",
             f"unlike the unseen tasks in slice 2 ({m(tasks[0])}-{m(tasks[1])})",
             f"{ok(x1['mpc_ens'])} here vs {ok(s3['mpc_ens'])} there for the ensemble MPC"]
    # why they differ: slice 4 restarts the planner's random stream per episode, so only episode 0 of a seed is the same
    for c in ("mpc_ens", "mpc_linear"):
        for one_stream, restarted in zip(s3[c], x1[c]):
            same = [a["ee_err_m"] == b["ee_err_m"] for a, b in zip(one_stream, restarted)]
            assert same[0] and not any(same[1:])
    want.append("slice 3 draws one stream per planner seed across the 20 episodes, slice 4 restarts the stream in every episode")

    s7 = load("slice7_dr_ensemble")["results"]
    A, B = s7["A_nominal"], s7["B_friction_members"]
    want += [f"({m(B['x1']['dis_median'])} vs {m(A['x1']['dis_median'])} mrad at x1)",
             f"while the disagreement stays at {m(B['x4']['dis_median'])}",
             f"(Spearman {A['x4']['spearman']:.2f} / {B['x4']['spearman']:.2f})"]

    p = load("slice8_residual_detector")["threshold_prefix"]
    want.append(f"same prefix: {m(p['25'])} / {m(p['50'])} / {m(p['100'])} mrad)")

    s9 = load("slice9_finetune")["results"]
    k = lambda name, n: np.mean(s9[name][n]["k10"])
    mlp5 = np.mean(load("slice5_real")["results"]["mlp"]["k10"])
    want += [f"the twin model with no real data ({np.mean(s9['twin_only']['k10']):.3f}) beats a model trained from scratch on 10 "
             f"real episodes ({k('scratch', '10'):.3f}). The twin is not without real data",
             f"fine-tuning is best: {k('twin_finetuned', '43'):.3f} vs {k('scratch', '43'):.3f} from scratch",
             f"is below slice 5's {mlp5:.3f}"]
    offsets = load("slice5_twin_pickplace")["offset_deg"]
    want.append("(`--offsets " + " ".join(f"{v:g}" for v in offsets) + "`")
    assert k("scratch", "43") < mlp5
    for w in want:
        assert w in readme, w
