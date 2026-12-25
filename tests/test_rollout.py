"""Slice 10 pieces: rollout starts stay inside an episode, the history state is the previous row, and the
rollout-loss MLP learns a toy system."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from so_arm100_wm.metrics import k_step_rmse
from so_arm100_wm.models import RolloutMLP, ZeroModel, rollout_starts
from slice10_rollout import with_previous


def test_rollout_starts_do_not_cross_an_episode():
    ep = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2])
    assert rollout_starts(ep, 3).tolist() == [0, 1, 6]
    assert rollout_starts(ep, 1).tolist() == list(range(9))


def test_history_state_is_the_previous_row_of_the_same_episode():
    S = np.arange(12.0).reshape(6, 2)
    d = {"S": S, "A": S + 100, "S1": S + 1, "ep": np.array([0, 0, 0, 1, 1, 1])}
    q, h = with_previous(d)
    assert q["S"].tolist() == S[[1, 2, 4, 5]].tolist()            # first row of each episode dropped
    assert h["S"].tolist() == np.hstack([S[[1, 2, 4, 5]], S[[0, 1, 3, 4]]]).tolist()
    assert h["S1"].tolist() == np.hstack([q["S1"], q["S"]]).tolist() and h["A"] is not d["A"]
    assert h["ep"].tolist() == [0, 0, 1, 1]


def test_rollout_mlp_learns_a_toy_system():
    rng = np.random.default_rng(0)
    ep = np.repeat(np.arange(8), 60)
    A = rng.normal(size=(len(ep), 2))
    S = np.zeros((len(ep), 2))
    for i in range(1, len(ep)):
        S[i] = 0 if ep[i] != ep[i - 1] else 0.9 * S[i - 1] + 0.1 * A[i - 1]
    S1 = 0.9 * S + 0.1 * A
    d = {"S": S, "A": A, "S1": S1, "ep": ep}
    m = RolloutMLP(horizon=5, hidden=32, epochs=60, batch=32, seed=0).fit(S, A, S1, ep)
    assert k_step_rmse(m, d, 5, j=2) < 0.2 * k_step_rmse(ZeroModel(), d, 5, j=2)


def test_readme_slice10_matches_json():
    import pathlib
    from slice10_text import lines
    root = pathlib.Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    for line in lines(root):
        assert line in readme, line
    script = (root / "scripts/kaggle_slice10.py").read_text()
    worse = 0
    for f in ("slice10_rollout.json", "slice10_rollout_pickplace.json"):
        d = json.loads((root / "runs" / f).read_text())
        assert d["args"]["seeds"] == 3 and d["args"]["epochs"] == 30 and d["args"]["k"] == 10
        assert d["args"]["threads"] == 4 and f in script
        r = d["results"]
        worse += sum(np.mean(r[f"{m} q+prev"]["k10"]) > np.mean(r[f"{m} q"]["k10"])
                     for m in ("linear", "mlp 1-step loss", "mlp rollout loss"))
        assert all(np.mean(r[f"{m} q+prev"]["one_step"]) < np.mean(r[f"{m} q"]["one_step"])
                   for m in ("linear", "mlp 1-step loss", "mlp rollout loss"))
    assert worse == 5 and "they make 5 of the 6 cases worse" in readme


def test_readme_slice10_horizon_matches_json():
    import pathlib
    from slice10_text import horizon_lines
    root = pathlib.Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    for line in horizon_lines(root):
        assert line in readme, line
    for f in ("slice10_rollout", "slice10_rollout_pickplace"):
        old = json.loads((root / "runs" / f"{f}.json").read_text())["results"]
        new = json.loads((root / "runs" / f"{f.replace('rollout', 'horizon')}.json").read_text())
        assert new["args"]["eval_k"] == [10, 30, 60] and new["args"]["k"] == 10
        r = new["results"]
        for n in old:                                   # the rerun repeats the first run's numbers
            np.testing.assert_allclose(r[n]["k10"], old[n]["k10"], rtol=1e-9)
        for k in ("k30", "k60"):                        # the three bullets
            assert np.mean(r["mlp rollout loss q"][k]) < np.mean(r["linear q"][k]) < np.mean(r["mlp 1-step loss q"][k])
            assert np.mean(r["mlp rollout loss q+prev"][k]) > np.mean(r["linear q+prev"][k])
        grow = lambda n: np.mean(r[n]["k60"]) / np.mean(r[n]["k30"])
        assert grow("linear q") < 1.05 and grow("mlp rollout loss q") < 1.05 < grow("mlp 1-step loss q")
