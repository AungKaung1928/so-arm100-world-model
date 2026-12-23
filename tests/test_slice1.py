import numpy as np
import pytest
from so_arm100_wm.data import collect, STATE_DIM, ACT_DIM
from so_arm100_wm.models import ZeroModel, LinearModel, MLPModel
from so_arm100_wm.metrics import one_step_rmse, k_step_rmse


def test_collect_shapes_and_determinism():
    a = collect("reach:red", episodes=1, seed=3)
    b = collect("reach:red", episodes=1, seed=3)
    assert a["S"].shape == (100, STATE_DIM) and a["A"].shape == (100, ACT_DIM)
    assert np.array_equal(a["S1"], b["S1"])
    # rows chain inside an episode: s'_t is s_{t+1}
    assert np.allclose(a["S1"][:-1], a["S"][1:])


def test_linear_recovers_a_linear_system():
    rng = np.random.default_rng(0)
    S, A = rng.normal(size=(500, 4)), rng.normal(size=(500, 2))
    M, B = rng.normal(size=(4, 4)) * 0.1, rng.normal(size=(2, 4))
    S1 = S + S @ M + A @ B
    m = LinearModel().fit(S, A, S1)
    assert np.abs(m.predict(S, A) - S1).max() < 1e-9


def test_k_step_of_a_perfect_model_is_zero():
    class Oracle:   # replays the next state of the matching row
        def __init__(self, d): self.lut = {r.tobytes(): s1 for r, s1 in zip(np.hstack([d["S"], d["A"]]), d["S1"])}
        def predict(self, S, A): return np.array([self.lut[r.tobytes()] for r in np.hstack([S, A])])
    d = collect("reach:red", episodes=1, seed=0)
    assert k_step_rmse(Oracle(d), d, k=5) == 0.0


@pytest.mark.parametrize("k", [3, 10])
@pytest.mark.parametrize("j, mean_sq", [(5, 6.0), (6, 55 / 6)])   # mean of 0,1,4,9,16 and of 0,1,4,9,16,25
def test_k_step_scores_exactly_the_first_j_columns(k, j, mean_sq):
    class Drift:    # column c drifts by c per step while the true state stands still: error k * c after k steps
        def predict(self, S, A): return S + np.arange(12.0)
    d = {"S": np.zeros((20, 12)), "A": np.zeros((20, 2)), "S1": np.zeros((20, 12)), "ep": np.repeat([0, 1], 10)}
    assert k_step_rmse(Drift(), d, k=k, j=j) == pytest.approx(k * np.sqrt(mean_sq))
    assert one_step_rmse(Drift(), d, j=j) == pytest.approx(np.sqrt(mean_sq))


def test_models_beat_zero_on_held_out_episodes():
    tr, te = collect("reach:red", 3, seed=0), collect("reach:red", 1, seed=1)
    zero = one_step_rmse(ZeroModel(), te)
    lin = one_step_rmse(LinearModel().fit(tr["S"], tr["A"], tr["S1"]), te)
    mlp = one_step_rmse(MLPModel(epochs=20).fit(tr["S"], tr["A"], tr["S1"]), te)
    assert lin < 0.5 * zero and mlp < 0.5 * zero
