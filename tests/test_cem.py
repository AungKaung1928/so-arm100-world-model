import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from slice3 import cem


class Integrator:   # known dynamics: joint positions move 0.05 rad per unit action
    def predict(self, S, A):
        S = S.copy()
        S[:, :6] += 0.05 * A
        return S


def test_cem_first_action_points_at_goal():
    goal = np.array([0.2, -0.2, 0.2, -0.2, 0.2, -0.2])
    a = cem([Integrator()], np.zeros(18), goal, np.random.default_rng(0),
            H=4, pop=64, elites=8, iters=3, lam=0.0)
    assert np.all(np.sign(a) == np.sign(goal)) and np.abs(a).min() > 0.3   # 3 iterations: 0.45-0.89 of the optimal 1.0


def test_cem_at_goal_does_not_push_away():
    a = cem([Integrator()], np.zeros(18), np.zeros(6), np.random.default_rng(0),
            H=4, pop=64, elites=8, iters=3, lam=0.0)
    assert np.abs(a).max() < 0.5
