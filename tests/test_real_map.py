"""The real->sim map: units, timing and the delta-action identity the sim model was trained on."""
import numpy as np
from so_arm100_wm import real as R


def test_offset_and_units():
    deg = np.zeros((1, 6))
    assert np.allclose(R.to_sim_rad(deg), np.deg2rad(R.OFFSET_DEG))
    assert np.allclose(R.to_sim_rad(deg + 90.0) - R.to_sim_rad(deg), np.pi / 2)


def test_30fps_resampled_to_20hz():
    x = np.arange(31, dtype=float)[:, None]          # 1 s at 30 fps, value = frame index
    y = R.resample(x, 21)
    assert np.allclose(y[:, 0], np.arange(21) * 1.5)  # 20 Hz sample k sits at frame 1.5 k


def test_delta_action_reproduces_next_target():
    rng = np.random.default_rng(0)
    st = rng.normal(0, 0.3, (91, 6)).cumsum(0)       # slow motion: no clipping
    S, A, S1, clipped = R.episode_to_sim(st, st)
    assert clipped == 0.0
    assert np.allclose(S[:, 10:15] + A * R.DELTA_SCALE, S1[:, 10:15])
    assert np.allclose(S1[:-1], S[1:])
