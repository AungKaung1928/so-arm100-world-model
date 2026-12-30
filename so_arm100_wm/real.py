"""Map LeRobot SO-100 joint logs (degrees, 30 fps, absolute targets) into the sim model's
state/action format (rad, 20 Hz, delta actions): s = [q, dq * QVEL_SCALE, target], a = dtarget / DELTA_SCALE.

Arm joints 0-4 only. Joint order and sign match the MuJoCo model (sign +1 on all five);
OFFSET_DEG is the real->sim zero offset fitted on lerobot/svla_so100_stacking (so-arm100-sim
runs/real2sim_transfer.json; LeRobot zeros are per calibration, so offsets are per dataset; joints 1, 2
hit the fit bound there). The gripper is not mapped: callers fill it.
The videos of the recordings contradict these offsets (so-arm100-sim docs/DETAILS.md, correction 2026-12-31);
LIKELIER_OFFSETS holds the two sets that agree with the videos. Which of the two is right is open.
"""
import numpy as np

OFFSET_DEG = np.array([0.088, -53.839, 77.13, -90.628, -86.528])
LIKELIER_OFFSETS = {                                      # joints 1-3 only; 0 and 4 stay as fitted
    "rest": np.array([0.088, -103.6, 103.3, -4.6, -86.528]),     # start pose = menagerie `rest` keyframe
    "middle": np.array([0.088, -90.0, 85.0, 0.0, -86.528])}      # degree zero = middle of the joint range
REAL_FPS, SIM_HZ = 30.0, 20.0
DELTA_SCALE = 0.05   # rad per step at a saturated delta action, arm joints (so_arm100_sim.env)
QVEL_SCALE = 0.1     # so_arm100_wm.data


def to_sim_rad(deg, offset_deg=OFFSET_DEG):
    return np.deg2rad(np.asarray(deg, float)[..., :5] + offset_deg)


def resample(x, n_out, fps_in=REAL_FPS, hz_out=SIM_HZ):
    """Linear interpolation of rows x (frames at fps_in) onto n_out samples at hz_out."""
    t_in = np.arange(len(x)) / fps_in
    t_out = np.arange(n_out) / hz_out
    return np.stack([np.interp(t_out, t_in, x[:, j]) for j in range(x.shape[1])], 1)


def episode_to_sim(state_deg, action_deg, offset_deg=OFFSET_DEG):
    """One real episode -> (S, A, S1, clipped) for the 5 arm joints in the sim format.

    S, S1: (n, 15) [q, dq, target]; A: (n, 5). clipped = fraction of action entries outside [-1, 1]
    before clipping (real motion faster than the sim's 1 rad/s delta limit)."""
    n = int((len(state_deg) - 1) / REAL_FPS * SIM_HZ) + 1
    q = resample(to_sim_rad(state_deg, offset_deg), n)
    tgt = resample(to_sim_rad(action_deg, offset_deg), n)
    dq = np.diff(q, axis=0, prepend=q[:1]) * SIM_HZ * QVEL_SCALE   # backward: a central difference would hold q[k+1], the label
    prev = np.vstack([tgt[:1], tgt[:-1]])          # state holds the target before this step's action
    a = ((tgt - prev) / DELTA_SCALE)[:-1]          # so s[k+1].target = s[k].target + a[k] * DELTA_SCALE
    clipped = float((np.abs(a) > 1).mean())
    s = np.hstack([q, dq, prev])
    return s[:-1], np.clip(a, -1, 1), s[1:], clipped
