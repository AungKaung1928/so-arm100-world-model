"""The rules behind the published numbers, each on a case small enough to work out by hand or to replay."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from so_arm100_sim import ArmEnv
from so_arm100_sim import env as E

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import slice2
import slice3
import slice5
import slice5_transfer
import slice5_twin
import slice7
import slice8
import slice8_real
import slice9_finetune
import slice11
import slice11_targets
from so_arm100_wm import data, future_policy
from so_arm100_wm import real as R
from so_arm100_wm.metrics import k_step_rmse, one_step_rmse
from so_arm100_wm.models import LinearModel, MLPModel, RolloutMLP, ZeroModel, rollout_starts


class Offset:
    """Predicts s' = s + c in every column."""
    def __init__(self, c): self.c = c
    def predict(self, S, A): return S + self.c


def rows(S, S1, ep=None):
    S, S1 = np.asarray(S, float), np.asarray(S1, float)
    return {"S": S, "A": np.zeros((len(S), 6)), "S1": S1, "ep": np.zeros(len(S), int) if ep is None else np.asarray(ep)}


# data.py

def test_state_is_position_scaled_velocity_and_commanded_target():
    env = ArmEnv("reach:red", obs_mode="proprio", action_mode="delta", seed=0)
    env.reset(seed=0)
    for _ in range(3):
        env.step(np.full(6, 0.8))
    s, q = data.arm_state(env), env.arm_qpos()
    dq, target = env.data.qvel[env._qvel_i], env.joint_target()
    assert np.array_equal(s, np.concatenate([q, 0.1 * dq, target]))
    assert np.abs(dq).max() > 0.1 and np.abs(target - q).max() > 0.01     # the three blocks do differ here
    env.close()


def test_collected_rows_are_what_the_bench_does_with_the_recorded_actions():
    physics = {"frictionloss": 2.0}
    d = data.collect("reach:red", episodes=2, seed=1, physics=physics)
    assert np.abs(d["A"]).max() <= 1
    env = ArmEnv("reach:red", obs_mode="proprio", action_mode="delta", seed=1, physics=physics, terminate_on_success=False)
    for e in (0, 1):
        env.reset(seed=1000 + e)                                          # seed 1 has its own scenes, one per episode
        m = d["ep"] == e
        for s, a, s1 in zip(d["S"][m], d["A"][m], d["S1"][m]):
            assert np.array_equal(data.arm_state(env), s)
            env.step(a)
            assert np.array_equal(data.arm_state(env), s1)
    env.close()


def test_exploration_noise_has_the_stated_size():
    expert, noisy = (data.collect("reach:red", episodes=1, seed=2, noise=n)["A"][0] for n in (0.0, 0.3))
    noise = np.random.default_rng(10_002).normal(0.0, 0.3, 6)
    assert np.allclose(noisy, np.clip(expert + noise, -1, 1)) and np.abs(noisy - expert).max() > 0.05


# metrics.py, models.py

def test_k_step_uses_every_start_that_fits_in_the_episode():
    true = np.array([0.0, 0, 0, 10])                                      # only the last of the 3 starts is wrong after 2 steps
    d = rows(np.zeros((4, 1)), true[:, None])
    assert k_step_rmse(ZeroModel(), d, k=2, j=1) == pytest.approx(np.sqrt(100 / 3))


def test_linear_model_learns_a_constant_drift():
    S = np.random.default_rng(0).normal(size=(200, 4))
    A = np.zeros((200, 2))
    A[:100, 0] = 1  # half the rows have an action, predict() below sees none
    m = LinearModel().fit(S, A, S + A[:, :1] + 0.5)
    assert np.allclose(m.predict(S[:5], np.zeros((5, 2))), S[:5] + 0.5)


def test_mlp_seed_changes_the_network_and_repeats_it():
    rng = np.random.default_rng(0)
    S, A = rng.normal(size=(64, 3)), rng.normal(size=(64, 2))
    fit = lambda seed: MLPModel(hidden=8, epochs=1, seed=seed).fit(S, A, S + 0.1 * S ** 2).predict(S, A)
    assert np.array_equal(fit(0), fit(0)) and not np.allclose(fit(0), fit(1), atol=1e-4)


def test_rollout_loss_is_the_error_of_its_own_rollout(monkeypatch):
    """One batch, no weight change: the reported loss is recomputed from the network's own open-loop rollout."""
    rng = np.random.default_rng(0)
    S, A = rng.normal(size=(6, 2)), rng.normal(size=(6, 2))
    S1, ep, h = S + rng.normal(size=(6, 2)), np.zeros(6, int), 3
    grads = []
    monkeypatch.setattr(torch.optim, "Adam", lambda params, lr: SimpleNamespace(
        zero_grad=lambda: None, step=lambda ps=(ps := list(params)): grads.append([p.grad.clone() for p in ps])))
    m = RolloutMLP(horizon=h, hidden=4, layers=1, epochs=1, batch=99, seed=0).fit(S, A, S1, ep)
    b = rollout_starts(ep, h)
    s, loss = torch.from_numpy(S[b]), 0.0
    for i in range(h):
        x = (torch.cat([s, torch.from_numpy(A[b + i])], 1) - torch.from_numpy(m.xm)) / torch.from_numpy(m.xs)
        s = s + m.net(x) * torch.from_numpy(m.ys) + torch.from_numpy(m.ym)
        loss = loss + (((s - torch.from_numpy(S1[b + i])) / torch.from_numpy(m.ys)) ** 2).mean() / h
    m.net.zero_grad()
    loss.backward()
    assert len(grads) == 1
    for got, p in zip(grads[0], m.net.parameters()):
        assert torch.allclose(got, p.grad)


# real.py

def test_map_uses_the_scales_of_the_bench_and_the_offsets_of_the_run():
    assert np.all(np.asarray(E.DELTA_SCALE)[:5] == R.DELTA_SCALE) and R.QVEL_SCALE == E.QVEL_SCALE and R.SIM_HZ == E.CONTROL_HZ
    assert R.OFFSET_DEG.tolist() == json.loads((ROOT / "runs/slice5_transfer.json").read_text())["offset_deg"]


def test_other_offsets_shift_the_angles_and_nothing_else():
    deg = np.random.default_rng(0).normal(0, 5, (40, 6))
    a, b = R.episode_to_sim(deg, deg), R.episode_to_sim(deg, deg, R.LIKELIER_OFFSETS["rest"])
    shift = np.deg2rad(R.LIKELIER_OFFSETS["rest"] - R.OFFSET_DEG)
    for x, y in ((a[0], b[0]), (a[2], b[2])):
        np.testing.assert_allclose(y[:, :5] - x[:, :5], np.tile(shift, (len(x), 1)), atol=1e-12)
        np.testing.assert_allclose(y[:, 5:10], x[:, 5:10], atol=1e-12)
        np.testing.assert_allclose(y[:, 10:] - x[:, 10:], np.tile(shift, (len(x), 1)), atol=1e-12)
    np.testing.assert_allclose(a[1], b[1], atol=1e-9)


def test_windows_inside_the_sim_range_by_hand():
    """No motion as the model, joints move 1 rad per row: k rows ahead the error is k rad. One row outside spoils k windows."""
    k, n = 3, 8
    s = np.repeat(np.arange(n, dtype=float)[:, None], 18, 1)
    d = {"S": np.vstack([s, s]), "A": np.zeros((2 * n, 6)), "S1": np.vstack([s, s]) + 1, "ep": np.repeat([0, 1], n)}
    d["S1"][n:] += 1                                                        # episode 1: error k + 1
    inside = np.ones(2 * n, bool)
    inside[n:] = False                                                      # episode 1 outside
    w = slice5_transfer.window_errors(slice5_transfer.ZeroModel(), d, inside, k)
    assert (w["windows_inside"], w["windows"]) == (n - k + 1, 2 * (n - k + 1))
    np.testing.assert_allclose([w["inside"], w["outside"]], np.rad2deg([k, k + 1]))
    inside[:] = True
    inside[4] = False                                                       # rows 2, 3, 4 start a window that holds row 4
    assert slice5_transfer.window_errors(slice5_transfer.ZeroModel(), d, inside, k)["windows_inside"] == 2 * (n - k + 1) - k


def test_map_velocity_and_clipping_by_hand():
    deg = np.zeros((31, 6))                                               # 1 s at 30 fps
    deg[:, 0] = np.arange(31) * np.rad2deg(0.6) / 30                      # 0.6 rad/s
    cmd = deg.copy()
    cmd[:, 1] = -np.arange(31) * np.rad2deg(2.0) / 30                     # -2 rad/s: twice the limit of 1 rad/s
    S, A, S1, clipped = R.episode_to_sim(deg, cmd)
    assert np.allclose(S1[:, 5], 0.6 * 0.1) and np.allclose(A[1:, 0], 0.6)
    assert np.allclose(A[1:, 1], -1.0) and clipped == pytest.approx(19 / (20 * 5))      # the first step has no command change


# slice 2, 7, 8: ensemble and detectors

def test_ensemble_mean_error_and_disagreement_by_hand():
    d = rows(np.zeros((2, 18)), np.hstack([np.full((2, 6), 2.0), np.full((2, 12), 50.0)]))
    ens = slice2.Ensemble([Offset(0.0), Offset(6.0)])
    assert np.all(ens.predict(d["S"], d["A"]) == 3.0)
    err, dis = ens.per_row(d)
    assert np.allclose(err, np.sqrt(6)) and np.allclose(dis, 3 * np.sqrt(6))            # 6 joints, |3 - 2| and sd 3


def test_spearman_uses_ranks():
    assert slice7.spearman(np.array([1.0, 2, 3, 100]), np.array([1.0, 4, 9, 16])) == pytest.approx(1.0)


def _residual_rows(r, ep):
    S1 = np.zeros((len(r), 18))
    S1[:, 0] = r
    return rows(np.zeros((len(r), 18)), S1, ep)


def test_episode_median_window_and_cusum_by_hand():
    d = _residual_rows([1, 1, 9, 1, 5, 5, 5, 0], [0, 0, 0, 0, 1, 1, 1, 1])
    m = ZeroModel()
    assert slice8.episode_medians(m, d).tolist() == [1, 5]
    assert slice8.episode_medians(m, _residual_rows([1, 1, 9, 9, 9], [0] * 5), T=3).tolist() == [1]
    assert np.allclose(slice8.window_scores(m, d, 2), [1, 5, 5, 5, 5, 2.5])             # none over the episode change
    a, b = slice8.cusum_runs(m, d, k=2, clip=4)
    assert a.tolist() == [0, 0, 2, 1] and b.tolist() == [2, 4, 6, 4]


def test_real_detector_ignores_the_gripper():
    S1 = np.zeros((3, 6))
    S1[:, 0], S1[:, 5] = 2.0, 90.0
    assert slice8_real.ep_medians(ZeroModel(), rows(np.zeros((3, 6)), S1)).tolist() == [2]


# slice 3: planner and closed loop

def test_disagreement_penalty_keeps_the_plan_where_the_models_agree():
    class Model:                                                          # joint 0 does not move the goal cost, only the disagreement
        def __init__(self, sign): self.sign = sign
        def predict(self, S, A):
            S = S.copy()
            S[:, 0] += self.sign * A[:, 0]
            return S
    plan = lambda lam: np.mean([abs(slice3.cem([Model(1), Model(-1)], np.zeros(18), np.zeros(6), np.random.default_rng(i),
                                               H=2, pop=64, elites=8, iters=3, lam=lam)[0]) for i in range(5)])
    assert plan(1.0) < 0.1 < plan(-1.0)


def _episode(monkeypatch, tol=0.02, **kw):
    made = []
    monkeypatch.setattr(slice3, "ArmEnv", lambda *a, **k: made.append((k, ArmEnv(*a, **k))) or made[-1][1])
    a = SimpleNamespace(task="pick_place:red", steps=40, tol=tol)
    return slice3.episode("slew", None, 2000, a, None, **kw), made[0][0]


def test_slew_reaches_the_waypoint_and_success_is_the_tolerance(monkeypatch):
    r, _ = _episode(monkeypatch)
    assert r["success"] and r["ee_err_m"] < 0.02 and r["q_err_max_rad"] < 0.05
    assert not _episode(monkeypatch, tol=0.99 * r["ee_err_m"])[0]["success"]
    changed, made_with = _episode(monkeypatch, physics={"frictionloss": 2.0})
    assert made_with["physics"] == {"frictionloss": 2.0} and changed["ee_err_m"] != r["ee_err_m"]


# slice 5: real rows

def _parquet(tmp_path, n=(40, 35)):
    frames = [pd.DataFrame({"observation.state": [np.full(6, 100.0 * e + t) for t in range(T)],
                            "action": [np.full(6, 100.0 * e + t + 0.5) for t in range(T)],
                            "episode_index": e, "frame_index": np.arange(T)}) for e, T in enumerate(n)]
    pd.concat(frames).sample(frac=1.0, random_state=0).to_parquet(tmp_path / "d.parquet")     # rows in random order
    return tmp_path / "d.parquet"


def test_real_rows_are_ordered_pairs_inside_one_episode(tmp_path):
    d = slice5.load(_parquet(tmp_path))
    assert len(d["S"]) == 39 + 34 and np.bincount(d["ep"]).tolist() == [39, 34]
    assert np.all(d["S1"] - d["S"] == 1) and np.all(d["A"] - d["S"] == 0.5)
    assert np.all(slice5.subset(d, [1])["ep"] == 1) and len(slice5.subset(d, [1])["S"]) == 34


def test_twin_rows_pair_a_state_with_the_command_of_the_same_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(slice5_twin.RR, "replay", lambda model, cmd, q0: cmd)                # a sim that follows at once
    d = slice5_twin.twin(_parquet(tmp_path), R.OFFSET_DEG)
    assert len(d["S"]) == 39 + 34 and np.allclose(d["S"][:, :5], d["A"][:, :5]) and np.allclose(d["S1"][:, :5] - d["S"][:, :5], 1)


def test_twin_undoes_offset_and_sign(tmp_path, monkeypatch):
    monkeypatch.setattr(slice5_twin.RR, "replay", lambda model, cmd, q0: cmd)
    d = slice5_twin.twin(_parquet(tmp_path), R.OFFSET_DEG, sign=np.array([-1.0, 1, 1, 1, -1]))
    assert np.allclose(d["S"][:, :5], d["A"][:, :5])                       # recorded units again


def test_real_rows_in_the_sim_format_keep_the_column_order(tmp_path):
    d, clipped = slice5_transfer.real_sim_format(_parquet(tmp_path, (40, 35, 20)), 7.0, 8.0)
    assert np.unique(d["ep"]).tolist() == [0, 1]                          # under 30 frames: left out
    df = pd.read_parquet(tmp_path / "d.parquet").query("episode_index == 0").sort_values("frame_index")
    s, a, _, c = R.episode_to_sim(np.stack(df["observation.state"]), np.stack(df["action"]))
    m = d["ep"] == 0
    assert np.all(d["S"][:, [5, 11, 17]] == [7, 0, 8]) and np.all(d["A"][:, 5] == 0)
    assert np.allclose(d["S"][m][:, [*range(5), *range(6, 11), *range(12, 17)]], s) and np.allclose(d["A"][m][:, :5], a)
    assert clipped == 0.0
    fast = pd.read_parquet(tmp_path / "d.parquet").query("episode_index == 0")
    fast["action"] = [30 * x for x in fast["action"]]                     # 30 deg per frame: clipped in every step but the first
    fast.to_parquet(tmp_path / "fast.parquet")
    d, clipped = slice5_transfer.real_sim_format(tmp_path / "fast.parquet", 0.0, 0.0)
    assert clipped == pytest.approx((len(d["A"]) - 1) / len(d["A"]))


# slice 9: fine-tuning

def test_finetune_keeps_the_scales_and_the_pretrained_model():
    rng = np.random.default_rng(0)
    S, A = rng.normal(size=(300, 3)), rng.normal(size=(300, 2))
    pre = MLPModel(hidden=16, epochs=40, seed=0).fit(S, A, S + 0.2 * S + 1.0)
    before = [p.detach().clone() for p in pre.net.parameters()]
    d = {"S": S, "A": A, "S1": S + 0.2 * S + 1.5}
    every, last = (slice9_finetune.finetune(pre, d, 150, 0, lr=1e-2, last_only=x) for x in (False, True))
    assert all(torch.equal(p, q) for p, q in zip(before, pre.net.parameters()))
    assert one_step_rmse(every, d, j=3) < 0.1 * one_step_rmse(pre, d, j=3)
    same = [torch.equal(p, q) for p, q in zip(before, last.net.parameters())]
    assert same == [True] * (len(same) - 2) + [False] * 2                 # only the output layer's weight and bias moved


# slice 11

def test_policy_training_uses_the_padding_mask_split_schedule_and_clip(monkeypatch):
    from test_slice11 import episodes
    seen = {"mask": [], "frames": [], "clip": [], "lr": []}
    loss, clip, step = future_policy.masked_l1, torch.nn.utils.clip_grad_norm_, torch.optim.AdamW.step
    monkeypatch.setattr(future_policy, "masked_l1", lambda p, t, m: seen["mask"].append(m.sum().item()) or loss(p, t, m))
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, v: seen["clip"].append(v) or clip(p, v))
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, *a, **k: seen["lr"].append(self.param_groups[0]["lr"]) or step(self, *a, **k))

    class Data(future_policy._Data):
        def __init__(self, eps, *a):
            seen["frames"].append([e.state[0, 0] for e in eps])
            super().__init__(eps, *a)
    monkeypatch.setattr(future_policy, "_Data", Data)
    future_policy.train(episodes(5, 12), "none", seed=0, epochs=2, chunk=4, batch_size=48, log=lambda *_: None)
    train, val = seen["frames"]
    assert (len(train), len(val)) == (4, 1) and not set(train) & set(val)
    assert seen["mask"] == [4 * 6, 6] * 2                                 # 1 + 2 + 3 padded actions per episode
    assert seen["clip"] == [1.0, 1.0] and seen["lr"] == pytest.approx([1e-3, 5e-4])


def test_validation_is_the_mean_over_frames_not_over_batches(monkeypatch):
    err = torch.cat([torch.zeros(256), torch.ones(44)])
    monkeypatch.setattr(future_policy, "_losses", lambda model, i, cells: [err[i].mean()] * 3)
    d = SimpleNamespace(frames=range(300), batch=lambda i, device: i)
    out = future_policy.validate(torch.nn.Identity(), d, None, "cpu")
    assert list(out.values()) == pytest.approx([44 / 300] * 3)


def test_evaluation_scenes_follow_the_seed(monkeypatch):
    import so_arm100_il.policy
    import so_arm100_sim.env
    import so_arm100_sim.evaluate
    seeds = []
    monkeypatch.setattr(so_arm100_il.policy, "policy_factory_from_checkpoint", lambda c: (lambda env: None, None))
    monkeypatch.setattr(so_arm100_sim.env, "ArmEnv", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(so_arm100_sim.evaluate, "run_episode", lambda env, p, s: seeds.append(s) or {"success": s % 2})
    assert slice11.eval_unit("x", 2, 3, (24, 32)) == [False, True, False] and seeds == [20014, 20015, 20016]


def test_interval_is_95_percent_of_the_paired_differences():
    a, b = np.random.default_rng(1).random((2, 16))
    r = slice11.compare({**{("none", s): {"success": a[s]} for s in range(16)}, **{("image", s): {"success": b[s]} for s in range(16)}},
                        "image", range(16))
    d = b - a
    boot = [np.random.default_rng(i).choice(d, 16).mean() for i in range(20_000)]
    assert r["mean"] == pytest.approx(d.mean()) and r["ci95"] == pytest.approx(np.quantile(boot, [0.025, 0.975]), abs=0.01)


def test_merge_refuses_mixed_settings_and_seed_0_is_refused(tmp_path, monkeypatch):
    for arm in ("none", "image"):
        for s in range(16):
            (tmp_path / f"{arm}_s{s}.json").write_text(json.dumps({"settings": {"epochs": 30 + (s == 5)}, "success": 0.5, "history": [{}]}))
    with pytest.raises(SystemExit, match="different settings"):
        slice11.merge(SimpleNamespace(out=str(tmp_path), table=str(tmp_path / "t.json")))
    monkeypatch.setattr(slice11, "run", lambda a: 0)
    monkeypatch.setattr(sys, "argv", ["slice11.py", "run", "--data", "x", "--eval-seeds", "0", "1"])
    with pytest.raises(SystemExit) as e:
        slice11.main()
    assert e.value.code == 2


def test_target_check_fits_on_training_rows_and_scores_against_their_mean():
    X = np.arange(6.0)[:, None]
    Y = 2 * X + 1
    Y[4:] += 100                                                          # the test rows follow another line
    test = np.arange(6) >= 4
    assert np.allclose(slice11_targets.fit_predict(X, Y, test, ridge=1e-9), [[9], [11]])
    assert slice11_targets.r2(np.array([[1.0], [3.0]]), np.array([[1.0], [2.0]]), np.array([0.0])) == pytest.approx([1 - 1 / 10])
