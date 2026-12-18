"""Slice 3: CEM-MPC on the learned model, closed loop on the sim arm.

Goal = the scripted expert's first waypoint (pregrasp over the red cube) as a joint target q*:
the phase of pick_place:red the model was trained on. Controllers, same episodes:
  slew      : scripted joint slew, a = clip((q* - target) / DELTA_SCALE)  (the expert's own move)
  mpc_ens   : CEM over H steps on the 5-MLP ensemble mean (+ lam * disagreement)
  mpc_linear: same CEM on the linear model
Success = end-effector within --tol m of the waypoint after --steps steps.
Writes runs/slice3_mpc.json.  Usage: python scripts/slice3.py [--seeds 3 --episodes 20]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from so_arm100_sim import ArmEnv
from so_arm100_sim import env as E
from so_arm100_sim.expert import ScriptedExpert
from so_arm100_wm.data import collect, arm_state, ACT_DIM
from so_arm100_wm.models import LinearModel, MLPModel


def goal(env):
    ex = ScriptedExpert(env)
    pos, rot, jaw = ex._waypoint()
    return pos, np.append(ex._solve(pos, rot), jaw)


def cem(models, s, q_goal, rng, H, pop, elites, iters, lam):
    mu, sd = np.zeros((H, ACT_DIM)), np.full((H, ACT_DIM), 0.6)
    for _ in range(iters):
        A = np.clip(mu + sd * rng.standard_normal((pop, H, ACT_DIM)), -1, 1)
        S = [np.repeat(s[None], pop, 0) for _ in models]
        cost = np.zeros(pop)
        for h in range(H):
            S = [m.predict(x, A[:, h]) for m, x in zip(models, S)]
            Q = np.stack([x[:, :6] for x in S])
            cost += ((Q.mean(0) - q_goal) ** 2).sum(1)
            if lam and len(models) > 1:
                cost += lam * np.linalg.norm(Q.std(0), axis=1)
        el = A[np.argsort(cost)[:elites]]
        mu, sd = el.mean(0), el.std(0) + 0.05
    return mu[0]


def episode(ctrl, models, env_seed, a, rng, physics=None):
    env = ArmEnv(a.task, obs_mode="proprio", action_mode="delta", seed=env_seed,
                 physics=physics, terminate_on_success=False)
    env.reset(seed=env_seed)
    pos, q_goal = goal(env)
    ms = []
    for _ in range(a.steps):
        if ctrl == "slew":
            act = np.clip((q_goal - env.joint_target()) / E.DELTA_SCALE, -1, 1)
        else:
            t = time.perf_counter()
            act = cem(models, arm_state(env), q_goal, rng, a.H, a.pop, a.elites, a.iters,
                      a.lam if ctrl == "mpc_ens" else 0.0)
            ms.append(1e3 * (time.perf_counter() - t))
        env.step(act)
    d = float(np.linalg.norm(env.ee_pos() - pos))
    qerr = float(np.abs(env.arm_qpos() - q_goal)[:5].max())
    env.close()
    return {"ee_err_m": d, "q_err_max_rad": qerr, "success": d < a.tol,
            "ms_per_step": float(np.mean(ms)) if ms else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_place:red")
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3, help="planner RNG seeds")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elites", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.0, help="disagreement penalty")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--out", default="runs/slice3_mpc.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    tr = collect(a.task, a.train, seed=0)
    ens = [MLPModel(epochs=a.epochs, seed=s).fit(tr["S"], tr["A"], tr["S1"])
           for s in range(a.members)]
    lin = [LinearModel().fit(tr["S"], tr["A"], tr["S1"])]
    res = {}
    for ctrl, models in [("slew", None), ("mpc_ens", ens), ("mpc_linear", lin)]:
        res[ctrl] = []
        for ps in range(a.seeds if ctrl != "slew" else 1):
            rng = np.random.default_rng(ps)
            rows = [episode(ctrl, models, 2000 + e, a, rng) for e in range(a.episodes)]
            res[ctrl].append(rows)
            sr = np.mean([r["success"] for r in rows])
            ee = np.median([r["ee_err_m"] for r in rows])
            print(f"{ctrl} seed {ps}: success {sr:.2f}, median ee err {1e3*ee:.1f} mm, "
                  f"{np.mean([r['ms_per_step'] for r in rows]):.0f} ms/step", flush=True)
    out = {"args": vars(a), "env_seeds": [2000, 2000 + a.episodes - 1], "results": res,
           "wall_s": round(time.time() - t0, 1), "torch_threads": 4}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{out['wall_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
