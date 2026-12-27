"""Slice 11: ACTLite with and without a future-prediction loss. Plan and decision rule: docs/slice11_plan.md.

    python scripts/slice11.py run   --data ../so-arm100-il/data/lift_red --out runs/slice11 --device cuda --jobs 4
    python scripts/slice11.py merge --out runs/slice11 --table runs/slice11.json

One result file per arm and training seed; finished files are skipped, so a stopped run continues with the same
command. After --budget-h hours nothing new starts (exit status 75).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np
import torch

from so_arm100_wm.future_policy import ARMS, train

TASK, REPO_ID, SEEDS = "lift:red", "local/so_arm100_lift_red", list(range(16))


def write_json(path, d):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(path + ".tmp", path)


def one_thread():
    os.environ["LP_NUM_THREADS"] = "1"      # software GL starts one thread per core otherwise
    torch.set_num_threads(1)


def device_name(device):
    return torch.cuda.get_device_name(0) if device == "cuda" else device


def eval_unit(ckpt, seed, episodes, hw):
    """Successes of one evaluation seed; episode j is reset with seed * 10007 + j, as in the bench."""
    from so_arm100_il.policy import policy_factory_from_checkpoint
    from so_arm100_sim.env import ArmEnv, TaskSpec
    from so_arm100_sim.evaluate import run_episode
    factory, _ = policy_factory_from_checkpoint(ckpt)
    env = ArmEnv(TaskSpec.parse(TASK), seed=seed, physics="nominal", obs_mode="proprio", action_mode="absolute",
                 image={"camera": "front", "height": hw[0], "width": hw[1]})
    policy = factory(env)
    out = [bool(run_episode(env, policy, seed * 10_007 + j)["success"]) for j in range(episodes)]
    env.close()
    return out


def run(a):
    from so_arm100_il.data import load_dataset
    from so_arm100_il.policy import save_checkpoint
    t0 = time.perf_counter()
    eps = load_dataset(a.data, REPO_ID, n_episodes=a.demos)
    sha = hashlib.sha256()
    for e in eps:
        for x in (e.state, e.action, e.image):
            sha.update(x.tobytes())
    settings = {"task": TASK, "demos": len(eps), "data_sha256": sha.hexdigest(), "epochs": a.epochs,
                "eval_seeds": a.eval_seeds, "episodes_per_eval_seed": a.episodes, "device": device_name(a.device),
                "torch": torch.__version__, "mujoco": mujoco.__version__}
    with mp.get_context("spawn").Pool(a.jobs, one_thread) as pool:
        for seed in a.train_seeds:                       # seed by seed: a stopped run has complete groups
            for arm in ARMS:
                path = os.path.join(a.out, f"{arm}_s{seed}.json")
                if os.path.exists(path):
                    with open(path) as f:
                        if json.load(f)["settings"] != settings:
                            raise SystemExit(f"{path} was made with other settings: use a new --out")
                    continue
                if a.budget_h and time.perf_counter() - t0 > a.budget_h * 3600:
                    return 75
                t1 = time.perf_counter()
                model, stats, hist = train(eps, arm, seed, epochs=a.epochs, device=a.device)
                t2 = time.perf_counter()
                ckpt = os.path.join(a.out, f"{arm}_s{seed}.pt")
                os.makedirs(a.out, exist_ok=True)
                save_checkpoint(ckpt, model.act, stats, {"arm": arm, "seed": seed})
                hw = eps[0].image.shape[2:]
                parts = pool.starmap(eval_unit, [(ckpt, s, a.episodes, hw) for s in a.eval_seeds])
                write_json(path, {"arm": arm, "train_seed": seed, "success": float(np.mean(parts)),
                                  "per_eval_seed": [float(np.mean(p)) for p in parts], "history": hist,
                                  "train_s": t2 - t1, "eval_s": time.perf_counter() - t2, "settings": settings})
                # no success rate here: nobody should see partial results (docs/slice11_plan.md)
                print(f"{arm} seed {seed} finished: train {t2 - t1:.0f} s, eval {time.perf_counter() - t2:.0f} s, "
                      f"total {(time.perf_counter() - t0) / 60:.0f} min", flush=True)
    return 0


def decide(lo, hi):
    if lo > 0:
        return "the loss helps in this setup"
    return "it hurts" if hi < 0 else "no difference shown"


def compare(rows, arm, seeds, n_boot=10_000):
    """arm minus none, paired by training seed; a decision only when both arms are complete."""
    d = np.array([rows[arm, s]["success"] - rows["none", s]["success"] for s in seeds
                  if (arm, s) in rows and ("none", s) in rows])
    if len(d) < len(seeds):
        return {"pairs": len(d), "decision": None}
    boot = d[np.random.default_rng(0).integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"pairs": len(d), "mean": float(d.mean()), "ci95": [float(lo), float(hi)], "decision": decide(lo, hi)}


def merge(a):
    rows = {}
    for arm in ARMS:
        for s in SEEDS:
            path = os.path.join(a.out, f"{arm}_s{s}.json")
            if os.path.exists(path):
                with open(path) as f:
                    rows[arm, s] = json.load(f)
    if not rows:
        raise SystemExit(f"no result files in {a.out}")
    settings = next(iter(rows.values()))["settings"]
    if any(r["settings"] != settings for r in rows.values()):
        raise SystemExit("the result files have different settings")
    missing = [f"{arm}_s{s}" for arm in ("none", "image") for s in SEEDS if (arm, s) not in rows]
    if missing:
        raise SystemExit(f"no table yet, the main comparison lacks {len(missing)} runs: {' '.join(missing)}")
    arms = {arm: {"success": {s: rows[arm, s]["success"] for s in SEEDS if (arm, s) in rows},
                  "val_last_epoch": {s: {k: v for k, v in rows[arm, s]["history"][-1].items() if k.startswith("val")}
                                     for s in SEEDS if (arm, s) in rows}} for arm in ARMS}
    out = {"settings": settings, "arms": arms, "main_image_minus_none": compare(rows, "image", SEEDS),
           "secondary_state_minus_none": compare(rows, "state", SEEDS)}
    write_json(a.table, out)
    print(json.dumps({k: v for k, v in out.items() if "minus" in k}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "merge"])
    ap.add_argument("--data")
    ap.add_argument("--out", default="runs/slice11")
    ap.add_argument("--table", default="runs/slice11.json")
    ap.add_argument("--train-seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=25, help="per evaluation seed")
    ap.add_argument("--demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jobs", type=int, default=1, help="evaluation processes")
    ap.add_argument("--budget-h", type=float)
    a = ap.parse_args()
    if 0 in a.eval_seeds:
        ap.error("evaluation seed 0 repeats the scenes of the demonstrations")
    if a.what == "run" and not a.data:
        ap.error("run needs --data")
    sys.exit(run(a) if a.what == "run" else merge(a))


if __name__ == "__main__":
    main()
