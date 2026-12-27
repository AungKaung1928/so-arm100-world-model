"""Writes the Kaggle notebook of slice 11 (GPU T4, Internet on). Plan: docs/slice11_plan.md

    python kaggle/make_slice11.py --rev <commit on GitHub>                          # kaggle/slice11.ipynb, the experiment
    python kaggle/make_slice11.py --rev <commit> --smoke --out /tmp/smoke.ipynb     # training seed 99 only

The two notebooks differ in the first line of the first code cell. A stopped session continues: attach its output as
input and run the notebook again.
"""
import argparse
import json
import os

SIM = "87d64136002fc0cc55f9e589baa802308313f049"
IL = "8860709"
MD = """# Slice 11: does a future-prediction loss help a small chunked policy?

Plan and decision rule: `docs/slice11_plan.md` in the repository. Results: `/kaggle/working/slice11`, one file per finished run.
No success rate is printed; the table is made only when every run of both main arms exists."""

CELLS = ["""SMOKE = SMOKE_HERE
import glob, os, shutil, subprocess, sys, time
T_START = time.time()
BUDGET_HOURS = 10.0      # no new run after this; a session ends at 12 h
W, REPO, PY = "/kaggle/working", "/kaggle/temp/wm", "/kaggle/temp/venv/bin/python"
os.makedirs("/kaggle/temp", exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout)
print("CPU cores", os.cpu_count())""",
         """%%bash
set -e
git clone -q https://github.com/AungKaung1928/so-arm100-world-model /kaggle/temp/wm
git -C /kaggle/temp/wm checkout -q REV_HERE
pip -q install uv
uv venv -q -p 3.12 /kaggle/temp/venv
P="uv pip -q install -p /kaggle/temp/venv/bin/python"
$P torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
$P "lerobot[dataset]==0.6.1" mujoco==3.13.0 numpy==2.2.6 pyarrow==25.0.1 pillow==12.3.0 PyOpenGL==3.1.10 pandas==2.3.3
$P --no-deps "so-arm100-sim @ git+https://github.com/AungKaung1928/so-arm100-sim@SIM_HERE" "so-arm100-il @ git+https://github.com/AungKaung1928/so-arm100-il@IL_HERE"
/kaggle/temp/venv/bin/python -c "import torch, mujoco, lerobot, numpy; x = torch.ones(8, 8, device='cuda'); print(torch.__version__, (x @ x).sum().item(), mujoco.__version__, lerobot.__version__, numpy.__version__)" """,
         """def gl(backend):
    code = ("from OpenGL import GL; from so_arm100_sim import render, scene; r = render.Renderer(scene.build_model(1), 16, 16); "
            "print(GL.glGetString(GL.GL_RENDERER).decode())")
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend))
    return r.stdout.strip() if r.returncode == 0 else print(backend, "failed:", r.stderr[-500:])
BACKEND = "egl"
if not gl("egl"):
    subprocess.run("apt-get -qq update && apt-get -qq install -y libegl1 libgl1 libosmesa6 > /dev/null", shell=True, check=True)
    BACKEND = "egl" if gl("egl") else "osmesa"
print("GL:", BACKEND, "|", gl(BACKEND))
assert gl(BACKEND), "no GL backend"
os.environ.update(MUJOCO_GL=BACKEND, PYOPENGL_PLATFORM=BACKEND)""",
         """DATA, OUT = W + "/data/lift_red", W + "/slice11"
old = glob.glob("/kaggle/input/**/slice11", recursive=True)
assert len(old) <= 1, f"attach only the newest output: {old}"
if old:
    shutil.copytree(os.path.dirname(old[0]) + "/data", W + "/data")
    shutil.copytree(old[0], OUT)
    print("continuing,", len(glob.glob(OUT + "/*.json")), "runs finished")
else:
    t = time.time()
    r = subprocess.run([PY, "-m", "so_arm100_sim.record", "--root", DATA, "--repo-id", "local/so_arm100_lift_red", "--tasks", "lift:red",
                        "--episodes", "200", "--height", "96", "--width", "128"], capture_output=True, text=True)
    print(r.stdout[-300:], r.stderr[-1500:] if r.returncode else "", f"recorded in {time.time() - t:.0f} s")
    assert r.returncode == 0
r = subprocess.run([PY, "scripts/slice11_check_demos.py", "--data", DATA], cwd=REPO, capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
assert r.returncode == 0, "the demonstrations are not the laptop's: nothing is trained\"""",
         """cmd = [PY, "-u", "scripts/slice11.py", "run", "--data", DATA, "--out", OUT, "--device", "cuda", "--jobs", str(os.cpu_count()),
       "--budget-h", f"{BUDGET_HOURS - (time.time() - T_START) / 3600:.2f}"] + (["--train-seeds", "99"] if SMOKE else [])
p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if "finished" in line or "Error" in line or "Traceback" in line or "epoch 30:" in line:
        print(line.rstrip(), flush=True)
rc = p.wait()
print({0: "all runs finished", 75: "time budget spent: attach this output and run again"}.get(rc, f"failed, exit {rc}"))
assert rc in (0, 75)
if rc == 0 and not SMOKE:
    subprocess.run([PY, "scripts/slice11.py", "merge", "--out", OUT, "--table", W + "/slice11.json"], cwd=REPO, check=True)"""]


def build(rev, smoke=False):
    code = [c.replace("SMOKE_HERE", str(smoke)).replace("REV_HERE", rev).replace("SIM_HERE", SIM).replace("IL_HERE", IL) for c in CELLS]
    cells = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)}]
    cells += [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(True)} for c in code]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "slice11.ipynb"))
    a = ap.parse_args()
    with open(a.out, "w") as f:
        json.dump(build(a.rev, a.smoke), f, indent=1)
