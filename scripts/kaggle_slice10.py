"""Kaggle CPU script (Internet on, no accelerator): slice 10 on both real datasets, about 28 CPU-minutes each
on 2 threads. Fetches this repository at REV and the two public dataset files, checks their SHA-256, writes
runs/slice10_horizon.json and runs/slice10_horizon_pickplace.json to /kaggle/working: the 10-step-loss models
scored over 10, 30 and 60 steps. The first run (REV 201d2db, no --eval-k) wrote runs/slice10_rollout.json and
runs/slice10_rollout_pickplace.json."""
import hashlib, os, subprocess, sys, urllib.request

REV = "97032aa"
EVAL_K = ["10", "30", "60"]
DATA = {  # name: (file in the Hugging Face dataset lerobot/<name>, SHA-256, output)
    "svla_so100_stacking": ("d0e5798df848e8b1eeaddf87054cff2e44a7afa7775a6d4d6dc9a41ba474ed6a", "slice10_horizon.json"),
    "svla_so100_pickplace": ("e74b2786f24bc5bb8d9e6b82f5f16cc4ae921fcaf42cabdcb9bf939ca78767e1", "slice10_horizon_pickplace.json"),
}
W = "/kaggle/working"
subprocess.run(["git", "clone", "-q", "https://github.com/AungKaung1928/so-arm100-world-model", "/kaggle/temp/wm"], check=True)
subprocess.run(["git", "-C", "/kaggle/temp/wm", "checkout", "-q", REV], check=True)
import numpy, pandas, torch
print(sys.version, "torch", torch.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__,
      "cpus", os.cpu_count(), flush=True)
print(subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout, flush=True)
for name, (sha, out) in DATA.items():
    path = f"/kaggle/temp/{name}.parquet"
    urllib.request.urlretrieve(
        f"https://huggingface.co/datasets/lerobot/{name}/resolve/main/data/chunk-000/file-000.parquet", path)
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha, name   # the file the other slices used
    subprocess.run([sys.executable, "scripts/slice10_rollout.py", "--parquet", path, "--threads", "4", "--eval-k", *EVAL_K,
                    "--out", f"{W}/{out}"], check=True, cwd="/kaggle/temp/wm")
