"""Are these demonstrations the ones the laptop recorded? Exit status 1 and a message if not.

    python scripts/slice11_check_demos.py --data data/lift_red            # against runs/slice11_demos.json
    python scripts/slice11_check_demos.py --data data/lift_red --write    # makes that file

Compares every episode length, and joint state and action at the first and last frame of each episode. Images are not
compared: another renderer draws them slightly differently.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs/slice11_demos.json")
TOL = 1e-3


def summary(root):
    files = sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))
    t = pq.read_table(files, columns=["episode_index", "observation.state", "action"]).to_pandas()
    ends = t.groupby("episode_index").agg(["first", "last"])
    pick = lambda c, e: [[round(float(x), 6) for x in v] for v in ends[c][e]]
    return {"lengths": t.groupby("episode_index").size().tolist(),
            **{f"{c}_{e}": pick(c, e) for c in ("observation.state", "action") for e in ("first", "last")}}


def problem(got, want):
    """None if equal within TOL, else one sentence."""
    if got["lengths"] != want["lengths"]:
        return (f"episode lengths differ: {len(got['lengths'])} episodes, {sum(got['lengths'])} frames, expected "
                f"{len(want['lengths'])} episodes, {sum(want['lengths'])} frames")
    for k in want:
        d = np.abs(np.array(got[k]) - np.array(want[k])).max()
        print(f"{k}: largest difference {d:.2g}")
        if not d <= TOL:
            return f"{k} differs by up to {d:.2g}, allowed is {TOL}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    got = summary(a.data)
    if a.write:
        with open(REF, "w") as f:
            json.dump(got, f)
        return
    with open(REF) as f:
        p = problem(got, json.load(f))
    sys.exit(f"STOP, not the laptop's demonstrations: {p}" if p else 0)


if __name__ == "__main__":
    main()
