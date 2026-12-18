"""Figure for slice 2 from runs/slice2_ensemble.json -> docs/slice2_disagreement.png.
Left: actual error vs disagreement per decile. Right: median disagreement per task."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
d = json.load(open(os.path.join(ROOT, "runs/slice2_ensemble.json")))
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
dis = [1e3 * r["dis_mean"] for r in d["deciles"]]
err = [1e3 * r["err_mean"] for r in d["deciles"]]
a.plot(dis, err, "o-", color="#2a6f97")
a.set_xlabel("ensemble disagreement, decile mean (mrad)")
a.set_ylabel("actual 1-step error (mrad)")
a.set_title(f"in distribution, Spearman {d['spearman_dis_vs_err']:.2f}")
names = list(d["ood"])
b.bar(names, [1e3 * d["ood"][n]["dis_median"] for n in names], color=["#2a6f97", "#c44e52", "#c44e52"])
b.set_ylabel("median disagreement (mrad)")
b.set_title("trained on pick_place:red")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs/slice2_disagreement.png"), dpi=120)
