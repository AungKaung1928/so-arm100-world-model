"""README lines of slice 11, made from runs/slice11.json."""
import json
from pathlib import Path

LABEL = {"none": "action loss only", "image": "+ future coarse image", "state": "+ future joint state"}


def lines():
    d = json.loads((Path(__file__).parent.parent / "runs/slice11.json").read_text())
    s = {a: [d["arms"][a]["success"][str(k)] for k in range(16)] for a in LABEL}
    val = lambda a, k: sum(v[k] for v in d["arms"][a]["val_last_epoch"].values()) / 16
    diff = {"none": "", "image": d["main_image_minus_none"], "state": d["secondary_state_minus_none"]}
    out = []
    for a, label in LABEL.items():
        c = diff[a] and f"{diff[a]['mean']:+.2f} ({diff[a]['ci95'][0]:.2f} to {diff[a]['ci95'][1]:.2f})"
        out.append(f"| {label} | {sum(s[a]) / 16:.2f} | {min(s[a]):.2f} to {max(s[a]):.2f} | {sum(x < 0.25 for x in s[a])} of 16 | {c} |")
    pair = {k: s["image"][k] - s["none"][k] for k in range(16)}
    big = sorted(sorted(pair, key=pair.get)[-2:])
    rest = [v for k, v in pair.items() if k not in big]
    out.append(f"Two of the 16 pairs carry the +{diff['image']['mean']:.2f}: seeds {big[0]} and {big[1]} gain {pair[big[0]]:.2f} and "
               f"{pair[big[1]]:.2f}, the other 14 average {abs(sum(rest)) / 14:.2f}.")
    out.append(f"The extra head did learn: its validation error on the future image is {val('image', 'val_image_l1'):.2f} against "
               f"{val('none', 'val_image_l1'):.2f} untrained, while the action error stays at {val('image', 'val_action_l1'):.2f} "
               f"against {val('none', 'val_action_l1'):.2f}.")
    return out, d["main_image_minus_none"]["decision"]
