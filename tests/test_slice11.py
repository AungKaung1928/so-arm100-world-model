"""Slice 11: the arms differ only in the loss, and the future targets are the right frames."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from so_arm100_il.data import Episode, compute_stats
from so_arm100_il.models import ACTLite

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import slice11
from so_arm100_wm.future_policy import ARMS, FuturePolicy, coarse, future_targets, l1, train


def episodes(n=5, T=12):
    rng = np.random.default_rng(0)
    return [Episode(rng.normal(size=(T, 15)).astype(np.float32), rng.normal(size=(T, 6)).astype(np.float32),
                    rng.integers(0, 256, (T, 3, 24, 32), np.uint8), "", i) for i in range(n)]


def test_actions_are_those_of_a_plain_actlite():
    torch.manual_seed(3)
    plain = ACTLite(chunk=4)
    torch.manual_seed(3)
    ours = FuturePolicy(4)
    s, img = torch.randn(2, 15), torch.randint(0, 256, (2, 3, 24, 32), dtype=torch.uint8)
    plain.eval(), ours.eval()
    assert torch.equal(plain(s, img), ours(s, img)[0])


def test_coarse_cells_are_block_means():
    img = np.zeros((1, 3, 24, 32), np.uint8)
    img[0, 0, 2:4, 6:8] = 255                      # one 2 x 2 cell: row 1, column 3 of the red channel
    c = coarse(img).reshape(3, 12, 16)
    assert c[0, 1, 3] == 1 and c.sum() == 1


def test_targets_are_k_steps_ahead_inside_the_episode():
    e, k = episodes(2), 5
    st = compute_stats(e)
    img, state, ok = future_targets(e, st, 0.0, 1.0, k)
    assert ok.tolist() == ([True] * 7 + [False] * 5) * 2
    assert np.allclose(img[3], coarse(e[0].image)[8]) and np.allclose(img[12], coarse(e[1].image)[5])
    assert np.allclose(state[12], (e[1].state[5] - st.state_mean) / st.state_std)


def test_l1_ignores_frames_without_a_future():
    p, t = torch.zeros(2, 3), torch.tensor([[1.0, 1, 1], [9, 9, 9]])
    assert l1(p, t, torch.tensor([True, False])) == 1
    assert l1(p, t, torch.tensor([False, False])) == 0


def test_arms_start_equal_and_the_none_arm_never_trains_the_heads_into_the_policy(monkeypatch):
    kw = dict(seed=1, epochs=1, chunk=4, batch_size=16, log=lambda *_: None)
    a, b, c = (train(episodes(), arm, **kw)[0].act.state_dict() for arm in ("none", "none", "image"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)
    monkeypatch.setitem(ARMS, "image", (0.0, 0.0))      # same weights as `none`: the arm name must not matter
    d = train(episodes(), "image", **kw)[0].act.state_dict()
    assert all(torch.equal(a[k], d[k]) for k in a)


@pytest.mark.parametrize("gain, text", [(0.2, "the loss helps in this setup"), (0.0, "no difference shown"), (-0.2, "it hurts")])
def test_decision_needs_every_pair(gain, text):
    noise = [0.05, -0.05] * 8
    rows = {("none", s): {"success": 0.5} for s in range(16)}
    rows |= {("image", s): {"success": 0.5 + gain + noise[s]} for s in range(16)}
    assert slice11.compare(rows, "image", range(16))["decision"] == text
    del rows["image", 7]
    assert slice11.compare(rows, "image", range(16)) == {"pairs": 15, "decision": None}


def test_plan_numbers_match_the_target_check():
    plan = (ROOT / "docs/slice11_plan.md").read_text()
    d = json.loads((ROOT / "runs/slice11_targets.json").read_text())
    assert f"| joint state (15 numbers) | {d['state_r2_from_state_actions']:.2f} |" in plan
    assert (f"| camera image averaged to 12 x 16 cells | {d['image_r2_from_state_actions']:.2f} | "
            f"{d['image_r2_from_state_actions_image']:.2f} |") in plan
    assert ARMS == {"none": (0, 0), "image": (0.5, 0), "state": (0, 0.5)} and len(slice11.SEEDS) == 16


def test_demo_check_accepts_rounding_and_stops_on_a_real_difference():
    import slice11_check_demos as C
    want = json.loads(Path(C.REF).read_text())
    assert len(want["lengths"]) == 200 and sum(want["lengths"]) == 14487
    got = json.loads(json.dumps(want))
    got["action_last"][3][2] += 1e-4
    assert C.problem(got, want) is None
    got["action_last"][3][2] += 1e-2
    assert "action_last differs" in C.problem(got, want)
    got["lengths"][0] += 1
    assert "lengths differ" in C.problem(got, want)


def test_no_table_while_a_main_run_is_missing(tmp_path):
    from types import SimpleNamespace
    (tmp_path / "none_s0.json").write_text(json.dumps({"settings": {}, "success": 1.0, "history": [{}]}))
    with pytest.raises(SystemExit, match="lacks 31 runs"):
        slice11.merge(SimpleNamespace(out=str(tmp_path), table=str(tmp_path / "t.json")))


def test_kaggle_code_cells_compile_and_the_notebook_is_the_generated_one():
    sys.path.insert(0, str(ROOT / "kaggle"))
    import make_slice11 as M
    for c in M.build("x")["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and not src.startswith("%%"):
            compile(src, "cell", "exec")
    a, b = (json.dumps(M.build("x", s)) for s in ([99], [4, 5, 6, 7]))
    assert a.replace("TRAIN_SEEDS = [99]", "TRAIN_SEEDS = [4, 5, 6, 7]") == b
    path = ROOT / "kaggle/slice11.ipynb"
    if path.exists():
        nb = json.loads(path.read_text())
        rev = "".join(nb["cells"][2]["source"]).split("checkout -q ")[1].split()[0]
        assert nb == M.build(rev)
    assert M.SIM in (ROOT / "requirements.txt").read_text() and f"so-arm100-il@{M.IL}" in (ROOT / "README.md").read_text()


def test_readme_result_is_the_run_file():
    from slice11_text import lines
    text, decision = lines()
    readme = (ROOT / "README.md").read_text()
    for t in text:
        assert t in readme, t
    assert decision == "no difference shown" and f"**By the rule: {decision}.**" in readme
    d = json.loads((ROOT / "runs/slice11.json").read_text())
    rows = {(a, s): {"success": d["arms"][a]["success"][str(s)]} for a in ARMS for s in range(16)}
    assert slice11.compare(rows, "image", range(16)) == d["main_image_minus_none"]
