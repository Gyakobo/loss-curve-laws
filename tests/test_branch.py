"""A run resumed from a constant-LR trunk must be the same run as one trained from scratch."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import tiny_cfg  # noqa: E402
from train import run  # noqa: E402

BRANCHES = [
    dict(schedule="wsd", cooldown_frac=0.25, cooldown_shape="linear"),
    dict(schedule="wsd", cooldown_frac=0.25, cooldown_shape="sqrt"),
    dict(schedule="step", step_at="0.75", step_factors="0.1"),
    dict(schedule="step", step_at="0.5,0.75", step_factors="0.3,0.1"),
]


@pytest.mark.parametrize("kw", BRANCHES)
def test_branch_equals_from_scratch(tmp_path, tiny_data, kw):
    scratch_rows, scratch = run(tiny_cfg(tmp_path, tiny_data, **kw), verbose=False)
    _, trunk = run(tiny_cfg(tmp_path, tiny_data, schedule="constant", steps=60, save_at="20,30"),
                   verbose=False)
    br_rows, br = run(tiny_cfg(tmp_path, tiny_data, trunk=trunk["name"], **kw), verbose=False)
    start = br["start_step"]
    assert start == (20 if kw.get("step_at", "").startswith("0.5") else 30)
    assert br["final_val_loss_big"] == scratch["final_val_loss_big"]      # bit-identical (fp32, CPU)
    tail = {r["step"]: r["val_loss"] for r in scratch_rows if r["step"] >= start}
    assert {r["step"]: r["val_loss"] for r in br_rows} == tail


def test_branch_rejects_mismatch_and_wrong_schedule(tmp_path, tiny_data):
    _, trunk = run(tiny_cfg(tmp_path, tiny_data, schedule="constant", steps=60, save_at="30"),
                   verbose=False)
    with pytest.raises(ValueError, match="lr"):
        run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", cooldown_frac=0.25, lr=1e-3,
                     trunk=trunk["name"]), verbose=False)
    with pytest.raises(FileNotFoundError):
        run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", cooldown_frac=0.5, trunk=trunk["name"]),
            verbose=False)
    with pytest.raises(ValueError, match="trunk"):
        run(tiny_cfg(tmp_path, tiny_data, schedule="cosine", trunk=trunk["name"]), verbose=False)
