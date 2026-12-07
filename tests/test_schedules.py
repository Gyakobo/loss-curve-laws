import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schedules import ScheduleSpec, branch_start, factor, lr_array  # noqa: E402

ALL = [
    ScheduleSpec(schedule="constant", steps=1000, warmup=50),
    ScheduleSpec(schedule="cosine", steps=1000, warmup=50),
    ScheduleSpec(schedule="cosine", steps=1000, warmup=50, final_ratio=0.0),
    ScheduleSpec(schedule="linear", steps=1000, warmup=50, final_ratio=0.0),
    ScheduleSpec(schedule="wsd", steps=1000, warmup=50, cooldown_frac=0.2, cooldown_shape="sqrt"),
    ScheduleSpec(schedule="wsd", steps=1000, warmup=50, cooldown_frac=0.4, cooldown_shape="linear"),
    ScheduleSpec(schedule="step", steps=1000, warmup=50, step_at="0.8", step_factors="0.1"),
    ScheduleSpec(schedule="step", steps=1000, warmup=50, step_at="0.6,0.8", step_factors="0.3,0.1"),
]


@pytest.mark.parametrize("spec", ALL)
def test_shared_warmup_and_range(spec):
    for s in range(spec.steps):
        f = factor(s, spec)
        assert 0.0 <= f <= 1.0
        if s < spec.warmup:
            assert f == (s + 1) / spec.warmup
    assert factor(spec.warmup - 1, spec) == 1.0          # warmup ends at the peak


@pytest.mark.parametrize("spec", [s for s in ALL if s.schedule in ("wsd", "step")])
def test_equals_constant_before_branch_point(spec):
    const = ScheduleSpec(schedule="constant", steps=spec.steps, warmup=spec.warmup)
    b = branch_start(spec)
    assert all(factor(s, spec) == factor(s, const) for s in range(b))
    assert factor(b, spec) < 1.0 or spec.schedule == "wsd"   # wsd's first cooldown step is 1 - 0
    assert factor(b + 1, spec) < 1.0


def test_step_values():
    spec = ALL[-1]
    assert branch_start(spec) == 600
    assert factor(599, spec) == 1.0 and factor(600, spec) == 0.3
    assert factor(799, spec) == 0.3 and factor(800, spec) == 0.1 and factor(999, spec) == 0.1


def test_linear_and_cosine_endpoints():
    lin, cos0 = ALL[3], ALL[2]
    assert factor(lin.warmup, lin) == 1.0
    assert factor(lin.steps, lin) == pytest.approx(0.0)
    assert factor(cos0.steps, cos0) == pytest.approx(0.0)
    assert factor(ALL[1].steps, ALL[1]) == pytest.approx(0.1)


def test_lr_array():
    arr = lr_array(ALL[4], 2e-3)
    assert len(arr) == 1000 and max(arr) == pytest.approx(2e-3)


@pytest.mark.parametrize("kw", [
    dict(schedule="nope"),
    dict(schedule="wsd", cooldown_shape="cubic"),
    dict(schedule="wsd", cooldown_frac=0.0),
    dict(schedule="step", step_at="0.8", step_factors=""),
    dict(schedule="step", step_at="0.8,0.6", step_factors="0.3,0.1"),
    dict(schedule="step", step_at="0.6,0.8", step_factors="0.1,0.3"),
    dict(schedule="step", step_at="0.01", step_factors="0.1"),     # before warmup ends
])
def test_rejects_bad_specs(kw):
    with pytest.raises(ValueError):
        ScheduleSpec(steps=1000, warmup=50, **kw)


def test_knots_and_rsqrt():
    from schedules import ScheduleSpec, branch_start, factor
    sp = ScheduleSpec(schedule="knots", steps=12000, knots="0.4:1,0.4:0.3,0.55:0.3,0.6:1,0.8:1,1:0")
    assert branch_start(sp) == 4800
    assert all(factor(i, sp) == 1.0 for i in range(300, 4800))
    assert factor(4800, sp) == 0.3 and factor(6599, sp) == 0.3
    assert abs(factor(6900, sp) - 0.65) < 1e-9 and factor(7200, sp) == 1.0
    assert factor(9599, sp) == 1.0 and abs(factor(10800, sp) - 0.5) < 1e-9
    lin10 = ScheduleSpec(schedule="knots", steps=12000, knots="0.8:1,1:0.1")
    assert branch_start(lin10) == 9600 and factor(9600, lin10) == 1.0
    assert abs(factor(11999, lin10) - 0.1) < 1e-3
    rs = ScheduleSpec(schedule="rsqrt", steps=12000)
    assert factor(299, rs) == 1.0 and abs(factor(1199, rs) - 0.5) < 1e-12
