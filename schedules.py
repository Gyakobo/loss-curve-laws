"""
Learning-rate schedules used to test loss-curve laws.

Every schedule is a function of the step that returns a multiplier of the peak LR:

    lr(step) = peak_lr * factor(step, spec)

All schedules share the same linear warmup, so for step < warmup they are identical.

  constant  warmup, then 1 forever (the trunk that WSD and step-decay runs branch from)
  cosine    warmup, then cosine decay from 1 to `final_ratio` over the remaining steps
  linear    warmup, then linear decay from 1 to `final_ratio`
  wsd       warmup, constant, then a cooldown to 0 over the last `cooldown_frac` of the steps;
            shape "linear" (1 - p) or "sqrt" (1 - sqrt(p)), p going 0 -> 1
  step      warmup, constant, then multiplied down at fixed points: `step_at` are fractions of
            the run ("0.6,0.8"), `step_factors` the multiplier from each point on ("0.3,0.1")
  knots     warmup, then piecewise linear through `knots`, "frac:mult" pairs ("0.5:1,0.5:0.3,
            0.65:0.3,0.7:1,0.8:1,1:0"); a repeated fraction is a jump, so the LR may also rise
            (re-warmup). Starts at 1 and stays 1 up to the first knot.
  rsqrt     warmup, then inverse square root: sqrt(warmup / (step + 1))

Key property (tests/test_schedules.py): a wsd or step schedule equals the constant schedule for
every step before `branch_start(spec)`, so such a run can resume from a constant-LR trunk's
checkpoint taken at that step.
"""
import math
from dataclasses import dataclass

SCHEDULES = ("constant", "cosine", "linear", "wsd", "step", "knots", "rsqrt")
SHAPES = ("linear", "sqrt")
BRANCHABLE = ("wsd", "step", "knots")


def floats(s):
    return [float(x) for x in s.split(",") if x.strip()] if s else []


def knot_list(s):
    """'0.5:1,0.5:0.3,1:0' -> [(0.5, 1.0), (0.5, 0.3), (1.0, 0.0)]"""
    out = []
    for item in (s or "").split(","):
        if item.strip():
            a, b = item.split(":")
            out.append((float(a), float(b)))
    return out


@dataclass(frozen=True)
class ScheduleSpec:
    schedule: str = "cosine"
    steps: int = 12000          # total optimizer steps of the run
    warmup: int = 300
    final_ratio: float = 0.1    # cosine, linear
    cooldown_frac: float = 0.2  # wsd: fraction of all steps spent cooling down
    cooldown_shape: str = "sqrt"  # wsd
    step_at: str = ""           # step: comma-separated fractions of `steps`, increasing
    step_factors: str = ""      # step: multiplier from each point on, decreasing
    knots: str = ""             # knots: "frac:mult,..." (see module docstring)

    def __post_init__(self):
        if self.schedule not in SCHEDULES:
            raise ValueError(f"unknown schedule {self.schedule!r}")
        if self.schedule == "wsd":
            if self.cooldown_shape not in SHAPES:
                raise ValueError(f"unknown cooldown shape {self.cooldown_shape!r}")
            if not 0.0 < self.cooldown_frac <= 1.0:
                raise ValueError("cooldown_frac must be in (0, 1]")
        if self.schedule == "step":
            at, fac = floats(self.step_at), floats(self.step_factors)
            if not at or len(at) != len(fac):
                raise ValueError("step needs step_at and step_factors of the same length")
            if any(b <= a for a, b in zip(at, at[1:])) or not (0 < at[0] and at[-1] < 1):
                raise ValueError("step_at must be increasing fractions in (0, 1)")
            if any(not 0 < f < 1 for f in fac) or any(b >= a for a, b in zip(fac, fac[1:])):
                raise ValueError("step_factors must be decreasing values in (0, 1)")
        if self.schedule == "knots":
            kn = knot_list(self.knots)
            if not kn or kn[0][1] != 1.0 or not 0 < kn[0][0] < 1:
                raise ValueError("knots must start with a knot inside the run at multiplier 1")
            if any(b[0] < a[0] for a, b in zip(kn, kn[1:])) or kn[-1][0] > 1:
                raise ValueError("knot fractions must be non-decreasing and <= 1")
            if any(m < 0 or m > 1 for _, m in kn):
                raise ValueError("knot multipliers must be in [0, 1]")
        if self.schedule in BRANCHABLE and branch_start(self) < self.warmup:
            raise ValueError("the decay would start before warmup ends")


def _step_points(spec):
    return [int(round(a * spec.steps)) for a in floats(spec.step_at)]


def branch_start(spec):
    """First step whose LR differs from the constant schedule (wsd, step), else None."""
    if spec.schedule == "wsd":
        return spec.steps - int(round(spec.cooldown_frac * spec.steps))
    if spec.schedule == "step":
        return _step_points(spec)[0]
    if spec.schedule == "knots":
        # the first knot: the multiplier is 1 at every step before it (it starts at 1 there)
        return int(round(knot_list(spec.knots)[0][0] * spec.steps))
    return None


# kept for the WSD-repo name
cooldown_start = branch_start


def factor(step, spec):
    """LR multiplier for the update made at `step` (0-based)."""
    if step < spec.warmup:
        return (step + 1) / spec.warmup
    s = spec.schedule
    if s == "constant":
        return 1.0
    if s in ("cosine", "linear"):
        p = min(1.0, (step - spec.warmup) / max(1, spec.steps - spec.warmup))
        r = spec.final_ratio
        if s == "cosine":
            return r + 0.5 * (1.0 - r) * (1.0 + math.cos(math.pi * p))
        return r + (1.0 - r) * (1.0 - p)
    if s == "rsqrt":
        return math.sqrt(spec.warmup / (step + 1))
    if s == "knots":
        kn = knot_list(spec.knots)
        if step < branch_start(spec):
            return 1.0
        x = step / spec.steps
        f = kn[0][1]
        for (a, fa), (b, fb) in zip(kn, kn[1:]):
            if x >= b:
                f = fb
            elif x >= a:
                f = fa if b == a else fa + (fb - fa) * (x - a) / (b - a)
                break
        return f
    if s == "step":
        f = 1.0
        for point, mult in zip(_step_points(spec), floats(spec.step_factors)):
            if step >= point:
                f = mult
        return f
    # wsd
    cs = branch_start(spec)
    if step < cs:
        return 1.0
    p = min(1.0, (step - cs) / max(1, spec.steps - cs))
    if spec.cooldown_shape == "linear":
        return 1.0 - p
    return 1.0 - math.sqrt(p)


def lr_array(spec, peak_lr, steps=None):
    """LR of every update 0 .. steps-1 (default: the whole run), as a list."""
    n = spec.steps if steps is None else steps
    return [peak_lr * factor(i, spec) for i in range(n)]
