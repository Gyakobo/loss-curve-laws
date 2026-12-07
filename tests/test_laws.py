import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import laws  # noqa: E402
from schedules import ScheduleSpec, lr_array  # noqa: E402

W, PEAK = 20, 1e-3


def curve(steps=400, every=10, **kw):
    spec = ScheduleSpec(steps=steps, warmup=W, **kw)
    s = np.arange(W, steps + 1, every)
    return laws.Curve(kw["schedule"], np.array(lr_array(spec, PEAK)), W, s, np.zeros(len(s)))


def test_s2_momentum_equals_double_sum():
    c = curve(schedule="cosine")
    lam = 0.99
    eta = c.eta
    got = laws.s2_momentum(c, lam)
    for s, g in zip(c.steps, got):
        # S2(s) = sum_{i<s} sum_{W<=k<=i} (eta_{k-1} - eta_k) lam^(i-k)
        tot = sum((eta[k - 1] - eta[k]) * lam ** (i - k) for i in range(s) for k in range(W, i + 1))
        assert g == pytest.approx(tot, abs=1e-12)


def test_mpl_ld_equals_formula():
    c = curve(schedule="step", step_at="0.5,0.75", step_factors="0.3,0.1")
    B, C, beta, gamma = 50.0, 2.0, 0.4, 0.6
    f = laws._MPLFeatures(c)
    got = f.ld(B, C, beta, gamma)
    eta = np.concatenate([[c.eta[W - 1]], c.eta[W:]])
    for t, g in zip(c.steps - W, got):
        ld = 0.0
        for k in range(1, t + 1):
            S = eta[k:t + 1].sum()
            ld += (eta[k - 1] - eta[k]) * (1 - (C * eta[k] ** -gamma * S + 1) ** -beta)
        assert g == pytest.approx(B * ld, rel=1e-10, abs=1e-14)


def test_constant_lr_has_no_annealing_term():
    c = curve(schedule="constant")
    assert np.all(laws.s2_momentum(c, 0.999) == 0)
    assert np.all(laws._MPLFeatures(c).ld(10, 1, 0.5, 0.5) == 0)


def test_binning_is_close_to_exact():
    c = curve(steps=2000, schedule="cosine")
    th = dict(L0=1.5, A=0.5, alpha=0.5, B=100.0, C=2.0, beta=0.4, gamma=0.5)
    exact = laws.make_law("mpl", bin=1)
    binned = laws.make_law("mpl", bin=10)
    v = np.array([th[k] for k in exact.params])
    assert np.max(np.abs(exact.predict(v, c) - binned.predict(v, c))) < 1e-3


@pytest.mark.parametrize("name,truth", [
    ("tissue", dict(L0=1.6, A=0.5, alpha=0.6, C=0.2)),
    ("noanneal", dict(L0=1.6, A=0.5, alpha=0.6)),
])
def test_fit_recovers_known_parameters(name, truth):
    law = laws.make_law(name)
    cs = [curve(steps=2000, every=20, schedule=s) for s in ("constant", "cosine")]
    v = np.array([truth[k] for k in law.params])
    for c in cs:
        c.loss = law.predict(v, c)
    f = laws.fit(law, cs)
    for k, val in truth.items():
        assert f.params[k] == pytest.approx(val, rel=2e-2)
    m = laws.metrics(f.predict(cs[1]), cs[1])
    assert m["mae"] < 1e-4


def test_metrics():
    c = laws.Curve("x", np.ones(10), 1, np.arange(1, 5), np.array([1.0, 2.0, 3.0, 4.0]))
    m = laws.metrics(np.array([1.0, 2.0, 3.0, 5.0]), c)
    assert m["final_err"] == 1.0 and m["max_abs"] == 1.0 and m["mae"] == 0.25


def test_mpl_log_equals_formula_and_is_the_beta_limit():
    c = curve(schedule="step", step_at="0.5,0.75", step_factors="0.3,0.1")
    B, C, gamma = 30.0, 2.0, 0.6
    f = laws._MPLFeatures(c)
    got = f.ld_log(B, C, gamma)
    eta = np.concatenate([[c.eta[W - 1]], c.eta[W:]])
    for t, g in zip(c.steps - W, got):
        ld = sum((eta[k - 1] - eta[k]) * np.log1p(C * eta[k] ** -gamma * eta[k:t + 1].sum())
                 for k in range(1, t + 1))
        assert g == pytest.approx(B * ld, rel=1e-10, abs=1e-14)
    beta = 1e-7                                      # mpl with tiny beta and B/beta -> mpl_log
    assert np.allclose(f.ld(B / beta, C, beta, gamma), got, rtol=1e-5, atol=1e-9)


def test_mpl_log_fit_recovers_parameters():
    law = laws.make_law("mpl_log", bin=1)
    truth = dict(L0=1.6, A=0.5, alpha=0.5, B=30.0, C=0.1, gamma=1.0)
    cs = [curve(steps=2000, every=20, **kw) for kw in
          (dict(schedule="constant"), dict(schedule="cosine"),
           dict(schedule="wsd", cooldown_frac=0.2, cooldown_shape="sqrt"))]
    v = np.array([truth[k] for k in law.params])
    for c in cs:
        c.loss = law.predict(v, c)
    f = laws.fit(law, cs)
    held = curve(steps=2000, every=20, schedule="step", step_at="0.8", step_factors="0.1")
    held.loss = law.predict(v, held)
    assert laws.metrics(f.predict(held), held)["max_abs"] < 1e-3


def test_s1_warmup_at_peak():
    c = curve(schedule="constant")
    ramp, peak = laws.s1(c), laws.s1(c, warmup_at_peak=True)
    # warmup adds W*peak instead of sum (i+1)/W * peak = (W+1)/2 * peak
    assert np.allclose(peak - ramp, PEAK * (W - (W + 1) / 2))


def test_relax_fits_its_own_curves():
    """relax refits curves it generated (constant, cosine, WSD, step) and predicts a held-out one."""
    import numpy as np
    import laws
    from schedules import ScheduleSpec, lr_array
    specs = {"const": ScheduleSpec(schedule="constant", steps=6000),
             "cos": ScheduleSpec(schedule="cosine", steps=6000),
             "wsd": ScheduleSpec(schedule="wsd", steps=6000, cooldown_frac=0.2),
             "step": ScheduleSpec(schedule="step", steps=6000, step_at="0.8", step_factors="0.1"),
             "lin": ScheduleSpec(schedule="linear", steps=6000, final_ratio=0.0)}
    true = dict(L0=1.5, A=1.0, alpha=0.6, K0=0.08, tau0=40.0, K1=0.12, tau1=1500.0, p=1.0)
    law = laws.Relax()
    curves = {}
    for k, sp in specs.items():
        eta = np.array(lr_array(sp, 1e-3))
        c = laws.Curve(k, eta, 300, np.arange(500, 6001, 100), np.zeros(56))
        c.loss = law.predict([true[n] for n in law.params], c)
        curves[k] = c
    f = laws.fit(laws.Relax(), [curves[k] for k in ("const", "cos", "wsd", "step")], max_starts=8)
    err = f.predict(curves["lin"]) - curves["lin"].loss
    assert np.max(np.abs(err)) < 0.005
