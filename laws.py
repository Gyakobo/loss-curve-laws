"""
Loss-curve laws: predict the validation loss at every step from the learning-rate schedule.

Notation. A run makes updates 0, 1, ..., T-1 with learning rates eta[0..T-1]; "the loss at
step s" is measured after s updates, so it depends on eta[0..s-1]. W is the number of warmup
updates, and eta[W-1] is the peak LR.

Laws (each fitted on a few runs, then asked to predict runs it never saw):

  tissue   Tissue, Wang & Wang (2024), "Scaling Law with Learning Rate Annealing",
           arXiv:2408.11029:
               L(s) = L0 + A * S1(s)^-alpha - C * S2(s)
           S1(s) = sum of all LRs so far, warmup steps counted at the peak LR (as in the paper).
           S2(s) = sum_{i<s} m_i with the "annealing momentum" m_i = lam * m_{i-1} + (eta_{i-1} - eta_i),
           i.e. S2 = sum_i sum_{k<=i} (eta_{k-1} - eta_k) * lam^(i-k). The paper's default lam = 0.999;
           here lam is fixed at 0.999 ("tissue") or fitted ("tissue_lam"). Warmup steps do not
           enter S2 by default (their LR differences are negative); s2_warmup=True includes them.

  mpl      Luo et al. (ICLR 2025), "A Multi-Power Law for Loss Curve Prediction Across Learning
           Rate Schedules", arXiv:2503.12811. With t = s - W post-warmup updates, eta_0 = peak,
           eta_j = LR of the j-th post-warmup update:
               L(t) = L0 + A * (S1(t) + S_W)^-alpha - LD(t)
               LD(t) = B * sum_{k=1..t} (eta_{k-1} - eta_k) * G(eta_k^-gamma * S_k(t))
               G(x) = 1 - (C*x + 1)^-beta,   S_k(t) = sum_{tau=k..t} eta_tau,
               S1(t) = S_1(t),   S_W = sum of the warmup LRs.

  mpl_log  The multi-power law in its beta -> 0 limit, where B and beta are no longer separately
           identifiable and only their product is: G(x) ~ beta * ln(1 + C*x), so
               LD(t) = B * sum_{k=1..t} (eta_{k-1} - eta_k) * ln(1 + C * eta_k^-gamma * S_k(t))
           with B standing for the old B*beta. Added after the seed-0 fits, in which mpl's beta ran
           to its lower bound (to ~1e-7 with wider bounds) at every model size (PROTOCOL.md, changes).

  relax    Added in the extension (PROTOCOL.md, "Extension"), designed on the seed-0 TinyStories
           runs after both laws above overestimated the gain from an abrupt LR drop. The loss is a
           progress term plus a "noise floor" that follows a smoothed copy of the LR:
               L(s) = L0 + A * S1(s)^-alpha + sum_j K_j * e_j(s)
               e_j(s) = exponential moving average, time constant tau_j steps, of (eta / peak)^p
           with two components (one fast, one slow). A drop lowers the floor over tau_j steps
           instead of at once or in proportion to the LR area, and the floor can rise again
           when the LR does (re-warmup). Parameters: L0, A, alpha, K0, tau0, K1, tau1, p.

  noanneal Baseline with no annealing term: L(s) = L0 + A * S1(s)^-alpha (tissue with C = 0).
           It cannot tell schedules apart except through the LR area, so it shows how much the
           annealing term of each law is worth.

Everything here is numpy/scipy only, so it runs and is tested without a GPU or PyTorch.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter


# ---------------------------------------------------------------------------
# one measured (or synthetic) loss curve
# ---------------------------------------------------------------------------
@dataclass
class Curve:
    name: str
    eta: np.ndarray          # LR of every update, length >= max(steps)
    warmup: int
    steps: np.ndarray        # steps at which the loss was measured
    loss: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.eta = np.asarray(self.eta, dtype=np.float64)
        self.steps = np.asarray(self.steps, dtype=np.int64)
        self.loss = np.asarray(self.loss, dtype=np.float64)
        if self.steps.max() > len(self.eta):
            raise ValueError(f"{self.name}: loss measured past the end of the LR array")

    def window(self, min_step=0, max_step=None):
        """The same curve restricted to min_step <= step <= max_step."""
        keep = self.steps >= min_step
        if max_step is not None:
            keep &= self.steps <= max_step
        return Curve(self.name, self.eta, self.warmup, self.steps[keep], self.loss[keep],
                     dict(self.meta))


# ---------------------------------------------------------------------------
# schedule features (computed once per curve, cached)
# ---------------------------------------------------------------------------
def s1(curve, warmup_at_peak=False):
    """Sum of LRs so far. warmup_at_peak=True counts every warmup step at the peak LR, as
    Tissue et al. (2024, Sec. 3.4) do ("compute S1 and S2 assuming a constant LR value eta_max
    in the warmup stage")."""
    eta = curve.eta
    if warmup_at_peak:
        eta = eta.copy()
        eta[:curve.warmup] = eta[curve.warmup - 1]
    cs = np.concatenate([[0.0], np.cumsum(eta)])
    return cs[curve.steps]


def s2_momentum(curve, lam, include_warmup=False):
    eta, W = curve.eta, curve.warmup
    delta = np.zeros_like(eta)
    delta[1:] = eta[:-1] - eta[1:]
    if not include_warmup:
        delta[:W] = 0.0          # also delta[W-1]; eta[W-1] is the peak, so delta[W] = peak - eta[W]
    m = lfilter([1.0], [1.0, -lam], delta)
    cs = np.concatenate([[0.0], np.cumsum(m)])
    return cs[curve.steps]


class _MPLFeatures:
    """Pre-computed pieces of the multi-power law for one curve.

    For eval point t and every k <= t at which the LR changed (eta_{k-1} != eta_k), keep
    delta_k, eta_k and S_k(t). The `bin` option merges runs of `bin` consecutive changes into
    one (summed delta, LR and S at the block's first step): exact for bin = 1, an approximation
    that speeds up smoothly decaying schedules (cosine) otherwise.
    """

    def __init__(self, curve, bin=1):
        W = curve.warmup
        peak = curve.eta[W - 1]
        post = curve.eta[W:]                                    # eta_1, eta_2, ...
        eta = np.concatenate([[peak], post])                    # eta_0 = peak
        delta = eta[:-1] - eta[1:]                              # delta_k for k = 1..len(post)
        c1 = np.concatenate([[0.0], np.cumsum(post)])           # c1[t] = S1(t)
        self.s_w = float(np.sum(curve.eta[:W]))
        t = curve.steps - W
        if np.any(t < 0):
            raise ValueError(f"{curve.name}: MPL needs steps >= warmup; use curve.window(min_step)")
        self.t = t
        self.s1 = c1[t]
        k = np.nonzero(np.abs(delta) > 0)[0] + 1                # k values with a change
        if bin > 1 and len(k) > 0:
            groups = np.arange(len(k)) // bin
            first = np.searchsorted(groups, np.arange(groups[-1] + 1))
            d = np.add.reduceat(delta[k - 1], first)
            k = k[first]
        else:
            d = delta[k - 1]
        self.d = d                                              # (n_k,)
        self.eta_k = np.maximum(eta[k], 1e-12 * peak)           # (n_k,); LR 0 -> tiny
        # S_k(t) = c1[t] - c1[k-1], only for k <= t
        S = c1[t][:, None] - c1[k - 1][None, :]
        self.mask = (k[None, :] <= t[:, None])
        self.S = np.where(self.mask, S, 0.0)                    # (n_eval, n_k)

    def ld(self, B, C, beta, gamma):
        if self.d.size == 0:
            return np.zeros_like(self.s1)
        x = self.eta_k[None, :] ** (-gamma) * self.S
        G = 1.0 - (C * x + 1.0) ** (-beta)
        return B * (np.where(self.mask, G, 0.0) @ self.d)

    def ld_log(self, B, C, gamma):
        if self.d.size == 0:
            return np.zeros_like(self.s1)
        x = self.eta_k[None, :] ** (-gamma) * self.S
        return B * (np.where(self.mask, np.log1p(C * x), 0.0) @ self.d)


# ---------------------------------------------------------------------------
# the laws
# ---------------------------------------------------------------------------
class Law:
    name = ""
    params = ()        # parameter names
    log_params = ()    # fitted in log space (must be > 0)
    bounds = {}        # name -> (lo, hi) in natural units

    def __init__(self, **opts):
        self.opts = opts
        self._cache = {}

    def features(self, curve):
        key = (id(curve), curve.name, len(curve.steps))
        if key not in self._cache:
            self._cache[key] = self._features(curve)
        return self._cache[key]

    def predict(self, theta, curve):
        return self._predict(dict(zip(self.params, theta)), self.features(curve))

    def inits(self, curves):
        """Starting points for the multi-start fit (natural units)."""
        raise NotImplementedError


class NoAnneal(Law):
    name = "noanneal"
    # S1 as in tissue (warmup at the peak LR), so noanneal is exactly tissue with C = 0
    params = ("L0", "A", "alpha")
    log_params = ("A", "alpha")
    bounds = {"L0": (0.0, 10.0), "A": (1e-6, 1e3), "alpha": (1e-3, 3.0)}

    def _features(self, c):
        return {"s1": s1(c, self.opts.get("warmup_at_peak", True))}

    def _predict(self, p, f):
        return p["L0"] + p["A"] * f["s1"] ** (-p["alpha"])

    def inits(self, curves):
        lmin = min(c.loss.min() for c in curves)
        return [dict(L0=lmin - d, A=a, alpha=al)
                for d in (0.05, 0.3, 0.8) for a in (0.5, 2.0) for al in (0.2, 0.5, 1.0)]


class Tissue(Law):
    name = "tissue"
    params = ("L0", "A", "alpha", "C")
    log_params = ("A", "alpha", "C")
    bounds = {"L0": (0.0, 10.0), "A": (1e-6, 1e3), "alpha": (1e-3, 3.0), "C": (1e-6, 1e3)}

    def __init__(self, lam=0.999, s2_warmup=False, warmup_at_peak=True, **opts):
        super().__init__(lam=lam, s2_warmup=s2_warmup, warmup_at_peak=warmup_at_peak, **opts)

    def _features(self, c):
        return {"s1": s1(c, self.opts["warmup_at_peak"]),
                "s2": s2_momentum(c, self.opts["lam"], self.opts["s2_warmup"])}

    def _predict(self, p, f):
        return p["L0"] + p["A"] * f["s1"] ** (-p["alpha"]) - p["C"] * f["s2"]

    def inits(self, curves):
        lmin = min(c.loss.min() for c in curves)
        return [dict(L0=lmin - d, A=a, alpha=al, C=cc)
                for d in (0.05, 0.3, 0.8) for a in (0.5, 2.0) for al in (0.3, 0.8)
                for cc in (0.1, 1.0, 10.0)]


class TissueLam(Law):
    """Tissue et al. with the momentum decay lam fitted too (logit-free: fit 1 - lam in log)."""
    name = "tissue_lam"
    params = ("L0", "A", "alpha", "C", "one_minus_lam")
    log_params = ("A", "alpha", "C", "one_minus_lam")
    bounds = {"L0": (0.0, 10.0), "A": (1e-6, 1e3), "alpha": (1e-3, 3.0), "C": (1e-6, 1e3),
              "one_minus_lam": (1e-5, 0.5)}

    def _features(self, c):
        return {"s1": s1(c, self.opts.get("warmup_at_peak", True)), "curve": c}

    def _predict(self, p, f):
        s2 = s2_momentum(f["curve"], 1.0 - p["one_minus_lam"], self.opts.get("s2_warmup", False))
        return p["L0"] + p["A"] * f["s1"] ** (-p["alpha"]) - p["C"] * s2

    def inits(self, curves):
        return [dict(**d, one_minus_lam=oml) for d in Tissue().inits(curves)[::3]
                for oml in (1e-3, 1e-2)]


class MultiPower(Law):
    name = "mpl"
    params = ("L0", "A", "alpha", "B", "C", "beta", "gamma")
    log_params = ("A", "alpha", "B", "C", "beta", "gamma")
    bounds = {"L0": (0.0, 10.0), "A": (1e-6, 1e3), "alpha": (1e-3, 3.0), "B": (1e-6, 1e4),
              "C": (1e-6, 1e4), "beta": (1e-3, 5.0), "gamma": (1e-3, 2.0)}

    def __init__(self, bin=1, **opts):
        super().__init__(bin=bin, **opts)

    def _features(self, c):
        return _MPLFeatures(c, bin=self.opts["bin"])

    def _predict(self, p, f):
        return (p["L0"] + p["A"] * (f.s1 + f.s_w) ** (-p["alpha"])
                - f.ld(p["B"], p["C"], p["beta"], p["gamma"]))

    def inits(self, curves):
        lmin = min(c.loss.min() for c in curves)
        return [dict(L0=lmin - d, A=a, alpha=al, B=b, C=cc, beta=be, gamma=0.5)
                for d in (0.1, 0.5) for a in (0.5, 2.0) for al in (0.3, 0.8)
                for b in (30.0, 300.0) for cc in (0.5, 5.0) for be in (0.4, 1.0)]


class MultiPowerLog(MultiPower):
    name = "mpl_log"
    params = ("L0", "A", "alpha", "B", "C", "gamma")
    log_params = ("A", "alpha", "B", "C", "gamma")
    bounds = {"L0": (0.0, 10.0), "A": (1e-6, 1e3), "alpha": (1e-3, 3.0), "B": (1e-6, 1e4),
              "C": (1e-9, 1e4), "gamma": (1e-3, 6.0)}

    def _predict(self, p, f):
        return (p["L0"] + p["A"] * (f.s1 + f.s_w) ** (-p["alpha"])
                - f.ld_log(p["B"], p["C"], p["gamma"]))

    def inits(self, curves):
        lmin = min(c.loss.min() for c in curves)
        return [dict(L0=lmin - d, A=a, alpha=al, B=b, C=cc, gamma=g)
                for d in (0.1, 0.5) for a in (0.5, 2.0) for al in (0.3, 0.8)
                for b in (10.0, 50.0) for cc in (1e-3, 0.1) for g in (0.5, 1.5)]


class Relax(Law):
    name = "relax"
    params = ("L0", "A", "alpha", "K0", "tau0", "K1", "tau1", "p")
    log_params = ("A", "alpha", "K0", "tau0", "K1", "tau1", "p")
    bounds = {"L0": (0.0, 10.0), "A": (1e-6, 1e3), "alpha": (1e-3, 3.0), "K0": (1e-4, 10.0),
              "tau0": (1.0, 1e5), "K1": (1e-4, 10.0), "tau1": (1.0, 1e5), "p": (0.05, 3.0)}

    def __init__(self, warmup_at_peak=True, **opts):
        super().__init__(warmup_at_peak=warmup_at_peak, **opts)

    def _features(self, c):
        return {"s1": s1(c, self.opts["warmup_at_peak"]), "x": c.eta / c.eta.max(),
                "steps": c.steps}

    @staticmethod
    def ema(x, tau, steps):
        """e[s] after s updates: e <- e + (1 - a) * (x_i - e), a = exp(-1/tau), e = 0 at s = 0."""
        a = np.exp(-1.0 / tau)
        e = lfilter([1.0 - a], [1.0, -a], x)
        return np.concatenate([[0.0], e])[steps]

    def _predict(self, p, f):
        xp = f["x"] ** p["p"]
        return (p["L0"] + p["A"] * f["s1"] ** (-p["alpha"])
                + p["K0"] * self.ema(xp, p["tau0"], f["steps"])
                + p["K1"] * self.ema(xp, p["tau1"], f["steps"]))

    def inits(self, curves):
        lmin = min(c.loss.min() for c in curves)
        return [dict(L0=lmin - d, A=a, alpha=al, K0=k, tau0=50.0, K1=k, tau1=2000.0, p=pp)
                for d in (0.05, 0.3) for a in (0.5, 2.0) for al in (0.3, 0.8)
                for k in (0.05, 0.2) for pp in (0.5, 1.0)]


LAWS = {cls.name: cls for cls in (NoAnneal, Tissue, TissueLam, MultiPower, MultiPowerLog, Relax)}


def make_law(name, **opts):
    return LAWS[name](**opts)


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------
@dataclass
class Fit:
    law: Law
    theta: np.ndarray
    cost: float
    n_points: int
    n_starts: int
    success: bool

    @property
    def params(self):
        return dict(zip(self.law.params, map(float, self.theta)))

    def predict(self, curve):
        return self.law.predict(self.theta, curve)


def _to_z(law, p):
    return np.array([np.log(p[n]) if n in law.log_params else p[n] for n in law.params])


def _from_z(law, z):
    return np.array([np.exp(v) if n in law.log_params else v for n, v in zip(law.params, z)])


def fit(law, curves, huber_delta=0.005, max_starts=None, seed=0, max_nfev=2000):
    """Fit `law` jointly to `curves` (Huber loss on the raw loss, multi-start); best fit wins.

    huber_delta: residual size (in nats) above which errors count linearly, not quadratically;
    0.005 is roughly a few times the eval noise of a 20-batch validation estimate (my pick).
    """
    lo = _to_z(law, {n: b[0] for n, b in law.bounds.items()})
    hi = _to_z(law, {n: b[1] for n, b in law.bounds.items()})
    y = np.concatenate([c.loss for c in curves])

    def resid(z):
        th = _from_z(law, z)
        r = np.concatenate([law.predict(th, c) for c in curves]) - y
        return np.where(np.isfinite(r), r, 1e3)

    starts = law.inits(curves)
    if max_starts is not None and len(starts) > max_starts:
        rng = np.random.default_rng(seed)
        starts = [starts[i] for i in rng.choice(len(starts), max_starts, replace=False)]
    best = None
    for p0 in starts:
        z0 = np.clip(_to_z(law, p0), lo + 1e-9, hi - 1e-9)
        try:
            r = least_squares(resid, z0, bounds=(lo, hi), loss="huber", f_scale=huber_delta,
                              x_scale="jac", max_nfev=max_nfev)
        except (ValueError, FloatingPointError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError(f"{law.name}: every start failed")
    return Fit(law, _from_z(law, best.x), float(best.cost), len(y), len(starts),
               bool(best.success))


# ---------------------------------------------------------------------------
# scoring a prediction
# ---------------------------------------------------------------------------
def metrics(pred, curve):
    err = np.asarray(pred) - curve.loss
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((curve.loss - curve.loss.mean()) ** 2))
    return dict(mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2))),
                max_abs=float(np.max(np.abs(err))),
                r2=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
                final_err=float(err[-1]), final_abs=float(abs(err[-1])),
                n=int(len(err)))
