"""
Answer the protocol's research questions from `python fit.py fit` output (PROTOCOL.md).

    python scripts/rq_tables.py                   # reads analysis/, results/; writes analysis/rq*.csv

Pass bar for a run: |final-step error| <= max(0.01, 2 * seed SD of that run's role in the M model).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fit as F  # noqa: E402
import laws  # noqa: E402

SIZE = {"L4d256_lr0.0024": "S", "L6d384_lr0.0012": "M", "L8d512_lr0.0012": "L"}
LAWS = ["tissue", "tissue_lam", "mpl", "mpl_log"]
M_GROUP = "L6d384_lr0.0012"
# the extension's runs and fit set are left out here, so these tables stay those of v1.0.0;
# the extension's questions are answered by scripts/rq_extension.py
EXT_ROLES = {"step0.8x0.3@12000", "step0.4-0.6-0.8x0.5-0.25-0.125@12000", "knots-rewarm@12000",
             "knots-lin10@12000", "rsqrt@12000"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="analysis")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    out = lambda name: os.path.join(a.analysis, name)  # noqa: E731

    noise = pd.read_csv(out("noise.csv")).query("group == @M_GROUP").set_index("role").sd
    bar = lambda role: max(0.01, 2 * noise.get(role, 0.0))  # noqa: E731
    m = pd.read_csv(out("metrics.csv"))
    m["size"] = m.group.map(SIZE)
    m = m[m["size"].notna() & ~m.role.isin(EXT_ROLES) & (m.fit_set != "F4")].copy()
    m["passes"] = [abs(e) <= bar(r) for e, r in zip(m.final_err, m.role)]
    print("seed SD of final loss, M model:\n", noise.round(4).to_string())

    # RQ1 / RQ2: unseen 12k runs, seed 0
    u0 = m[(m.scope == "unseen") & m.role.str.endswith("@12000") & (m.seed == 0)]
    rq1 = u0.groupby(["fit_set", "law", "size"]).agg(
        n=("role", "size"), passed=("passes", "sum"), median_final_abs=("final_abs", "median"))
    rq1["frac"] = rq1.passed / rq1.n
    rq1.round(4).to_csv(out("rq1_pass_table.csv"))
    print("\nRQ1 passed / n:\n", rq1.passed.unstack("size").to_string())
    rows = []
    for fs in sorted(u0.fit_set.unique()):
        holds = rq1.loc[fs].groupby("law").frac.min().ge(0.8)
        p = u0[u0.fit_set == fs].pivot_table(index=["size", "role"], columns="law", values="final_abs")
        for a_, b_ in [("mpl", "tissue"), ("mpl_log", "tissue"), ("mpl", "tissue_lam")]:
            d = (p[a_] - p[b_]).round(6)
            d = d[d != 0]
            w = int((d < 0).sum())
            rows.append(dict(fit_set=fs, a=a_, b=b_, a_better=w, n=len(d),
                             p_sign_test=binomtest(w, len(d)).pvalue))
        print(f"{fs}: law holds (>= 80% at every size):", holds.to_dict())
    rq2 = pd.DataFrame(rows)
    rq2.to_csv(out("rq2_sign_tests.csv"), index=False)
    print("\nRQ2:\n", rq2.round(3).to_string(index=False))

    # RQ3a: horizon (F3 fits on steps <= 12k)
    h = m[(m.fit_set == "F3") & m.law.isin(LAWS) & (m.seed == 0)
          & ((m.scope == "extrapolate") | ~m.role.str.endswith("@12000"))]
    h.to_csv(out("rq3_horizon.csv"), index=False)
    print("\nRQ3a horizon, passes of", h.groupby("law").size().iloc[0], ":", h.groupby("law").passes.sum().to_dict())

    # RQ3c: fitted exponents by size vs seed spread of M
    fj = pd.DataFrame(json.load(open(out("fits.json"))))
    fj = fj[(fj.fit_set == "F3") & fj.law.isin(LAWS) & fj.group.isin(SIZE)].copy()
    fj["size"] = fj.group.map(SIZE)
    pp = pd.DataFrame([dict(law=r.law, size=r["size"], seed=r.seed, param=k, value=r.params[k])
                       for _, r in fj.iterrows() for k in ("alpha", "gamma", "B", "C") if k in r.params])
    tab = (pp[pp.seed == 0].pivot_table(index=["law", "param"], columns="size", values="value")[["S", "M", "L"]]
           .join(pp[pp["size"] == "M"].groupby(["law", "param"]).value.agg(M_seed_mean="mean", M_seed_sd="std")))
    tab["range_over_seed_sd"] = (tab[["S", "M", "L"]].max(axis=1) - tab[["S", "M", "L"]].min(axis=1)) / tab.M_seed_sd
    tab.to_csv(out("rq3_size_params.csv"))

    # RQ3b: peak-LR transfer, M model; fitted at 1.2e-3 on F3, scored at the other LRs
    runs = F.load_runs(a.results)
    def roles(group):
        return {r["curve"].meta["role"]: r["curve"] for r in runs.values()
                if r["curve"].meta["group"] == group and r["curve"].meta["seed"] == 0}
    base = roles(M_GROUP)
    f3 = [base["constant@24000"].window(1000, 12000), base["cosine@12000"].window(1000),
          base["wsd_sqrt0.2@12000"].window(1000)]
    opts = {"tissue": {}, "tissue_lam": {}, "mpl": {"bin": 10}, "mpl_log": {"bin": 10}}
    starts = {"tissue": None, "tissue_lam": 12, "mpl": 16, "mpl_log": 16}
    rows = []
    for ln in LAWS:
        ft = laws.fit(laws.make_law(ln, **opts[ln]), f3, max_starts=starts[ln])
        scorer = laws.make_law(ln, **({"bin": 1} if ln.startswith("mpl") else {}))
        for lr in ("0.0006", "0.0024"):
            for role, c in sorted(roles(f"L6d384_lr{lr}").items()):
                cw = c.window(1000)
                e = float(scorer.predict(ft.theta, cw)[-1] - cw.loss[-1])
                rows.append(dict(peak_lr=float(lr), law=ln, role=role, final_err=e, passes=abs(e) <= bar(role)))
    lrt = pd.DataFrame(rows)
    lrt.to_csv(out("rq3_lr_transfer.csv"), index=False)
    print("\nRQ3b peak-LR transfer |error| range:", round(lrt.final_err.abs().min(), 3), "-",
          round(lrt.final_err.abs().max(), 3), "| passes:", int(lrt.passes.sum()), "of", len(lrt))


if __name__ == "__main__":
    main()
