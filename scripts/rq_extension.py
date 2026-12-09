"""
Answer the extension's research questions RQ5-RQ8 (PROTOCOL.md, "Extension") from
`python fit.py fit` output.

    python scripts/rq_extension.py        # reads analysis/; writes analysis/rq5..rq8*.csv

Pass bar for a run: |final-step error| <= max(0.01, 2 * seed SD of that run's role in the M
model of the same dataset). Seed 0 throughout (as RQ1).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

GROUPS = {  # group -> (dataset, size, non-embedding parameters)
    "L4d256_lr0.0024": ("TinyStories", "S", 12 * 4 * 256 ** 2),
    "L6d384_lr0.0012": ("TinyStories", "M", 12 * 6 * 384 ** 2),
    "L8d512_lr0.0012": ("TinyStories", "L", 12 * 8 * 512 ** 2),
    "L10d640_lr0.0006": ("TinyStories", "XL", 12 * 10 * 640 ** 2),
    "L4d256_lr0.0024_fwe": ("FineWeb-Edu", "S", 12 * 4 * 256 ** 2),
    "L6d384_lr0.0012_fwe": ("FineWeb-Edu", "M", 12 * 6 * 384 ** 2),
}
M_OF = {"TinyStories": "L6d384_lr0.0012", "FineWeb-Edu": "L6d384_lr0.0012_fwe"}
NEW = ["step0.8x0.3@12000", "step0.4-0.6-0.8x0.5-0.25-0.125@12000", "knots-rewarm@12000",
       "knots-lin10@12000", "rsqrt@12000"]
LAWS = ["noanneal", "tissue", "tissue_lam", "mpl", "mpl_log", "relax"]
FIT_SETS = ["F3", "F4"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="analysis")
    a = ap.parse_args(argv)
    out = lambda name: os.path.join(a.analysis, name)  # noqa: E731

    noise = pd.read_csv(out("noise.csv"))
    sd = {(g, r): s for g, r, s in zip(noise.group, noise.role, noise.sd)}
    m = pd.read_csv(out("metrics.csv"))
    m = m[m.group.isin(GROUPS) & (m.seed == 0) & (m.scope == "unseen")
          & m.role.str.endswith("@12000") & m.fit_set.isin(FIT_SETS)].copy()
    m["dataset"] = m.group.map(lambda g: GROUPS[g][0])
    m["size"] = m.group.map(lambda g: GROUPS[g][1])
    m["params"] = m.group.map(lambda g: GROUPS[g][2])
    m["bar"] = [max(0.01, 2 * sd.get((M_OF[d], r), 0.0)) for d, r in zip(m.dataset, m.role)]
    m["passes"] = m.final_abs <= m.bar
    m["new_schedule"] = m.role.isin(NEW)
    # confirmatory data for relax: the new schedules everywhere, every run of FineWeb-Edu and XL
    m["confirmatory"] = m.new_schedule | (m.dataset == "FineWeb-Edu") | (m["size"] == "XL")
    m.to_csv(out("rq_ext_scored.csv"), index=False)
    keys = ["dataset", "size", "fit_set", "law"]

    print("pass bar (nats) by dataset, role:")
    print(m.drop_duplicates(["dataset", "role"]).pivot(index="role", columns="dataset", values="bar")
          .round(4).to_string())

    # RQ5: the five new schedules
    r5 = (m[m.new_schedule].groupby(keys)
          .agg(n=("role", "size"), passed=("passes", "sum"), max_abs=("final_abs", "max")))
    r5.to_csv(out("rq5_new_schedules.csv"))
    print("\nRQ5 new schedules, passed of 5:")
    print(r5.passed.unstack("law")[LAWS].to_string())
    per = m[m.new_schedule & m.law.isin(["tissue", "mpl_log", "relax"])].pivot_table(
        index=["fit_set", "role"], columns="law", values="final_err", aggfunc="median")
    per.round(3).to_csv(out("rq5_by_schedule.csv"))
    print("\nRQ5 median signed final error over sizes and datasets:\n", per.round(3).to_string())

    # RQ6: headline rule on the new data (FineWeb-Edu S/M, XL)
    r6 = m.groupby(keys).agg(n=("role", "size"), passed=("passes", "sum"),
                             median_abs=("final_abs", "median"), max_abs=("final_abs", "max"))
    r6["frac"] = r6.passed / r6.n
    r6.to_csv(out("rq6_pass_all.csv"))
    new_data = r6.reset_index()
    new_data = new_data[(new_data.dataset == "FineWeb-Edu") | (new_data["size"] == "XL")]
    holds = new_data.groupby(["fit_set", "law"]).frac.min().ge(0.8).unstack("law")[LAWS]
    print("\nRQ6 passed/n on new data:")
    print(new_data.assign(pn=new_data.passed.astype(str) + "/" + new_data.n.astype(str))
          .pivot_table(index=["fit_set", "dataset", "size"], columns="law", values="pn",
                       aggfunc="first")[LAWS].to_string())
    print("holds (>= 80% at every new-data size):\n", holds.to_string())

    # RQ7: scale trend on TinyStories S, M, L, XL
    ts = m[m.dataset == "TinyStories"]
    r7 = ts.groupby(["fit_set", "law", "size", "params"]).final_abs.median().reset_index()
    rows = []
    for (fs, ln), d in r7.groupby(["fit_set", "law"]):
        d = d.sort_values("params")
        rho, p = spearmanr(d.params, d.final_abs)
        rows.append(dict(fit_set=fs, law=ln, **{s: v for s, v in zip(d["size"], d.final_abs)},
                         spearman_rho=rho, p=p))
    r7t = pd.DataFrame(rows)
    r7t.to_csv(out("rq7_scale_trend.csv"), index=False)
    print("\nRQ7 median |final error| by size (TinyStories):\n",
          r7t.round(4).to_string(index=False))

    # RQ8: relax against tissue and mpl_log on the confirmatory data
    c = m[m.confirmatory]
    rows = []
    for fs in FIT_SETS:
        p = c[c.fit_set == fs].pivot_table(index=["dataset", "size", "role"], columns="law",
                                           values="final_abs")
        for other in ("tissue", "mpl_log"):
            d = (p["relax"] - p[other]).round(6)
            d = d[d != 0]
            w = int((d < 0).sum())
            rows.append(dict(fit_set=fs, vs=other, relax_better=w, n=len(d),
                             p_sign_test=binomtest(w, len(d)).pvalue,
                             median_abs_relax=float(p["relax"].median()),
                             median_abs_other=float(p[other].median())))
    r8 = pd.DataFrame(rows)
    r8.to_csv(out("rq8_relax_sign_tests.csv"), index=False)
    print("\nRQ8 sign tests (confirmatory runs):\n", r8.round(4).to_string(index=False))
    h8 = (c.groupby(keys).passes.mean().reset_index()
          .groupby(["fit_set", "law"]).passes.min().unstack("law")[LAWS])
    h8.round(3).to_csv(out("rq8_min_pass_frac.csv"))
    print("\nRQ8 lowest pass fraction over dataset x size, confirmatory runs:\n",
          h8.round(2).to_string())


if __name__ == "__main__":
    main()
