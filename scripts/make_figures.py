"""
Draw the paper's five figures from `python fit.py fit` output.

    python scripts/make_figures.py                # reads analysis/, results/; writes figures/*.png

Figures are sized for a 7.2-inch page width at 400 dpi.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fit as F  # noqa: E402
import laws  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "xtick.direction": "out",
                     "ytick.direction": "out"})
BLUE, RED, GREEN = "#4C72B0", "#C44E52", "#55A868"
M_GROUP = "L6d384_lr0.0012"


def letter(ax, s):
    ax.text(-0.16, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def fig1(pr, path):
    """Held-out step and WSD runs of the M model, seed 0, from step 6000."""
    P = pr[(pr.group == M_GROUP) & (pr.seed == 0) & (pr.step >= 6000)]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    panels = [("step0.8x0.1@12000", "2-stage step (x0.1 at 80%)", [9600]),
              ("wsd_linear0.2@12000", "WSD, linear cooldown 20%", [9600]),
              ("step0.6-0.8x0.3-0.1@12000", "3-stage step (x0.3, x0.1)", [7200, 9600])]
    for ax, (role, title, drops) in zip(axs, panels):
        d = P[P.role == role]
        o = d[(d.law == "mpl") & (d.fit_set == "F3")]
        ax.plot(o.step / 1000, o.observed, "o", ms=2.0, color="0.15", zorder=3)
        for ln, col in (("tissue", BLUE), ("mpl", RED), ("relax", GREEN)):
            q = d[(d.law == ln) & (d.fit_set == "F3")]
            ax.plot(q.step / 1000, q.predicted, "-", lw=1.4, color=col)
        if role.startswith("step0.6"):
            q = d[(d.law == "mpl") & (d.fit_set == "F3s")]
            ax.plot(q.step / 1000, q.predicted, "--", lw=1.4, color=RED)
        for s in drops:
            ax.axvline(s / 1000, color="0.65", lw=0.7, ls=":", zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Step (thousands)")
        ax.margins(0.04)
    axs[0].set_ylabel("Validation loss (nats)")
    for ax, s in zip(axs, "abc"):
        letter(ax, s)
    handles = [Line2D([], [], marker="o", ls="none", ms=3, color="0.15"), Line2D([], [], color=BLUE, lw=1.4),
               Line2D([], [], color=RED, lw=1.4), Line2D([], [], color=RED, lw=1.4, ls="--"),
               Line2D([], [], color=GREEN, lw=1.4)]
    fig.legend(handles, ["observed", "Tissue et al.", "Multi-power law", "Multi-power law, fitted with a step run",
                         "relax (designed on these runs)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.6)
    fig.savefig(path)
    plt.close(fig)


def fig2(m, path):
    """Final-step error on the unseen 12k runs, F3 fits, seed 0, per size."""
    size = {"L4d256_lr0.0024": "S (3M)", "L6d384_lr0.0012": "M (11M)", "L8d512_lr0.0012": "L (25M)"}
    m = m.assign(size=m.group.map(size))
    u = m[(m.fit_set == "F3") & (m.seed == 0) & m["size"].notna() & (m.scope == "unseen")
          & m.role.str.endswith("@12000")]
    order = ["cosine_to0@12000", "linear_to0@12000", "wsd_linear0.1@12000", "wsd_linear0.2@12000",
             "wsd_linear0.4@12000", "step0.6-0.8x0.3-0.1@12000", "step0.8x0.1@12000"]
    names = ["cosine to 0", "linear to 0", "WSD 10%", "WSD 20%", "WSD 40%", "3-stage step", "2-stage step"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.06})
    y = np.arange(len(order))
    for ax, sz in zip(axs, size.values()):
        ax.axvspan(-0.01, 0.01, color="0.9", zorder=0)
        ax.axvline(0, color="0.6", lw=0.6, zorder=0)
        for ln, mk, off, col, lab in [("tissue", "o", -0.12, BLUE, "Tissue et al."),
                                      ("mpl", "s", 0.12, RED, "Multi-power law")]:
            q = u[(u["size"] == sz) & (u.law == ln)].set_index("role").reindex(order)
            ax.plot(q.final_err, y + off, mk, ms=4, color=col, label=lab, ls="none")
        ax.set_title(sz)
        ax.set_xlim(-0.12, 0.08)
        ax.set_xlabel("Final-loss error (nats)")
    axs[0].set_yticks(y, names)
    axs[0].invert_yaxis()
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.04))
    fig.savefig(path)
    plt.close(fig)


def fig3(results, path):
    """M model at three peak LRs; Tissue et al.'s law fitted at 1.2e-3 only."""
    runs = F.load_runs(results)
    def roles(g):
        return {r["curve"].meta["role"]: r["curve"] for r in runs.values()
                if r["curve"].meta["group"] == g and r["curve"].meta["seed"] == 0}
    base = roles(M_GROUP)
    ft = laws.fit(laws.make_law("tissue"), [base["constant@24000"].window(1000, 12000),
                                            base["cosine@12000"].window(1000), base["wsd_sqrt0.2@12000"].window(1000)])
    col = {"0.0006": "#8172B2", "0.0012": "0.15", "0.0024": "#55A868"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, role, title in [(axs[0], "constant@12000", "Constant LR"),
                            (axs[1], "wsd_sqrt0.2@12000", "WSD (sqrt cooldown, 20%)")]:
        for lr in ("0.0006", "0.0012", "0.0024"):
            R = roles(f"L6d384_lr{lr}")
            c = (R.get(role) or R["constant@24000"]).window(1000, 12000)
            ax.plot(c.steps[::3] / 1000, c.loss[::3], "o", ms=2.2, color=col[lr], zorder=3)
            ax.plot(c.steps / 1000, laws.make_law("tissue").predict(ft.theta, c), "-", lw=1.4, color=col[lr],
                    label=f"peak LR {float(lr):g}" + (" (fitted)" if lr == "0.0012" else ""))
        ax.set_title(title)
        ax.set_xlabel("Step (thousands)")
        ax.margins(0.04)
    axs[0].set_ylabel("Validation loss (nats)")
    axs[1].legend(loc="upper right")
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


EXT_GROUPS = [("L4d256_lr0.0024", "TinyStories S"), ("L6d384_lr0.0012", "TinyStories M"),
              ("L8d512_lr0.0012", "TinyStories L"), ("L10d640_lr0.0006", "TinyStories XL"),
              ("L4d256_lr0.0024_fwe", "FineWeb-Edu S"), ("L6d384_lr0.0012_fwe", "FineWeb-Edu M")]
EXT_ROLES = {"step0.8x0.3@12000", "step0.4-0.6-0.8x0.5-0.25-0.125@12000", "knots-rewarm@12000",
             "knots-lin10@12000", "rsqrt@12000"}


def fig4(m, path):
    """Final-step error on the confirmatory runs (new schedules; all of XL and FineWeb-Edu), seed 0."""
    names = dict(EXT_GROUPS)
    u = m[m.group.isin(names) & (m.seed == 0) & (m.scope == "unseen") & m.role.str.endswith("@12000")]
    new_data = u.group.str.endswith("_fwe") | u.group.str.startswith("L10")
    u = u[new_data | u.role.isin(EXT_ROLES)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.06})
    y = np.arange(len(EXT_GROUPS))
    for ax, fs in zip(axs, ("F3", "F4")):
        ax.axvspan(-0.01, 0.01, color="0.9", zorder=0)
        ax.axvline(0, color="0.6", lw=0.6, zorder=0)
        for ln, off, col, lab in [("tissue", -0.22, BLUE, "Tissue et al."), ("mpl_log", 0.0, RED, "Multi-power law"),
                                  ("relax", 0.22, GREEN, "relax")]:
            q = u[(u.fit_set == fs) & (u.law == ln)]
            yy = q.group.map({g: i for i, (g, _) in enumerate(EXT_GROUPS)}) + off
            rs = q.role == "rsqrt@12000"
            ax.plot(q.final_err[~rs], yy[~rs], "o", ms=3, color=col, alpha=0.75, ls="none", label=lab)
            ax.plot(q.final_err[rs], yy[rs], "o", ms=4, mfc="none", mec=col, mew=1.0, ls="none")
        ax.set_title({"F3": "Fit set F3 (constant, cosine, WSD)", "F4": "Fit set F4 (F3 + abrupt step)"}[fs])
        ax.set_xlabel("Final-loss error (nats)")
        ax.set_xlim(-0.08, 0.12)
    axs[0].set_yticks(y, [n for _, n in EXT_GROUPS])
    axs[0].invert_yaxis()
    h, lab = axs[0].get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ms=4, mfc="none", mec="0.3", ls="none"))
    lab.append("inverse-sqrt schedule")
    for ax, s_ in zip(axs, "ab"):
        letter(ax, s_)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.9, bottom=0.25, wspace=0.06)
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.55, 0.0))
    fig.savefig(path)
    plt.close(fig)


def fig5(pr, path):
    """The inverse-sqrt run, M model, both datasets; F4 fits."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, (g, title) in zip(axs, [("L6d384_lr0.0012", "TinyStories, M"), ("L6d384_lr0.0012_fwe", "FineWeb-Edu, M")]):
        d = pr[(pr.group == g) & (pr.seed == 0) & (pr.role == "rsqrt@12000") & (pr.fit_set == "F4")]
        o = d[d.law == "tissue"]
        ax.plot(o.step / 1000, o.observed, "o", ms=2.0, color="0.15", zorder=3, label="observed")
        for ln, col, lab in (("tissue", BLUE, "Tissue et al."), ("mpl_log", RED, "Multi-power law"),
                             ("relax", GREEN, "relax")):
            q = d[d.law == ln]
            ax.plot(q.step / 1000, q.predicted, "-", lw=1.4, color=col, label=lab)
        ax.set_title(title)
        ax.set_xlabel("Step (thousands)")
        ax.margins(0.04)
    axs[0].set_ylabel("Validation loss (nats)")
    axs[1].legend(loc="upper right")
    for ax, s_ in zip(axs, "ab"):
        letter(ax, s_)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="analysis")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pr = pd.read_csv(os.path.join(a.analysis, "predictions.csv"))
    fig1(pr, os.path.join(a.out, "fig1_step_vs_wsd.png"))
    fig2(pd.read_csv(os.path.join(a.analysis, "metrics.csv")), os.path.join(a.out, "fig2_final_errors.png"))
    fig3(a.results, os.path.join(a.out, "fig3_peak_lr.png"))
    fig4(pd.read_csv(os.path.join(a.analysis, "metrics.csv")), os.path.join(a.out, "fig4_new_data.png"))
    fig5(pr, os.path.join(a.out, "fig5_rsqrt.png"))
    print("figures ->", a.out)


if __name__ == "__main__":
    main()
