"""
Fit the loss-curve laws to finished runs and score their predictions on held-out runs.

    python fit.py pick_lr                 # after configs/1_lr_sweep.yaml: best peak LR per size
    python fit.py fit                     # fits + predictions + metrics -> analysis/
    python fit.py fit --config configs/fit.yaml --results results --out analysis

How runs are grouped. A group is one model size, one peak LR and one seed; every law is fitted
separately in every group. Inside a group a run is named by its *role*, e.g. "cosine@12000",
"wsd_sqrt0.2@12000", "constant@24000" (the run name without the LR and seed). A role in a fit
set may carry a step cap, "constant@24000:12000", which uses only steps <= 12000 of that run.

Branch runs (WSD or step decays resumed from a constant trunk) only log from their branch
point; their earlier steps are copied from the trunk, which is the same run up to there.

Outputs in --out:
  fits.json        fitted parameters per group x law x fit set
  predictions.csv  every observed point next to every law's prediction
  metrics.csv      MAE, RMSE, R^2, max |error|, final-step error per held-out run
  noise.csv        seed-to-seed spread of each role's final loss (groups that differ only by seed)
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from dataclasses import fields

import numpy as np
import yaml

import laws
from schedules import ScheduleSpec, lr_array

SPEC_FIELDS = {f.name for f in fields(ScheduleSpec)}


# ---------------------------------------------------------------------------
# loading runs
# ---------------------------------------------------------------------------
def read_csv(path):
    with open(path) as f:
        return [{k: (float(v) if v not in ("", "None") else None) for k, v in r.items()}
                for r in csv.DictReader(f)]


def role_of(summary):
    cfg = summary["config"]
    name = summary["name"].split("_lr")[0].replace("_branch", "")
    return f"{name}@{cfg['steps']}"


def group_of(cfg):
    data = cfg.get("data_tag") or ""
    return f"L{cfg['n_layer']}d{cfg['n_embd']}_lr{cfg['lr']:g}" + (f"_{data}" if data else "")


def load_runs(results_dir):
    """All finished runs as dict: name -> {summary, rows (trunk-stitched), curve}."""
    summaries = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(p) as f:
            s = json.load(f)
        if s.get("diverged"):
            continue
        summaries[s["name"]] = s
    runs = {}
    for name, s in summaries.items():
        cfg = s["config"]
        rows = read_csv(os.path.join(results_dir, name + ".csv"))
        if cfg.get("trunk"):
            trunk_csv = os.path.join(results_dir, cfg["trunk"] + ".csv")
            if not os.path.exists(trunk_csv):
                print(f"[warn] {name}: trunk {cfg['trunk']} not found, skipped")
                continue
            start = s["start_step"]
            rows = [r for r in read_csv(trunk_csv) if r["step"] < start] + rows
        spec = ScheduleSpec(**{k: v for k, v in cfg.items() if k in SPEC_FIELDS})
        eta = np.array(lr_array(spec, cfg["lr"]))
        pts = [(int(r["step"]), r["val_loss"]) for r in rows if r["val_loss"] is not None]
        steps, loss = map(np.array, zip(*pts))
        curve = laws.Curve(name, eta, cfg["warmup"], steps, loss,
                           meta=dict(role=role_of(s), group=group_of(cfg), seed=cfg["seed"],
                                     final_big=s.get("final_val_loss_big")))
        runs[name] = dict(summary=s, curve=curve)
    return runs


def parse_role(entry):
    role, _, cap = entry.partition(":")
    return role, (int(cap) if cap else None)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_fit(a):
    with open(a.config) as f:
        conf = yaml.safe_load(f)
    min_step = int(conf.get("min_step", 1000))
    exclude = set(conf.get("exclude_roles", []))
    runs = {k: v for k, v in load_runs(a.results).items()
            if v["curve"].meta["role"] not in exclude}
    by_group = defaultdict(dict)          # (group, seed) -> role -> curve
    for r in runs.values():
        c = r["curve"]
        by_group[(c.meta["group"], c.meta["seed"])][c.meta["role"]] = c
    os.makedirs(a.out, exist_ok=True)

    fits, pred_rows, metric_rows = [], [], []
    for (group, seed), roles in sorted(by_group.items()):
        for fs_name, fs_roles in conf["fit_sets"].items():
            wanted = [parse_role(e) for e in fs_roles]
            missing = [r for r, _ in wanted if r not in roles]
            if missing:
                print(f"[skip] {group} s{seed} {fs_name}: missing {missing}")
                continue
            train = [roles[r].window(min_step, cap) for r, cap in wanted]
            for law_name, law_opts in conf["laws"].items():
                law_opts = dict(law_opts or {})
                max_starts = law_opts.pop("max_starts", None)
                law = laws.make_law(law_name, **law_opts)
                f = laws.fit(law, train, huber_delta=float(conf.get("huber_delta", 0.005)),
                             max_starts=max_starts)
                scorer = laws.make_law(law_name, **{**law_opts, "bin": 1}) \
                    if law_name.startswith("mpl") else law  # score with the exact law
                fits.append(dict(group=group, seed=seed, fit_set=fs_name, law=law_name,
                                 params=f.params, cost=f.cost, n_points=f.n_points,
                                 n_starts=f.n_starts, success=f.success))
                print(f"{group} s{seed} {fs_name:4s} {law_name:10s} "
                      + " ".join(f"{k}={v:.4g}" for k, v in f.params.items()))
                caps = dict(wanted)
                for role, c in sorted(roles.items()):
                    cw = c.window(min_step)
                    pred = scorer.predict(f.theta, cw)
                    in_fit = role in caps
                    for st, ob, pr in zip(cw.steps, cw.loss, pred):
                        seen = in_fit and (caps[role] is None or st <= caps[role])
                        pred_rows.append(dict(group=group, seed=seed, fit_set=fs_name,
                                              law=law_name, role=role, step=int(st),
                                              observed=float(ob), predicted=float(pr),
                                              in_fit=seen))
                    # held-out part only: whole run, or the steps past the cap
                    if in_fit and caps[role] is None:
                        continue
                    hold = cw if not in_fit else cw.window(caps[role] + 1)
                    if len(hold.steps) == 0:
                        continue
                    m = laws.metrics(scorer.predict(f.theta, hold), hold)
                    metric_rows.append(dict(group=group, seed=seed, fit_set=fs_name,
                                            law=law_name, role=role,
                                            scope="extrapolate" if in_fit else "unseen", **m))

    with open(os.path.join(a.out, "fits.json"), "w") as fh:
        json.dump(fits, fh, indent=1)
    write_csv(os.path.join(a.out, "predictions.csv"), pred_rows)
    write_csv(os.path.join(a.out, "metrics.csv"), metric_rows)
    write_csv(os.path.join(a.out, "noise.csv"), noise_rows(runs))
    print(f"\n{len(fits)} fits, {len(metric_rows)} scored predictions -> {a.out}/")


def noise_rows(runs):
    """Seed-to-seed spread of each role's final (big-eval) loss within a size/LR group."""
    vals = defaultdict(list)
    for r in runs.values():
        c = r["curve"]
        if c.meta["final_big"] is not None:
            vals[(c.meta["group"], c.meta["role"])].append(c.meta["final_big"])
    return [dict(group=g, role=role, n_seeds=len(v), mean=float(np.mean(v)),
                 sd=float(np.std(v, ddof=1)))
            for (g, role), v in sorted(vals.items()) if len(v) >= 2]


def cmd_pick_lr(a):
    """Per model size, the peak LR whose WSD branch reached the lowest final loss in the sweep."""
    best = {}
    sizes = {"256": "s", "384": "m", "512": "l", "640": "xl"}
    for p in glob.glob(os.path.join(a.results, "*.json")):
        with open(p) as f:
            s = json.load(f)
        cfg = s["config"]
        if (s.get("diverged") or cfg["schedule"] != "wsd" or cfg["steps"] != a.sweep_steps
                or cfg.get("data_tag")):
            continue
        key = sizes.get(str(cfg["n_embd"]), f"d{cfg['n_embd']}")
        loss = s["final_val_loss_big"]
        if key not in best or loss < best[key][1]:
            best[key] = (cfg["lr"], loss)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "best_lr.yaml")
    old = {}
    if os.path.exists(path):
        with open(path) as f:
            old = yaml.safe_load(f) or {}
    new = {**old, **{k: float(v[0]) for k, v in best.items()}}
    with open(path, "w") as f:
        f.write("# written by `python fit.py pick_lr`; m comes from the WSD study (see PROTOCOL.md)\n")
        yaml.safe_dump(new, f, sort_keys=True)
    for k, (lr, loss) in sorted(best.items()):
        print(f"{k}: lr {lr:g} (final loss {loss:.4f})")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        if not rows:
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["fit", "pick_lr"])
    p.add_argument("--config", default="configs/fit.yaml")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="analysis")
    p.add_argument("--sweep_steps", type=int, default=6000)
    a = p.parse_args(argv)
    {"fit": cmd_fit, "pick_lr": cmd_pick_lr}[a.command](a)


if __name__ == "__main__":
    main()
