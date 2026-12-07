"""
Run every config in one or more sweep files, one run at a time.

    python sweep.py configs/1_lr_sweep.yaml
    python sweep.py configs/2_main.yaml --dry_run     # list runs + time estimate, run nothing

A sweep file has a `base` (shared settings) plus `sweep` (lists of values; every combination
becomes a run) and/or `runs` (explicit runs merged on top of `base`). Runs execute in file
order, so put trunks before the branches that need them.

Two conveniences:
  - lr: BEST_<KEY> (e.g. BEST_S, BEST_M, BEST_L) is replaced by the value under <key> in
    configs/best_lr.yaml (one peak LR per model size, written by `python analyze.py pick_lr`).
  - string values may use {placeholders} filled from the run itself, e.g.
        trunk: "constant_lr{lr:g}_steps24000{size_tag}_s{seed}"
    where {size_tag} is the model-size part of a run name ("" for the default 6x384 model).

Each run is a separate `python train.py ...` process, so one crash doesn't kill the sweep.
Finished runs are skipped, so Ctrl+C and re-running the same command resumes the sweep.
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_LR_FILE = os.path.join(HERE, "configs", "best_lr.yaml")
# seconds per step on the RTX 3070 Ti, batch 32 x 256, incl. evals, by n_embd
# (measured by configs/0_pilot.yaml, 2026-12-02)
SEC_PER_STEP = {256: 0.089, 384: 0.11, 512: 0.18, 640: 0.40}   # 640: estimate, not measured


def load_best_lr():
    if not os.path.exists(BEST_LR_FILE):
        return {}
    with open(BEST_LR_FILE) as f:
        return yaml.safe_load(f) or {}


def defaults():
    """TrainConfig defaults, so {seed} etc. work in templates even when not set explicitly."""
    from dataclasses import fields
    from train import TrainConfig
    return {f.name: f.default for f in fields(TrainConfig)}


def size_tag(run):
    d = defaults()
    arch = tuple(int(run.get(k, d[k])) for k in ("n_layer", "n_head", "n_embd"))
    tag = "" if arch == (6, 6, 384) else f"_L{arch[0]}d{arch[2]}"
    data = run.get("data_tag", d["data_tag"])
    return tag + (f"_{data}" if data else "")


def resolve(run, best):
    run = dict(run)
    lr = run.get("lr")
    if isinstance(lr, str) and lr.startswith("BEST_"):
        key = lr[len("BEST_"):].lower()
        if key not in best:
            raise SystemExit(f"{lr} used but {BEST_LR_FILE} has no '{key}': run the LR sweep and "
                             f"`python fit.py pick_lr` first")
        run["lr"] = float(best[key])
    for k, v in list(run.items()):
        if isinstance(v, str) and "{" in v:
            run[k] = v.format(**{**defaults(), **run, "size_tag": size_tag(run)})
    return run


def expand(path, best):
    with open(path) as f:
        spec = yaml.safe_load(f)
    base = spec.get("base", {}) or {}
    runs = []
    if "sweep" in spec:
        keys = list(spec["sweep"].keys())
        for values in itertools.product(*[spec["sweep"][k] for k in keys]):
            runs.append({**base, **dict(zip(keys, values))})
    for r in spec.get("runs", []) or []:
        runs.append({**base, **r})
    return [resolve(r, best) for r in runs]


def steps_trained(run):
    """Steps this run actually trains (a branch only trains from its branch point)."""
    from schedules import ScheduleSpec, branch_start
    d = {**defaults(), **run}
    steps = int(d["steps"])
    if run.get("trunk"):
        spec = ScheduleSpec(schedule=d["schedule"], steps=steps, warmup=int(d["warmup"]),
                            cooldown_frac=float(d["cooldown_frac"]),
                            cooldown_shape=d["cooldown_shape"], step_at=str(d["step_at"]),
                            step_factors=str(d["step_factors"]), knots=str(d["knots"]))
        return steps - branch_start(spec)
    return steps


def sec_per_step(run):
    return SEC_PER_STEP.get(int(run.get("n_embd", 384)), 0.2)


def to_args(run):
    out = []
    for k, v in run.items():
        out += [f"--{k}", str(v)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    best = load_best_lr()
    runs = [r for c in a.configs for r in expand(c, best)]
    total_h = sum(steps_trained(r) * sec_per_step(r) for r in runs) / 3600
    print(f"{len(runs)} runs, about {total_h:.1f} GPU-hours if none are already done\n")
    for i, r in enumerate(runs, 1):
        print(f"  {i:3d}. ~{steps_trained(r) * sec_per_step(r) / 60:4.0f} min  {r}")
    if a.dry_run:
        return

    failed, t0 = [], time.time()
    for i, r in enumerate(runs, 1):
        print(f"\n===== [{i}/{len(runs)}] {r}  (sweep time so far {(time.time() - t0) / 3600:.1f} h)",
              flush=True)
        code = subprocess.call([sys.executable, os.path.join(HERE, "train.py"), *to_args(r)])
        if code != 0:
            print(f"!!!!! run failed with exit code {code}, continuing", flush=True)
            failed.append(r)
    print(f"\nsweep finished in {(time.time() - t0) / 3600:.1f} h, {len(failed)} failed")
    for r in failed:
        print("  failed:", r)


if __name__ == "__main__":
    main()
