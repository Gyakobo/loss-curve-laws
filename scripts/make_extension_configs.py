"""
Write the run configs of the extension (PROTOCOL.md, "Extension"), configs/5_* to configs/9_*.

    python scripts/make_extension_configs.py

Kept as a script so the five files stay consistent with one another.
"""
import os

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(HERE, "configs")

S = dict(n_layer=4, n_head=4, n_embd=256)
M = dict(n_layer=6, n_head=6, n_embd=384)
L = dict(n_layer=8, n_head=8, n_embd=512, micro_batch=8)
XL = dict(n_layer=10, n_head=10, n_embd=640, micro_batch=8)

TRUNK24 = "constant_lr{lr:g}_steps24000{size_tag}_s{seed}"
TRUNK12 = "constant_lr{lr:g}_steps12000{size_tag}_s{seed}"
SAVES = "4800,7200,9600,10800,19200"   # the same points as the original trunks

# new held-out schedules, all 12k steps; the first four branch off a trunk at 4800 or 9600
NEW = [
    dict(schedule="step", step_at="0.8", step_factors="0.3"),                    # smaller drop
    dict(schedule="step", step_at="0.4,0.6,0.8", step_factors="0.5,0.25,0.125"),  # staircase
    dict(schedule="knots", knots_tag="rewarm",                                    # LR goes back up
         knots="0.4:1,0.4:0.3,0.55:0.3,0.6:1,0.8:1,1:0"),
    dict(schedule="knots", knots_tag="lin10", knots="0.8:1,1:0.1"),               # WSD to 10 %
]
SCRATCH_NEW = [dict(schedule="rsqrt")]                                            # from scratch

# the original 12k roles (configs/2_main.yaml)
OLD_SCRATCH = [dict(schedule="cosine"), dict(schedule="cosine", final_ratio=0.0),
               dict(schedule="linear", final_ratio=0.0)]
OLD_BRANCH = [dict(schedule="wsd", cooldown_shape="sqrt", cooldown_frac=0.2),
              dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.1),
              dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.2),
              dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.4),
              dict(schedule="step", step_at="0.8", step_factors="0.1"),
              dict(schedule="step", step_at="0.6,0.8", step_factors="0.3,0.1")]


def run(size, lr, seed, extra=None, **kw):
    return {**size, "lr": lr, "seed": seed, **(extra or {}), **kw}


def full_set(size, lr, seed, extra=None, horizons=True, trunk_steps=24000):
    """Trunk, the original 12k roles, the new roles; optionally the 6k/24k horizon runs."""
    trunk = TRUNK24 if trunk_steps == 24000 else TRUNK12
    out = [run(size, lr, seed, extra, schedule="constant", steps=trunk_steps, save_at=SAVES,
               big_eval_at="6000,12000" if trunk_steps == 24000 else "6000")]
    out += [run(size, lr, seed, extra, steps=12000, **r) for r in OLD_SCRATCH + SCRATCH_NEW]
    if horizons:
        out.append(run(size, lr, seed, extra, schedule="cosine", steps=24000, big_eval_at="12000"))
    out += [run(size, lr, seed, extra, steps=12000, trunk=trunk, **r) for r in OLD_BRANCH + NEW]
    if horizons:
        out += [run(size, lr, seed, extra, steps=s, trunk=trunk, schedule="wsd",
                    cooldown_shape="sqrt", cooldown_frac=0.2) for s in (6000, 24000)]
    return out


def write(name, header, runs):
    with open(os.path.join(CFG, name), "w") as f:
        f.write(header)
        yaml.safe_dump({"base": {}, "runs": runs}, f, sort_keys=False, width=200,
                       default_flow_style=None)
    print(f"{name}: {len(runs)} runs")


FWE = dict(data_dir="data/fwe", data_tag="fwe")

if __name__ == "__main__":
    # 5: the new schedules on TinyStories, branching off the existing trunks (S, M, L seed 0;
    #    M seeds 1-2), plus rsqrt from scratch
    runs = []
    for size, lr, seeds in ((S, "BEST_S", (0,)), (M, "BEST_M", (0, 1, 2)), (L, "BEST_L", (0,))):
        for sd in seeds:
            runs += [run(size, lr, sd, steps=12000, trunk=TRUNK24, **r) for r in NEW]
            runs += [run(size, lr, sd, steps=12000, **r) for r in SCRATCH_NEW]
    write("5_new_schedules.yaml",
          "# Extension, part 1: five new held-out schedules on TinyStories (PROTOCOL.md, Extension).\n"
          "# Branches need the original trunks' checkpoints at steps 4800 and 9600 (checkpoints/).\n"
          "# If those were deleted, use 5_new_schedules_retrunk.yaml instead.\n", runs)

    # the same, with 9600-step constant trunks run first: their checkpoints at 4800 and 9600 are
    # the same training state as the 24k trunks' (the constant schedule does not depend on the
    # run length), up to GPU non-determinism
    runs = []
    for size, lr, seeds in ((S, "BEST_S", (0,)), (M, "BEST_M", (0, 1, 2)), (L, "BEST_L", (0,))):
        for sd in seeds:
            runs.append(run(size, lr, sd, schedule="constant", steps=9600, save_at="4800,9600"))
            runs += [run(size, lr, sd, steps=12000, trunk=TRUNK24.replace("24000", "9600"), **r)
                     for r in NEW]
            runs += [run(size, lr, sd, steps=12000, **r) for r in SCRATCH_NEW]
    write("5_new_schedules_retrunk.yaml",
          "# Extension, part 1, if the original trunk checkpoints are gone: 9600-step trunks first.\n"
          "# (fit.yaml excludes their role, constant@9600, as a duplicate of the 24k trunk.)\n", runs)

    # 6: second dataset, S and M, seed 0, the whole design
    runs = full_set(S, "BEST_S", 0, FWE) + full_set(M, "BEST_M", 0, FWE)
    write("6_fwe_main.yaml",
          "# Extension, part 2: FineWeb-Edu (data/prepare_fwe.py), S and M, seed 0, same peak LRs\n"
          "# as TinyStories (no new LR sweep; pre-registered).\n", runs)

    # 7: second dataset, M seeds 1-2 (noise floor), 12k trunk, no horizon runs
    runs = []
    for sd in (1, 2):
        runs += full_set(M, "BEST_M", sd, FWE, horizons=False, trunk_steps=12000)
    write("7_fwe_seeds.yaml",
          "# Extension, part 3: FineWeb-Edu, M seeds 1-2, for the noise floor on that dataset.\n", runs)

    # 8: fourth size: short LR check, then the 12k design (no horizon runs)
    runs = [run(XL, lr, 0, schedule="constant", steps=6000, save_at="4800") for lr in (6e-4, 1.2e-3)]
    runs += [run(XL, lr, 0, schedule="wsd", cooldown_shape="sqrt", cooldown_frac=0.2, steps=6000,
                 trunk="constant_lr{lr:g}_steps6000{size_tag}_s{seed}") for lr in (6e-4, 1.2e-3)]
    write("8_xl_lr.yaml",
          "# Extension, part 4a: XL (10 x 640) peak LR, 6k-step WSD at 6e-4 and 1.2e-3;\n"
          "# `python fit.py pick_lr` then writes xl to configs/best_lr.yaml.\n", runs)
    write("9_xl_main.yaml",
          "# Extension, part 4b: XL, seed 0, 24k trunk and every 12k role (no 6k/24k horizon runs).\n",
          full_set(XL, "BEST_XL", 0, horizons=False))
