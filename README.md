# Loss-curve laws at small scale

Do the learning-rate-annealing laws of **Tissue et al. (2024)** ([arXiv:2408.11029](https://arxiv.org/abs/2408.11029)) and the **multi-power law of Luo et al. (2025)** ([arXiv:2503.12811](https://arxiv.org/abs/2503.12811)) still predict whole validation-loss curves for 3–25M-parameter GPTs on TinyStories, trained on one RTX 3070 Ti? Each law is fitted on two or three runs and asked to predict runs with schedules, horizons, peak LRs and model sizes it never saw.

See [`PROTOCOL.md`](PROTOCOL.md) for the research questions, design and pre-registered decision rules.

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q tests       # 38 tests, CPU, under a minute
```

Data: copy or symlink `train.bin` and `val.bin` from `wsd-replication/data/` into `data/` (same tokenized TinyStories), or run `python data/prepare.py`.

## Running, in order

```bash
python sweep.py configs/0_pilot.yaml          # ~10 min: per-size timing + step-branch check (done)
python sweep.py configs/1_lr_sweep.yaml       # ~2 h: peak LR for the S and L models
python fit.py pick_lr                         # writes s and l into configs/best_lr.yaml
python sweep.py configs/2_main.yaml           # ~11 h: all schedules, three sizes, seed 0
python sweep.py configs/3_seeds.yaml          # ~6.6 h: seeds 1-2 of the M model (noise floor)
python sweep.py configs/4_lr_transfer.yaml    # ~1.8 h: M model at half and double peak LR
python fit.py fit                             # fits, predictions, metrics -> analysis/
python scripts/rq_tables.py                   # the protocol's RQ1-RQ3 answers -> analysis/rq*.csv
python scripts/make_figures.py                # the paper's figures -> figures/
```

### Extension (PROTOCOL.md, "Extension"; configs written by `scripts/make_extension_configs.py`)

```bash
ls checkpoints/                               # trunk checkpoints still there? if not, use the _retrunk file
python sweep.py configs/5_new_schedules.yaml  # ~5 h: five new schedules, TinyStories, S/M/L (+ M seeds 1-2)
python data/prepare_fwe.py                    # ~1-2 h: FineWeb-Edu slice -> data/fwe/
python sweep.py configs/6_fwe_main.yaml       # ~8 h: FineWeb-Edu, S and M, seed 0
python sweep.py configs/7_fwe_seeds.yaml      # ~6 h: FineWeb-Edu, M seeds 1-2
python sweep.py configs/8_xl_lr.yaml          # ~1.6 h: XL (10 x 640) peak-LR check
python fit.py pick_lr                         # adds xl to configs/best_lr.yaml
python sweep.py configs/9_xl_main.yaml        # ~12 h: XL, every 12k schedule
```

Use `--dry_run` on any sweep to see its run list and time. Sweeps skip finished runs, so Ctrl+C and the same command resumes. `checkpoints/` can be deleted once a sweep's branches are done.

## Files

| File | What it does |
|---|---|
| `laws.py` | the laws (`tissue`, `tissue_lam`, `mpl`, `noanneal`), the multi-start Huber fit, error metrics; numpy/scipy only |
| `fit.py` | loads runs (stitching branches to their trunk), fits every law per size/LR/seed and fit set, scores held-out runs |
| `schedules.py` | constant, cosine, linear, WSD (linear / 1−sqrt) and multi-step schedules |
| `train.py`, `model.py`, `sweep.py` | trainer, GPT and sweep runner from [wsd-replication](https://github.com/Gyakobo/wsd-replication), extended to step-decay branches and three model sizes |
| `scripts/` | `rq_tables.py` (pass tables, sign tests, horizon, size and peak-LR transfer), `make_figures.py` (Figures 1-3) |
| `analysis/`, `figures/` | fitted parameters, metrics, RQ tables and figures from the runs in `results/` |
| `configs/` | the sweeps above and the fit settings (`fit.yaml`) |
| `tests/` | schedule properties, branch = from-scratch for WSD and step decays, law formulas against brute-force sums, parameter recovery, end-to-end fit |

## License

Code: MIT (`LICENSE`). Data (`results/`, `results_pilot/`, `analysis/`, `figures/`): CC BY 4.0 (`LICENSE-DATA`).
