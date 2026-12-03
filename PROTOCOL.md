# Protocol: do loss-curve laws hold at small scale?

Written before the main experiments. Changes after data is in are listed at the end, with dates.

## Question

Two published laws claim to predict a language model's whole validation-loss curve from its
learning-rate (LR) schedule, after fitting on only a few runs:

- **Tissue et al. (2024)**, "Scaling Law with Learning Rate Annealing", arXiv:2408.11029
  (NeurIPS 2025): `L(s) = L0 + A·S1^-α − C·S2`, with S1 the LR area and S2 an "annealing
  momentum" area. Claimed: fitting one or two curves predicts any schedule.
- **Luo et al. (2025)**, "A Multi-Power Law for Loss Curve Prediction Across Learning Rate
  Schedules", arXiv:2503.12811 (ICLR 2025): a power law in the LR sum minus a sum of power-law
  loss drops, one per LR decrease. Claimed: fitting at most three runs predicts unseen
  schedules; it was validated on Llama-2 models (the paper's Figure 1 uses 400M parameters).

Both were validated on models of hundreds of millions of parameters and up. This study asks
whether they still hold for GPTs of about 3–25M non-embedding parameters trained on TinyStories
on one consumer GPU (RTX 3070 Ti, 8 GB), and where they break.

## Research questions and decision rules

Noise floor: for each held-out role, `sd_seed` = standard deviation of the final (200-batch)
validation loss across seeds 0–2 of the M model (`analysis/noise.csv`). A prediction **passes**
for a run if its final-step absolute error is at most `max(0.01, 2·sd_seed)` nats.

- **RQ1 – accuracy.** Fit each law on fit set F2 (constant + cosine, the Tissue recipe) and F3
  (F2 + one WSD run). For every model size, does it pass on the unseen 12k-step runs
  (cosine-to-0, linear-to-0, WSD linear 10/20/40 %, two step decays)? Reported: MAE, RMSE,
  max |error| and final error per run; pass count per law × fit set × size.
- **RQ2 – which law.** Paired over the unseen runs of all sizes: is one law's final |error|
  lower on more runs than the other's? Two-sided sign test, α = 0.05; with fewer than 10
  non-tied pairs the result is reported as descriptive only.
- **RQ3 – transfer.** (a) Horizon: laws fitted on steps ≤ 12k predict the 24k-step runs
  (constant trunk past 12k, cosine 24k, WSD 24k) and the 6k WSD run. (b) Peak LR: laws fitted
  at the M model's LR predict M runs at half and double that LR (`configs/4_lr_transfer.yaml`).
  (c) Size: are fitted exponents (α, and for MPL β, γ) the same across S, M, L within the
  spread of their seed-to-seed refits? Pass/fail as in RQ1.
- **RQ4 – failure modes.** Which schedules fail most (expected candidates, stated in advance:
  the 10 % WSD cooldown and the step decays, whose sudden LR drops are hardest to model) and
  whether errors sit in the decay phase or the stable phase.

A law "holds at small scale" (headline claim) if, with F3, it passes on at least 80 % of the
unseen 12k runs at every size. Negative results are reported with the same prominence.

## Design

Models: GPT from github.com/Gyakobo/wsd-replication (GPT-2 BPE vocabulary, context 256), three
sizes: S = 4 layers × 256, M = 6 × 384, L = 8 × 512. AdamW (β = 0.9, 0.95; weight decay 0.1),
batch 32 × 256 tokens, warmup 300 steps, gradient clip 1.0, bf16.

Peak LR: one per size, shared by every schedule of that size (the laws assume a common peak).
M uses 1.2e-3, the best WSD LR found in the WSD study (Zenodo 10.5281/zenodo.24734709); S and
L are picked by `configs/1_lr_sweep.yaml` (6k-step WSD runs at 6e-4 … 4.8e-3).

Runs per size (seed 0, `configs/2_main.yaml`): constant 24k (trunk); cosine to 10 % and to 0,
linear to 0, at 12k; cosine 24k; branches off the trunk: WSD sqrt 20 % at 6k, 12k and 24k, WSD
linear 10/20/40 % at 12k, step decay ×0.1 at 80 % and ×0.3/×0.1 at 60/80 %, at 12k.
Branching is exact (bit-identical in fp32 on CPU, `tests/test_branch.py`). Seeds 1 and 2 of the
whole M set give the noise floor (`configs/3_seeds.yaml`). All runs are new; no result of the
WSD study is reused.

Evaluation: validation loss every 100 steps on the same 20 batches of 32 sequences for every
run; 200 batches at the end of every run.

## Analysis (`python fit.py fit`, settings in `configs/fit.yaml`)

- Laws: `tissue` (λ = 0.999 fixed, the paper's default), `tissue_lam` (λ fitted), `mpl`, and a
  `noanneal` baseline (LR area only) that shows what each annealing term is worth.
- Fitting: points with step ≥ 1000 of the fit-set runs, jointly; Huber loss with δ = 0.005
  nats; positive parameters fitted in log space within wide bounds; best of 12–36 starting
  points. MPL is fitted with 10-step binning of LR changes and always scored exactly.
- Choices that are mine, not the papers': the 1000-step cut, δ, the bounds and starts, and the
  binning. Tissue et al. leave warmup out of S2; done the same here (switchable).

Why F3: on synthetic curves generated from the MPL with known parameters plus 0.003-nat noise,
fitting the MPL on constant + cosine alone reproduced those two curves but not the parameters
(β ran to its bound) and missed WSD final losses by 0.01–0.02 nats; adding one WSD run
recovered the parameters and every held-out final loss to within 0.006 nats. So the fit set is
itself a factor worth reporting.

## Compute

Measured in the pilot (s/step incl. evals): S 0.089, M 0.11, L 0.18. About 2 h LR sweep, 11.3 h
main, 6.6 h seeds, 1.8 h LR transfer: ~22 GPU-hours on the RTX 3070 Ti.

Pilot check (2026-12-02, GPU, bf16): a step-decay run branched off a constant trunk at step 960
gave the same validation losses at steps 1000-1200 and the same final 200-batch loss
(2.325741631090641) as the same run from scratch.

## Changes after data collection

- 2026-12-03, after the seed-0 main runs. (1) In every size, the fitted MPL ran into its
  parameter bounds: beta fell to its floor, and with bounds widened by three orders of magnitude
  it fell to ~1e-7 while B rose to match, B*beta staying near 13 (S), 34 (M) and 39 (L). In that
  limit only B*beta is identified, and the law becomes
  `LD = B' * sum (eta_{k-1} - eta_k) * ln(1 + C * eta_k^-gamma * S_k)`. This reparameterised
  form is added as a fifth law, `mpl_log`, so that no reported fit sits on a bound; `mpl` is
  still reported. Widening the bounds left the M and L predictions unchanged to 1e-4 nats; S's
  step-decay error moved from -0.088 to -0.108. (2) The 6k-step constant trunks of the LR sweep
  have the same seed and data as the first 6k steps of the 24k trunk; they are excluded from
  scoring as duplicates (`exclude_roles` in configs/fit.yaml). No decision rule changed.
- 2026-12-03, on re-reading both papers' methods before writing. (3) Tissue et al. count warmup
  steps at the peak LR in S1 (their Sec. 3.4); the first fits used the actual warmup LRs. Fixed
  (`warmup_at_peak`, default on for tissue, tissue_lam and noanneal) and all fits rerun.
  (4) The MPL paper fits on constant, cosine and a two-stage run, not a WSD run; fit set F3s
  (constant + cosine + step x0.1 at 80 %) is added so each law is also tested on that recipe.
  F2 and F3 stay the pre-registered sets. (5) Both papers state their laws for a fixed peak LR
  (Tissue et al. Sec. 3.3: same "max learning rate"; Luo et al.: warmup peak "carefully picked"
  in advance), so RQ3(b) is reported as outside both papers' stated scope.
