# Silo 2 stage 2 (damage classification): protocol

The protocol below is the one the stage-2 campaign runs with: commit `c47923f`, launched 2026-11-07 07:36 in the
`UrbanFL-gpu` worktree. The source of truth is the module docstring and the `PROTOCOL` block of
`experiments/silo2_dmg.py` at that commit, also written into every run's `metrics.json`. This page restates it and
records the decisions made around it.

## Fixed before launch (commit c47923f)

- **Task.** Predict one of 4 damage classes (no / minor / major / destroyed) on building pixels from a pre/post image
  pair (xView2). Background and un-classified buildings are ignored in the loss.
- **Score.** The official xView2 score: 0.3 × localisation F1 + 0.7 × harmonic mean of the 4 damage-class F1s.
  - Localisation masks come from the method's own stage-1 model(s).
  - Damage is scored on post-target building pixels, with the prediction set to 0 wherever stage 1 predicts no
    building. A building that stage 1 misses therefore counts as a false negative for its true damage class.
- **Model.** `SiameseDamageNet`: the method's own stage-1 U-Net body, shared between the pre and post images, plus a
  new 1×1 head with 4 outputs on the 64-channel features.
  - Each method starts from its own stage-1 weights.
  - The new head is seeded with the run seed.
- **Loss.** Class-weighted cross-entropy on scored pixels.
  - Weights follow the Silo 1 rule, computed on damage-pixel counts of the training split, capped at 10.
  - Centralized uses pooled counts.
  - FedAvg and FedAvg+FT use the federated sum of the clients' 4-bin histograms.
  - Local-only uses each client's own counts.
- **Training pairs.** Only pairs with at least one classified building. Val, test and held-out sets use all pairs.
- **Budgets.**
  - lr sweep: 10 epochs per lr.
  - Centralized and local-only: 30 epochs.
  - FedAvg: 30 rounds of 1 local epoch.
  - FedAvg+FT: up to 2 epochs, with a fresh AdamW at the sweep lr.
- **Validation.**
  - Every 2nd epoch or round, and always the final one, for every method and the sweep.
  - Checkpoint selection uses only the validated epochs or rounds.
  - FedAvg+FT also validates its start model (epoch 0), so its candidates are epochs 0 and 2.
- **Selection** never reads test data:
  - lr sweep: centralized, split seed 0, grid {1e-4, 3e-4, 1e-3}, lowest best pooled validation loss.
  - Centralized: lowest pooled validation loss.
  - Local-only: lowest loss on the client's own validation set.
  - FedAvg: lowest image-weighted federated validation loss.
  - FedAvg+FT: epoch 0 or 2, chosen by the client's own validation loss.
- **Resume.** A resume refuses any checkpoint whose signature differs. The signature covers method, client, seed, lr,
  epochs or rounds, start-weights path plus SHA-256, and commit.
- **Order.** lr sweep, then seed 0 (centralized, local-only, FedAvg, FedAvg+FT), then seed 1, then seed 2.

## lr sweep outcome (2026-11-07 09:30)

Source: `results/silo2_dmg/lr_sweep/choice.json`.

| lr | best val loss | epoch of best |
|---|---|---|
| **1e-4** | **0.9202** | 10 |
| 3e-4 | 0.9289 | 10 |
| 1e-3 | 0.9833 | 10 |

- The chosen lr is **1e-4**, which is at the edge of the grid (`chosen_lr_at_grid_edge: true`).
- The running campaign keeps lr 1e-4 for all three seeds.

## Grid-edge check (pre-registered)

Recorded on 2026-11-07, after the sweep above but before any seed result exists and before the extra point is run.
The rule, verbatim as decided:

> After all three seeds finish, run one extra sweep point at lr 3e-5 (centralized, split seed 0, 10 epochs, best val
> loss). If its best val loss beats 1e-4's (0.9202) by more than 0.03, rerun stage 2 at 3e-5; otherwise keep 1e-4
> and report the grid-edge check as done.

How the rule is applied:

- **Threshold.** Stage 2 is rerun at 3e-5 only if the best validation loss at 3e-5 is **below 0.8902**
  (0.9202 − 0.03, using the unrounded 1e-4 value from `choice.json`). A difference of exactly 0.03, or anything
  smaller, keeps 1e-4.
- **Same procedure as the sweep.** The extra point uses the same training code path, data, split, initialisation and
  validation schedule (every 2nd epoch plus the final one).
- **Output.** It writes its own `metrics.json` under `results/silo2_dmg/lr_sweep/`, recording its commit. Whichever
  way the check goes, the result is reported.

## Sensitivity and diagnostics (pre-registered)

Recorded on 2026-11-07 at about 15:50, after the seed-0 results and before seeds 1–2 land.

What we had seen: at seed 0, FedAvg scored 0.253 on test. Its damage harmonic mean was 0.021, because it almost never
predicts minor or major damage (minor F1 0.006). Its federated val loss was still falling at round 30, the round it
selected. The rule, verbatim as decided:

> After the campaign and the 3e-5 check, on split seed 0 only, labelled as sensitivity/diagnostics. The 30-round,
> lr 1e-4 headline is unchanged whatever they show. All are run and reported regardless of outcome:
> D1. FedAvg vs centralized diagnostics on the saved best models: test confusion matrix on scored building pixels;
>     mean softmax probability per class on true-minor and true-major pixels; a post-hoc per-class logit offset fitted
>     on validation only (maximising val damage HM), applied to test.
> S1. FedAvg, 60 rounds, lr 1e-4.
> S2. FedAvg, 30 rounds, lr 3e-4 (FedAvg's lr was not tuned separately in Silo 2, unlike Silo 1).

How these are run:

- **Order.** First the 3e-5 grid-edge check, then S1, then S2, then D1. One job at a time, after the campaign
  (including its summary step) has finished.
- **S1 and S2.** Except for the rounds (S1) or the lr (S2), they follow the campaign's FedAvg protocol exactly: same
  split, starting weights, class weights, E = 1, validation every 2nd round plus the final one, and selection by
  federated val loss.
  - They write to `results/silo2_dmg/sensitivity/`, so they never overwrite or mix with the headline runs.
  - Their checkpoint directories are separate from the headline runs'.
- **"Scored building pixels" (D1)** means the pixels the official score uses for damage: post-target building pixels
  with a damage label. A pixel where the method's stage-1 model predicts no building counts as predicted
  "not localised", as in the official score. The confusion matrix therefore has a "not localised" prediction column.
- **Logit offsets (D1).**
  - One additive offset per damage class, with no-damage fixed at 0.
  - Fitted only on the validation split to maximise the validation damage harmonic mean (pooled TP/FP/FN, as in the
    official score), then applied unchanged to test.
  - Test scores are reported both without and with the offsets.

## Campaign outcome (2026-11-08 01:21)

All 13 steps finished on the first attempt, and the summary step exited with 0. Results are committed in c7aca08
(`results/silo2_dmg/`). Official xView2 test score, mean ± std over split seeds 0–2:

| Method | Score | Damage harmonic mean |
|---|---|---|
| Centralized | 0.426 ± 0.049 | 0.269 |
| Local-only | 0.571 ± 0.018 | 0.468 |
| FedAvg | 0.246 ± 0.005 | 0.010 |
| FedAvg+FT | 0.575 ± 0.007 | 0.470 |

### Class weights each method actually used (from the runs' `metrics.json`)

| Method | Class weights |
|---|---|
| Centralized | The seed's pooled weights. Seed 0: 0.357 / 2.359 / 1.812 / 4.451 (no / minor / major / destroyed). |
| FedAvg | The same pooled weights, obtained as the federated sum of the clients' 4-bin histograms. |
| **FedAvg+FT** | **The same pooled weights for every client, during fine-tuning too.** On each seed all 9 clients record one identical vector, equal to centralized's. |
| Local-only | Each client's own weights, capped at 10. They often hit the cap for destroyed, e.g. 0.39 / 5.48 / 0.83 / 10.00 for one hurricane client at seed 0. |

So FedAvg+FT and local-only, which tie at the top, differ in both their starting model and their class weights.
FedAvg+FT reaches the same score with pooled weights.

## Pre-registered follow-ups: results (split seed 0, sensitivity / diagnostics)

All four ran from commit 28d34f1 with a clean tree, as `silo2_campaign --post`, finishing 2026-11-08 15:09. Results
are in `results/silo2_dmg/` under `lr_sweep/edge_check.json`, `sensitivity/` and `diagnostics/D1_seed0/`. **The
30-round, lr 1e-4 headline is unchanged.**

### Grid-edge check: done

lr 3e-5 reached a best val loss of 1.0055, against a threshold of 0.8902 (0.9202 − 0.03). **lr 1e-4 is kept.**

### Sensitivity of FedAvg (test, official xView2 score)

| Run | Score | Damage harmonic mean | minor F1 | Selected round |
|---|---|---|---|---|
| FedAvg headline (30 rounds, lr 1e-4) | 0.253 | 0.021 | 0.006 | 30 |
| S1: 60 rounds, lr 1e-4 | 0.286 | 0.069 | 0.023 | 60 (the last) |
| S2: 30 rounds, lr 3e-4 | 0.238 | 0.000 | 0.000 | 28 |
| Reference: centralized / FedAvg+FT (campaign, seed 0) | 0.482 / 0.576 | 0.355 / 0.473 | 0.185 / 0.312 | — |

### D1 diagnostics

D1 recomputed both committed test scores exactly from the saved models: 0.4820 (centralized) and 0.2526 (FedAvg).

| | Centralized | FedAvg |
|---|---|---|
| Mean softmax on true-major pixels (no / minor / major / destroyed) | 0.31 / 0.18 / **0.39** / 0.11 | **0.53** / 0.18 / 0.18 / 0.11 |
| Mean softmax on true-minor pixels | 0.46 / **0.25** / 0.21 / 0.07 | **0.60** / 0.18 / 0.14 / 0.08 |
| True-major pixels predicted major / no-damage | 457,179 / 274,704 | 76,408 / 789,059 |
| Val-fitted offsets (minor / major / destroyed; none at the grid edge) | +0.5 / −0.25 / −0.75 | +0.75 / +0.5 / −0.25 |
| Test score without → with offsets | 0.482 → 0.522 | 0.253 → 0.373 |

### Interpretation (seed 0 only; sensitivity / diagnostics, not headline)

- **FedAvg's damage head is biased toward no-damage.** On true-minor and true-major pixels, FedAvg puts most of its
  probability on no-damage (0.60 and 0.53). Centralized puts the most probability on the correct class for true-major
  pixels.
- **It is also less discriminative.** With offsets fitted on validation only, FedAvg rises from 0.253 to 0.373 but
  stays below centralized even without offsets (0.482). Its classes are separated less well, not just shifted.
- **Post-hoc offsets recover about half of the gap to centralized.** They add 0.120 of the 0.229 difference.
- **Local fine-tuning recovers all of it.** FedAvg+FT (0.576) exceeds centralized (0.482) at seed 0, and over seeds
  0–2 it is 0.575 ± 0.007 against centralized's 0.426 ± 0.049.
- **More rounds help slightly** (S1: +0.033, and val loss was still improving at round 60). **A higher lr hurts** (S2:
  −0.015, and minor F1 drops to 0).
- One seed only. These runs explain the headline FedAvg result; they do not replace it.

## A1: class-weight ablation (post-hoc)

Proposed on 2026-11-08 **after seeing the three-seed results**, so it is post-hoc, not pre-registered. The rule,
verbatim as decided:

> A1: local-only stage 2 on split seed 0 using the pooled class weights instead of each client's own, everything else
> unchanged. Tests whether local-only's lead over centralized comes from per-event specialisation or from per-client
> class weighting.

How it is run:

- **Order.** After the pre-registered follow-ups (`--post`) and before the Silo 1 reruns.
- **Same as the campaign's local-only otherwise.** Each client starts from its own stage-1 local-only model, uses the
  same lr (1e-4), 30 epochs and validation every 2nd epoch plus the final one, and selects its epoch on its own val
  set. The loss weights are the seed's pooled weights, the same vector as centralized and FedAvg.
- **Separate outputs.** It writes to `results/silo2_dmg/ablation/` with its own checkpoint directories, so it never
  overwrites or resumes a campaign run.
- **Reporting.** It is labelled post-hoc and compared against seed-0 local-only (0.578) and seed-0 centralized
  (0.482). One seed can show a large effect but cannot establish a small one.

### A1 result (post-hoc, split seed 0)

Ran 2026-11-08 23:17 to 2026-11-09 ~01:30 from commit e236b9a with a clean tree. Results:
`results/silo2_dmg/ablation/A1_local_only_pooled_weights_seed0/`.

| Run (seed 0, test) | Score | Loc F1 | Damage HM | no | minor | major | destroyed | Held-out |
|---|---|---|---|---|---|---|---|---|
| Local-only, own class weights (campaign) | 0.578 | 0.809 | 0.479 | 0.862 | 0.316 | 0.379 | 0.721 | 0.134 |
| **A1: local-only, pooled class weights** | **0.564** | 0.809 | 0.460 | 0.832 | 0.319 | 0.341 | 0.694 | 0.127 |
| Centralized, pooled class weights (campaign) | 0.482 | 0.778 | 0.355 | 0.830 | 0.185 | 0.324 | 0.638 | 0.222 |

- **With the pooled weights, local-only loses only 0.014** (0.578 → 0.564) and keeps 0.082 of its 0.096 lead over
  centralized.
- **So the lead comes mainly from per-event specialisation** (one model per event, each starting from its own stage-1
  model), not from per-client class weighting.
- The class weighting adds a small amount on major-damage and destroyed (−0.038 and −0.027 F1 without it). Minor
  damage is unchanged.
- Part of the lead is localisation (0.809 vs 0.778), because the per-event stage-1 models localise better on their own
  events. That accounts for 0.3 × 0.031 ≈ 0.009 of the score difference.
- **Post-hoc and one seed.** It explains the headline comparison and does not replace it.
