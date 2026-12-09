# Leave-Palu-out: plan and estimate (not launched)

Status, 2026-12-09: **approved (16 GPU-h) once ≥ 20 GB are free; amended before any run** (occupancy_only in
(b) and (c), scarcity statistics, comparisons 7–9; marked "amendment of 2026-12-09" below). No run yet.

Status, 2026-12-06: plan for approval. No code changes, no GPU run. Estimates come from
`tools/estimate_holdout_cost.py`, which reads only committed run records at `freeze-silo12` and the checkpoint store,
and writes `results/holdout_cost/<event>/estimate.json`.

## Why

- **Palu is an xBD training client.** Each split seed has 77–81 Palu training pairs, and Palu's test pairs come from
  the same disaster. In the same-disaster planner run (`results/silo3_plan/palu-tsunami/e2e`), local-only is
  therefore Palu's own model, trained on Palu labels.
- **That setting is optimistic.** In the first hours of a disaster no agency has labelled imagery of it, so neither
  Palu's own model nor FedAvg+FT (which fine-tunes on Palu labels) exists yet.
- **This design** asks whether models from *other* disasters, federated or not, plan better than the hazard-only
  prior, which needs no labels at all.
- It replaces the union-of-test-sets proposal, now dropped.

## Design (frozen recipes; nothing tuned)

- **Re-train stage 1 and stage 2, FedAvg and centralized, split seeds 0–2,** on the 8 non-Palu clients.
  - The recipes are exactly the headline ones (`docs/paper/numbers.json`): resnet18 U-Net, 512-px crops, batch 4,
    AMP, lr 3e-4 (stage 1) and 1e-4 (stage 2), 30 rounds (E = 1) or 30 epochs, checkpoint selection on validation
    loss.
  - Stage 2 starts from the same method's leave-Palu-out stage-1 weights.
  - The stage-2 class weights are the pooled damage histogram of the 8 clients.
  - The 8 clients keep their existing split files; Guatemala stays held out.
- **Local-only:** the existing 8 non-Palu local checkpoints of each seed (`C:\data\checkpoints\silo2_loc|dmg\
  local_only_seed<k>\<event>_*`), applied to Palu unchanged.
  - Reported as the **mean over the 8 models** (primary), plus the best and worst models.
  - The best model is chosen on Palu itself, which is an oracle choice no agency could make. It is labelled as
    such and never used as a comparison.
- **No FedAvg+FT:** it would need Palu labels.
- **Code needed before launch:** none of this exists yet.
  - `--exclude-clients palu-tsunami` in `silo2_loc.py` and `silo2_dmg.py`, with their own result directories
    (`results/silo2_lpo_loc|dmg/`) and checkpoint tags, so no headline run is overwritten or resumed. The resume
    signature includes the excluded clients.
  - The building-probability pass over **all** Palu pairs for the leave-Palu-out models and the 8 local models.
  - That pass's `.npz` writer moves to the C:\data store with path and SHA-256 in `metrics.json`, as already done
    for Silo 1.
  - Tests for each.

## Evaluation (pre-registered)

**(a) Imagery metrics.**
- **Metrics:**
  - stage-1 pixel F1;
  - the xView2 score;
  - the damage harmonic-mean F1 and the per-class F1.
- **Sets:**
  - all Palu pairs (112: train, val and test of the same-disaster splits; none was seen by these models);
  - each seed's Palu test pairs (18), for a like-for-like comparison with the same-disaster models.

**(b) Planner, like-for-like.**
- **Region:** each seed's Palu test region, with the same tiles, buildings, zones, true damage and the **same 200
  patient draws** as the same-disaster run.
- **Inputs:**
  - the leave-Palu-out FedAvg and centralized models;
  - each of the 8 local models (mean, best and worst regret reported);
  - **occupancy_only** (amendment of 2026-12-09): where people live, with the oracle's expected total and no damage
    location, as defined in `SILO3_V2_PLAN.md` (pre-registered additions, item 1);
  - for reference, the same-disaster inputs, the hazard prior and the oracle.
- **Loops:** closed loop primary, open loop as the ablation.

**(c) Planner, full footprint.**
- **Region:** every Palu xBD building (all 112 pairs).
- **Inputs:** the leave-Palu-out inputs, the 8 local models, **occupancy_only** (amendment of 2026-12-09), the
  hazard prior and the oracle. The same-disaster models are excluded here because they trained on Palu tiles.
- **Model:** the same planner (closed loop primary), 200 draws and 30 variants.

**Planner version.** Both planner evaluations use the frozen design at the tag `planner-freeze-2` (data-only
hospital cleaning after `planner-freeze`; no rule changes), unchanged.

**Scarcity statistics (amendment of 2026-12-09), reported for every region in (b) and (c), per seed and variant.**
The test regions of (b) and the full footprint of (c) differ in size, so regrets are read next to how scarce the
response is:
- zones per team (zones / fleet);
- patients per team (mean patients over the 200 draws / fleet);
- beds vs patients (total available beds, mean patients, and beds per patient).
These are descriptive; no conclusion is drawn from them alone. They come from the planner's `scarcity` record
(`experiments/silo3_plan.py::scarcity`), already written per seed.

**Comparisons (pre-registered; regret against the oracle, primary outcomes as in `SILO3_V2_PLAN.md`).**
1. Leave-Palu-out FedAvg vs the local models' mean.
2. Leave-Palu-out FedAvg vs leave-Palu-out centralized.
3. Leave-Palu-out FedAvg vs the hazard prior.
4. Leave-Palu-out centralized vs the hazard prior.
5. The local models' mean vs the hazard prior.
6. The cost of missing Palu labels: same-disaster X vs leave-Palu-out X, for X = FedAvg and centralized (planner
   (b) only).
7. (amendment of 2026-12-09) Leave-Palu-out FedAvg vs occupancy_only.
8. (amendment of 2026-12-09) Leave-Palu-out centralized vs occupancy_only.
9. (amendment of 2026-12-09) The local models' mean vs occupancy_only, and the hazard prior vs occupancy_only.

Comparisons 7–9 test whether any imagery-free input that knows where people live already does as well; in the
same-disaster development run no imagery input robustly beat occupancy_only. They are reported in (b) and (c) with
the same sign-robustness rule. The claim rule below is unchanged; its result is always shown next to comparisons
7–9.

**Reporting.**
- **Imagery metrics:** mean ± sd over 3 seeds. With one event they are **descriptive** (`docs/paper/STATS_RULES.md`):
  no p-values, intervals for scale only.
- **Planner:** sign robustness across the 30 variants; no p-values from 3 seeds.
- **The claim "FL helps in the first hours"** is made only if comparisons 1 and 3 both favour leave-Palu-out FedAvg
  with the sign holding in every variant, in (b) and in (c).

## Estimates

| | Value | Source |
|---|---|---|
| GPU time, leave-Palu-out (3 seeds, stage 1 + 2, FedAvg + centralized) | **16.0 GPU-h**: 5.60 / 5.22 / 5.14 h for seeds 0 / 1 / 2 | `results/holdout_cost/palu-tsunami/estimate.json` |
| Basis | the measured full-run times per seed × (training pairs without Palu) / (all training pairs) ≈ 0.955 | the same file |
| Building-probability passes | ≤ 146 s per model and seed (measured); 2 leave-Palu-out models + 8 local models per seed | the same file |
| Checkpoints kept | 12 × `best_model.pt` at 55 MB = 0.65 GB; resume checkpoints are transient and pruned per client | the same file and the checkpoint store |
| Disk floor | ≥ 20 GB free before launch (user rule); 21.6 GB free on 2026-12-06 | measured |
| **Leave-Harvey-out, for comparison** | **14.6 GPU-h** (4.87 h per seed), 0.65 GB of checkpoints | `results/holdout_cost/hurricane-harvey/estimate.json` |

The per-seed values come from the measured `runtime_s` of the headline stage-1 and stage-2 runs on the same GPU
(RTX 3050 4 GB). They assume wall time proportional to training pairs at fixed rounds or epochs.

## Kill-and-resume smoke plan (before the real launch; writes nothing in the repo)

1. **Smoke run:** stage 1 FedAvg, leave-Palu-out, seed 0, for 2 rounds, to a scratch result directory and checkpoint
   tag under `C:\data\smoke\`.
2. **Interrupt:** stop the process (`Stop-Process`) after the first client checkpoint of round 2 is written, then
   restart the same command.
3. **Check:**
   - it resumes from the checkpoint (the log names it);
   - the final weights are byte-identical (SHA-256) to an uninterrupted 2-round run with the same seed;
   - peak GPU memory stays ≤ 4 GB.
4. **Refusal test:** restart with a different `--exclude-clients` list; the resume must be refused (signature
   mismatch).
5. **Stage 2:** repeat steps 1–3 for stage 2 FedAvg, 1 round, starting from the smoke stage-1 weights.
6. **Centralized:** one epoch of each stage, interrupted and resumed in the same way.
7. **Clean up:** delete `C:\data\smoke\` after the check, and record the check's log and hashes in the launch note.

Then the full campaign runs one job at a time, seed by seed: stage 1 (FedAvg, centralized), then stage 2, then the
probability passes and the planner runs, which are CPU only.
