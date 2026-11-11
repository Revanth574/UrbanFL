# Silo 1 reruns on the canonical embedding cache (2026-11-09 to 11-11)

All counts, agreements and metric changes are in the generated report `docs/SILO1_RERUN_REPORT.md` (from
`results/silo1_rerun_check/conclusions.json`, written by `tools/silo1_conclusions.py`) and in the per-group
comparison reports `results/silo1_rerun_check/*.json` (written by `tools/compare_reruns.py`). This page records the
procedure and the decisions; it quotes no metric by hand.

## Why

Every Silo 1 run is now on the canonical Review 1 embedding cache `e83f…` (CUDA fp16). Before the reruns, some
committed runs used `88a4…` (a CPU fp32 re-encode). Summaries refuse to combine runs from different caches.

## Rules (user decisions 2026-11-09 and 2026-11-10)

- **Runs whose originals used e83f must reproduce exactly:** byte-identical predictions and identical metrics. Any
  mismatch stops the chain and is shown to the user.
  - Exactly two provenance fields may differ: `/training_git/commit` and `/probabilities_file`.
  - One timing field may differ: `/history[i]/round_time_s`. New runs keep timings outside the results.
  - One field may exist only in the rerun: `client_delta_norms`, added in 570941f.
  - All four are listed explicitly in `tools/compare_reruns.py`, with tests.
- **Runs whose originals used 88a4 are compared and archived:**
  - prediction agreement and metric deltas per run are reported;
  - the originals are kept byte-identical in `results/legacy_cache88a4/` (README, manifest);
  - they are then replaced by the reruns.
  - These are the DP calibration and C = 0.5 grid (570941f), and the unseen-disaster shared-lr runs (9c4dc2e).

## Thread counts

CPU float reductions depend on the torch thread count, so a run reproduces bit for bit only at the count it was
made with. The originals' counts were never recorded. Each was found by probing one run at several counts, with
outputs written outside the repo, before launching a group:

| Original runs | Commit | Threads that reproduce them |
|---|---|---|
| SGD baselines and lr sweep, FL configs and lr sweep | 92f80ae | 2 |
| AdamW baselines and lr sweep, majority baselines | 5eae38d / 92f80ae | 8 |
| FedAvg + FT | 92f80ae | 8 |
| DP grid (C = 0.1 / 1.0) | 57b7e2d | 2 |
| Unseen-disaster per-fold runs (1a) | 652fbd5 | 6 |
| Unseen-disaster lr sweep (1a) | 652fbd5 | 4 |

- **Self-reproducibility:** at a fixed thread count, runs are self-reproducible. A fold rerun in a fresh process is
  identical, also when another fold ran first in the same process. `MKL_CBWR=COMPATIBLE` plus torch deterministic
  mode changes the numbers and stays thread-dependent, so it is not used.
- **Policy from 2026-11-11:** every entry point sets an explicit thread count, default 4 (`--threads`, via
  `src/fl/utils.add_threads_arg` / `apply_threads`). Every `metrics.json` records `torch_threads`. Silo 1 runs also
  record `mkl_cbwr` and `torch_deterministic` in `config.environment`.

## The unseen-disaster lr sweep

- **The committed sweep is the canonical one:** the 4-thread sweep. It reproduces the 1a sweep that produced the
  per-fold lr decisions exactly, and every fold's chosen lr is the same.
- **A 6-thread sweep** was run first and also chose the same lr in every fold. It differs from the 1a sweep in the
  last bits and is archived outside the repo.
- **Correction.** An "a37a994 sweep point" was described during the reruns as committed and as an exact 6-thread
  match. Both statements were wrong:
  - That point was never committed. It was an untracked smoke-test output (2026-11-04) in the main working copy,
    counted by mistake because an inventory script globbed the working tree, not git.
  - Its very first validation loss differs from every rerun, so it was trained on a different embedding cache. It
    matches nothing.
  - The check that seemed to confirm it compared against an empty reference and was vacuous.
  - A copy of the file is kept outside the repo.

## Outcome

- **e83f groups:** every run reproduced exactly (baselines, FL, DP C = 0.1 / 1.0, unseen-disaster 1a sweep and
  per-fold).
- **Determinism checks:** the unseen-disaster local models now reproduce the committed baseline local models exactly,
  and the fold-twice determinism check is identical.
- **88a4 groups:** see the generated report for agreement and deltas. DP recalibration still gives C = 0.5.
- **Conclusion changes** (generated report): two, both in the shared-lr unseen-disaster per-event view. The headline
  verdicts and every paired test's sign and significance are unchanged.
