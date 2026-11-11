# UrbanFL roadmap (full system, target mid-January 2027)

Written 2026-11-08. This supersedes the earlier separate plans (roadmap, probability saving, Silo 3 feasibility).
Dates are planning estimates, not commitments. They are revised at each phase exit and the change is noted here.

## Rules that apply to every phase

- **Real data first.** Real data is used wherever it exists. Anything simulated or assumed is labelled as such in
  outputs, docs and figures. A simulated input is never presented as real.
- **Committed numbers only.** Every reported number comes from a committed run on a clean tree, recorded in
  `results/<experiment>/<run>/metrics.json` (CLAUDE.md rules 1–7).
- **Tests before merges.** The full test suite passes before any merge into `major`. `review1` stays frozen and
  nothing is pushed to `main`.
- **One heavy job at a time.** Running GPU work is never disturbed, and free commit memory is checked before starting
  anything. The machine is commit-memory bound: a stage-2 GPU run leaves about 1–3 GB free.

## How every phase ends

A phase is done only when all four hold:

1. **Tests:** the full suite passes on the commit that closes the phase.
2. **Results:** every number in the phase comes from committed runs on a clean tree.
3. **Demo:** there is something that can be shown, a figure, a replay or a dashboard view, built from real outputs.
4. **Report section:** a short write-up (what was done, results, limitations, what is simulated) is added to the
   report draft.

## Phases

### A. Finish in-flight work and freeze Silo 1/2 results (Nov 8 – Nov 17)

- Stage 2 follow-ups, in their recorded order:
  - the pre-registered `--post` steps: the 3e-5 grid-edge check, S1, S2 and D1;
  - then the post-hoc A1 (local-only with pooled class weights).
- Every Silo 1 run also saves class probabilities, with predictions unchanged so the exact-match check still applies.
- An inference-only pass saves per-building class probabilities from the stage-2 best models.
- Full suite, then merge.
- Silo 1 reruns on the canonical embedding cache, with provenance and exact-match reporting:
  - baselines and FL;
  - then DP, including calibration;
  - then the unseen-disaster lr sweep, the shared-lr runs and the per-fold runs.
- Recompute Silo 1 precision@k from the saved probabilities.
- Tag the freeze commit (e.g. `freeze-silo12`). Silo 1/2 numbers in the report come only from that tag.
- **Demo:** the figure set and stage-2 per-building maps for the showcase events.

### B. Planner core (Nov 10 – Dec 5)

Starts with a feasibility study (plan only, no planner code): `docs/SILO3_V2_PLAN.md`. Showcase events:
palu-tsunami and hurricane-michael.

- **Road graph and accessibility:** an OSM road graph per region; travel times; edges blocked or slowed by nearby
  damage.
- **Zone priority** from expected damage and exposure.
- **Casualty model:** expected casualties per building or zone from damage-state probabilities and a cited
  casualty-rate table. The rates are an assumption and are labelled as such.
- **Hospital-aware ambulance dispatch,** using capacity where real fields exist and labelled defaults where not.
- **Uncertainty-aware planning:** plans use expected damage (the stage-2 class probabilities), not only argmax.
- **Evaluation:** decision regret against the true damage (the xBD labels) for every Silo 2 method, measured on
  time-to-treatment and untreated patients. Baselines: nearest-first and random dispatch.
- **Demo:** for one event, the plans from true and from predicted damage shown side by side, with the regret table.

### C. Hazard layer (Dec 8 – Dec 19)

- **Hazard inputs:** the ShakeMap for Palu, NOAA tsunami runup for Palu, and the best track for Michael with a
  labelled wind-field approximation.
- **Two-phase planning:** first a hazard-only plan (before imagery), then a plan refined with imagery. The regret of
  each phase is reported.
- **Hazard-damage cross-check:** how predicted damage agrees with hazard intensity.
- **Demo:** for one event, the hazard-only plan next to the imagery-refined plan.

### D. Replay engine and text on the map (Dec 15 – Dec 26)

- **Replay:** a past disaster replayed in real time order (hazard, then imagery, then text as they became available)
  driving the planner.
- **Text on the map:** Silo 1 outputs placed on the map. Same-event tweets if the event lists overlap, otherwise
  place-name geocoding. The feasibility study decides which.
- **Demo:** a replay of one showcase event.

### E. Dashboard (Dec 29 – Jan 9)

- **Rewiring:** the dashboard is rewired to `src/fl` outputs and the planner. It shows real outputs only, with
  simulated inputs visibly marked.
- **Operator controls:** approve or override an allocation, with every action logged (feedback log).
- **Demo:** the dashboard on a replay.

### F. Privacy, robustness, fairness, accountability (interleaved Dec 1 – Jan 9, as compute allows)

- **Record-level DP for Silo 1** (tweet-level, Opacus), next to the existing client-level DP.
- **One robust-aggregation experiment,** e.g. a trimmed mean or median against one simulated faulty client, which is
  labelled simulated.
- **Per-region fairness analysis** of detection and of allocation.
- **Model cards** for the Silo 1 and Silo 2 models.
- **Decision audit log:** every plan records its inputs, model versions and operator actions.

### G. Tabletop exercise (Jan 12 – Jan 14)

- **Session:** 3–5 participants run a replayed event with the dashboard.
- **Findings:** the protocol, the observations and the feedback go into the report.

### H. Report, slides, viva prep (writing ongoing; final Jan 5 – Jan 16)

## Design only (documented, not built)

- Secure aggregation.
- Offline / degraded-network operation.
- Agency onboarding and model versioning.
- Public warnings.
- The recovery phase.

## Optional, if time allows

- LoRA fine-tuning of the text encoder.
- Text–imagery cross-modal sharing in FL.

## Status log

- 2026-11-08: Phase A in progress. The stage-2 campaign is done and committed (c7aca08). The `--post` steps are
  running. A1 is queued behind them, gated on the test suite.
- 2026-11-08 08:42: the grid-edge check is done. lr 3e-5 reached a best val loss of 1.0055, against a threshold of
  0.8902, so lr 1e-4 is kept as the pre-registered rule says. S1 is running.
- 2026-11-08: the phase B feasibility desk research is written up in `docs/SILO3_V2_PLAN.md`. The computational part
  waits for free commit memory above 3 GB.
- 2026-11-11: the Silo 1 reruns on the canonical cache are done and committed (da07e85).
  - Every e83f run reproduced exactly, at the originals' thread counts.
  - The 88a4 runs are archived in `results/legacy_cache88a4/` and replaced.
  - Procedure: `docs/SILO1_RERUNS.md`. Numbers and conclusion changes: `docs/SILO1_RERUN_REPORT.md`.
  - precision@k is computed from the saved probabilities (`results/silo1_precision_at_k/`).
  - Phase B planner work continues on `phaseB/planner`.
