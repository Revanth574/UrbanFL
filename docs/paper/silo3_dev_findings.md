# Silo 3 planner: findings on the development event (Palu)

> **Development event, unconfirmed.** Palu is the event on which the planner design was developed and then frozen
> (`docs/SILO3_V2_PLAN.md`). Nothing here is a confirmed result. Each finding has to be re-tested unchanged on
> Harvey and in the leave-Palu-out evaluations (`docs/LEAVE_PALU_OUT.md`) before it goes into the paper as a claim.
> Patients are simulated: 200 seeded draws from the true damage, 3 split seeds, 30 assumption variants. There are
> no p-values from 3 seeds. "Robust" means the sign holds at the default and in every variant (the conclusion rule).

**Sources (all committed; every number below is copied from these files):**

| Label | What | Code commit | Results commit | File |
|---|---|---|---|---|
| **F2** (current) | planner run at tag `planner-freeze-2` (data-only hospital cleaning: 12 hospitals, 60 beds) | 2b9dfae | ae37af4 | `results/silo3_plan/palu-tsunami/e2e/{metrics.json, loop_summary.md}` |
| **F2-diag** | closed-loop diagnosis at `planner-freeze-2` | 2b9dfae | this commit | `results/silo3_plan/palu-tsunami/diagnosis/metrics.json` |
| F1 (superseded) | planner run at tag `planner-freeze` (13 hospitals incl. Puskesmas Birobuli, 65 beds) | 55d63b8 | 80f24e5 | the same path at 80f24e5 |
| F1-diag (superseded) | closed-loop diagnosis, 13 hospitals | 4afda71 | 55d63b8 | the same path at 55d63b8 |
| F1 → F2 diff | every changed headline number and sign flip | — | ae37af4 | `results/silo3_plan/palu-tsunami/e2e/compare_80f24e5.md` |

The hospital fix changed no robustness verdict: 87 of 180 comparisons hold in all variants in both runs. The one
default-sign flip (closed-loop FedAvg vs centralized, restricted mean 24 h, −0.22 → +0.42 min) was never robust.
F2 values are primary below; F1 values are given where they differ.

Notation: regret = input − oracle on the same draw and loop; mean ± sd over the 3 seeds; "restricted mean" = mean time
to treatment over all patients, untreated ones counted at the horizon (min).

## (a) No imagery input robustly beats occupancy_only in the primary (closed) loop

occupancy_only knows where people live and the oracle's expected total, but nothing about where the damage is
(pre-registered addition 1).

- **Closed-loop regret, F2:**

  | input | untreated 72 h | restricted mean 72 h |
  |---|---|---|
  | FedAvg | 0.00 ± 0.00 | 2.09 ± 2.44 |
  | centralized | 0.07 ± 0.07 | 5.18 ± 4.02 |
  | occupancy_only | 0.00 ± 0.00 | 4.23 ± 1.12 |
  | local-only | 0.73 ± 1.27 | 53.42 ± 91.86 |
  | FedAvg+FT | 7.17 ± 8.93 | 428.64 ± 505.86 |

- **FedAvg vs occupancy_only, restricted mean 72 h:** −2.14 min (sd 1.32) in F2, with 2 variants disagreeing
  (on_scene_min_x2, speed_factor_x2). In F1 it was −3.97 min, with 3 variants disagreeing (those two and
  occupancy_household_size). Not robust in either run. The untreated difference is 0.
- **Centralized vs occupancy_only, closed loop:**
  - restricted mean 72 h: +0.96 min (centralized worse), 9 variants disagree;
  - restricted mean 24 h: −2.56 min, 4 variants disagree;
  - neither is robust.
- **Every other imagery input** (local-only, FedAvg+FT) is worse than occupancy_only at the default.
- **The one robust win over occupancy_only** is in the post-hoc sweep ablation: centralized, restricted mean 72 h,
  −3.86 min (sd 0.85), holding in all 30 variants. It is labelled post-hoc and is not a primary result.

## (b) FedAvg+FT: best xView2 score, worst imagery-based decisions, through false road closures

- **Imagery metric:** FedAvg+FT has the best mean xView2 score of the Silo 2 methods, 0.575 ± 0.007
  (`docs/paper/numbers.json`, Silo 2 stage 2). Local-only follows at 0.571 ± 0.018; that difference is not
  significant (p = 0.657 raw). Then centralized 0.426 and FedAvg 0.246.
- **Planner:** it is the worst imagery input in the closed loop.
  - Untreated 72 h regret: 7.17 ± 8.93 (F2) vs 8.50 (F1).
  - Robustly worse than FedAvg and than occupancy_only on untreated (both +7.17, all variants).
- **Per seed, untreated 72 h regret** (F2-diag, reproducing F2):

  | | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | F2 | 17.18 | 4.33 | 0.01 |
  | F1 | 21.16 | 4.33 | 0.01 |

  **The mean is seed-0 driven:** seed 0 alone gives 17.18 of the 21.52 summed over seeds.
- **Mechanism: false road closures, not zero beliefs.**
  - FedAvg+FT has no zero-belief zone with true demand in any seed.
  - Its damage probabilities close roads under the closure rule, and the closed loop never sends a team to a zone
    it believes is unreachable.
  - Seed 0: 4 zones believed cut off, of which 2 are truly cut off. The other 2 hold 26.95 patients on average,
    never picked up.
  - Seed 1: 5 believed cut off, 4 truly; the fifth holds 4.33.
  - These counts are identical in F1-diag and F2-diag.
- **Why seed 0 fell from 21.16 to 17.18:** the oracle itself leaves more patients untreated through no-bed drops
  with 60 beds (9.77, vs 5.79 with 65 beds), and FedAvg+FT's teams never reach those zones; 26.95 − 9.77 = 17.18.
  The FedAvg+FT loss itself did not change.
- **Not fixed by the sweep ablation** (it does not sweep zones believed cut off): FedAvg+FT's sweep regret is
  unchanged, 7.17 ± 8.93.

## (c) The hazard prior fails through zero beliefs on damage the tsunami prior cannot see

- **Closed-loop regret** (F2), untreated 72 h: 13.21 ± 17.27 (F1: 14.21).
  - Per seed: 4.89 / 33.06 / 1.67 (F1: 7.91 / 33.06 / 1.67; the seed-0 drop is the same oracle bed effect as
    in (b)).
  - Robustly worse than every imagery input and than occupancy_only on untreated (all variants).
- **Mechanism: zero beliefs.**
  - The prior gives depth 0, so no predicted damage, in 11 / 14 / 8 zones that hold true demand (13.36 / 33.06 /
    1.67 reachable patients never picked up, F2-diag).
  - Every one of these zeros comes from the hazard prior: none from a stage-1 mask, and every zone has occupants.
  - It believes no zone is cut off.
- **Where its damage is** (F2, region statistics):
  - In seed 1, only 11.3% of major+destroyed buildings have prior depth > 0. Their median coast distance is
    8,201 m, and 88.7% lie beyond the inundation limit L. The prior's AUC for major+destroyed is 0.538.
  - In seeds 0 and 2 the prior does much better: 69.5% and 70.4% of major+destroyed have depth > 0, AUC 0.832 and
    0.847.
  - **Interpretation (not measured here):** the inland damage is earthquake and liquefaction damage. The Mas et al.
    fragility curves also show damage at zero inundation depth, which a tsunami-only prior cannot capture by
    construction (`SILO3_V2_PLAN.md`).
- **The sweep ablation removes its untreated gap** (post-hoc):
  - Untreated 72 h regret goes from 13.21 to 0.00, and the restricted mean 72 h regret from 911.52 to 8.50.
  - Against occupancy_only, the untreated difference becomes 0. The restricted mean 72 h is +4.27 min, not robust
    (5 variants disagree).
  - The gap to the imagery inputs is not entirely gone on time: under the sweep, centralized is still robustly
    better on restricted mean 72 h (−8.13 min, all variants). FedAvg's −6.41 min fails in one variant
    (zone_cell_m_x0.5).

## (d) Between the good inputs, time-to-treatment gaps are a few minutes

"Good" here means no systematic untreated loss: centralized, FedAvg and occupancy_only in the closed loop
(untreated 72 h regret ≤ 0.07).
- **Restricted mean 72 h regret:** FedAvg 2.09, occupancy_only 4.23, centralized 5.18 (F2).
- **Pairwise default differences**, restricted mean 72 h:

  | comparison | difference | variants disagreeing |
  |---|---|---|
  | FedAvg − occupancy_only | −2.14 | 2 |
  | centralized − occupancy_only | +0.96 | 9 |
  | FedAvg − centralized | −3.10 | 5 |

  None is robust.
- **For scale:**
  - The oracle's own restricted mean 72 h in the closed loop is 1,922.36 ± 1,218.73 min (absolute, F2
    `loop_summary.md` section 2). It is dominated by the 25.93 untreated patients, most of them in zones cut off on
    the true graph.
  - The gaps that are robust and large are to the failing inputs: the hazard prior (+911.52 min regret), FedAvg+FT
    (+428.64) and local-only (+53.42, seed 2: 2.19 patients in a zone it believes cut off).
- **Practical reading (development event):** among inputs that do not lose patients, the choice changes mean
  treatment time by minutes, inside the spread across assumptions. The decisive failure modes are zones believed
  unreachable (FedAvg+FT, local-only) and zero beliefs (the hazard prior).

## Open questions for the confirmation events

1. **(a):** does any imagery input beat occupancy_only robustly on Harvey or leave-Palu-out? There, comparisons 7–9
   of `LEAVE_PALU_OUT.md` test it.
2. **(b):** does the false-closure mechanism recur, or is it specific to seed 0's split?
3. **(c):** the prior is expected to fail wherever damage is not inundation-driven. Harvey's damage is flood-driven,
   so the hazard prior there (a different prior) is the real test.
