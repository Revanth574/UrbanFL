# Journal paper drafts (target: IEEE Access, submission early-to-mid February 2027)

One paper covers the whole system. Central question: **does federated learning improve disaster-response decisions,
measured end to end (decision regret)?** Each roadmap phase ends with its section drafted here, next to the report
section.

## How the sections are built

- **Sources (edit these):** `src/*.md`, the section text with `{{key}}` placeholders. A source never contains a
  hand-typed result number.
- **Numbers:** `python -m experiments.paper_numbers [--ref freeze-silo12]`.
  - Reads results JSON at a git ref (the freeze tag for Silo 1/2), never the working tree.
  - Writes `numbers.json`, holding every value and the file it came from.
  - Renders `src/*.md` into the generated `*.md` files in this folder.
  - A placeholder without a value stops the build.
- **Figures:** `python -m experiments.make_figures [--only <letters>]`. Figures go to `paper/figures/` and are drawn
  from results JSON only.

## Sections

| Section | Source | Status |
|---|---|---|
| Silo 1: federated crisis-tweet classification | `src/silo1.md` | drafted from `freeze-silo12` |
| Silo 2: federated localisation and damage assessment | `src/silo2.md` | drafted from `freeze-silo12` |
| Statistics: every comparison in both drafts, 95% CI, raw p and Holm p across all comparisons; descriptive-only claims; within-family supplement. Rules: `STATS_RULES.md` | `src/statistics.md` | generated from `freeze-silo12` |
| Silo 3: planner and decision regret (phases Bâ€“C) | â€” | after phase B |
| Introduction, related work, discussion, conclusion | â€” | later |

## Figures used

- Silo 1: `fig_a` / `fig_a2` (main table), `fig_b` (convergence), `fig_c` (per client), `fig_d` (label
  distributions), `fig_e` (matched baselines), `fig_f` (DP privacy-utility).
- Silo 2: `fig_g` (stage 1 and stage 2 per method).
