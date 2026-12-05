# Statistical comparisons (Silo 1 and Silo 2 drafts)

This page lists every inferential comparison in the two drafts: {{stats.n_comparisons}} comparisons in
{{stats.n_families}} families. The wording rules are in `docs/paper/STATS_RULES.md`.

- **Significant:** Holm–Bonferroni p across all {{stats.n_comparisons}} rows below 0.05. That holds for
  {{stats.n_significant}} rows.
- **Significant within its family, not after correction across all comparisons:** within-family Holm p below 0.05
  but Holm p across all rows of at least 0.05. That holds for {{stats.n_within_only}} rows:
  {{stats.within_only_list}}.
- **Descriptive:** the Silo 2 held-out row is one event. Its p appears only in this table, counts toward the
  correction and is never used in text.
- **95% CI:** t-based, mean ± t(0.975, n − 1) · sd / √n of the paired differences. For the over-events rows it is
  computed over the 10 events (the test there is Wilcoxon).
- **Tests:**
  - Over seeds: paired t, with 5 seeds for Silo 1 and 3 seeds for Silo 2.
  - Over held-out Silo 1 events: Wilcoxon exact signed-rank, 10 events.
- **Sources:** raw p comes from the summary JSON where one is stored. The Silo 2 held-out row is computed from the
  per-run metrics at the freeze tag.
- **Overlap:** the shared-lr and per-fold-lr unseen designs share their FedAvg − local-only rows, so the
  across-all correction counts those twice and is conservative.

{{table.stats_holm}}

## Claims that are descriptive only

{{table.stats_descriptive}}

## Supplement: within-family Holm

{{table.stats_supp_family}}
