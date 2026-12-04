# Statistical comparisons (Silo 1 and Silo 2 drafts)

This file lists every inferential comparison in the two drafts: {{stats.n_comparisons}} comparisons in
{{stats.n_families}} families.

- **Families** are the drafts' tables. Holm–Bonferroni is applied within each family, which is primary. It is also
  applied across all rows, which is stricter. The two unseen-event designs (shared lr and per-fold lr) share their
  FedAvg − local-only rows, so the all-rows correction counts those rows twice and is conservative.
- **Tests:**
  - Over seeds: paired t, with n = 5 seeds for Silo 1 and 3 seeds for Silo 2.
  - Over held-out Silo 1 events: Wilcoxon exact signed-rank, n = 10 events. The draft's wins/losses counts are the
    sign pattern behind it.
- **Sources:** raw p comes from the summary JSON where one is stored. The Silo 2 held-out row is computed here from
  the per-run metrics at the freeze tag.

Comparisons with raw p < 0.05 but Holm p ≥ 0.05:
- Within family: {{stats.raw_sig_lost_family}} ({{stats.lost_family_list}}).
- Across all rows: {{stats.raw_sig_lost_all}}.

{{table.stats_holm}}

## Claims that are descriptive only

{{table.stats_descriptive}}
