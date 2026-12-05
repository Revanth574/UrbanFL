# Statistical reporting rules for the paper (adopted 2026-12-06)

These rules apply to every section in `docs/paper/`. `experiments/paper_numbers.py` enforces them: it computes the
verdict of each comparison (`verdict()`), and the text takes its wording from that verdict.

1. **"Significant"** is used only when the Holm–Bonferroni p across **all** inferential comparisons of the Silo 1 and
   Silo 2 sections is below 0.05. Today that is 40 comparisons; the count is listed in
   `docs/paper/statistics.md`.
2. A result whose within-family Holm p is below 0.05, but whose across-all Holm p is not, is written as **"significant
   within its family, not after correction across all comparisons"**. It is never written as plain "significant".
3. **Descriptive rows never get p-value wording.** This covers:
   - per-event results;
   - single-seed checks;
   - the DP table, precision@k and operator metrics;
   - the Silo 2 held-out event, which is one event of 18 images.

   No "significant", no "p", and no "indistinguishable" may be used for them. They may still count toward the Holm
   correction, so the across-all correction stays conservative.
4. **Tables:**
   - Every paper table with comparisons shows the **raw p** and the **Holm p across all comparisons**, plus the mean
     difference and its 95% CI.
   - This includes the Silo 1 main table.
   - Within-family Holm p values appear only in the supplement (`statistics.md`, last table).
5. **Effect wording:**
   - "On par" is used for differences that are not significant.
   - "Slightly above" or "slightly below" is used for significant differences that are small next to the method
     scores.
   - "Best" or "highest" is used only for a method that is significantly above every other method in that table.
     Otherwise the text says "highest mean" and states that it is descriptive.
6. **95% CI:** t-based over the unit of the test (seeds or events): mean ± t(0.975, n − 1) · sd / √n, with sd the
   sample std (ddof = 1) of the paired differences.
7. **Silo 3 (planner):** decisions are summarised over 3 seeds and 30 assumption variants. They are reported by
   sign robustness across the variants, with no p-values from 3 seeds.
