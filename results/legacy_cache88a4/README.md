# Legacy Silo 1 runs on the non-canonical embedding cache (88a4)

These 146 run directories and 2 summary location(s) (333 files) are byte-identical copies of the committed versions at `56b18d96cbc2dee5a717235479d04409f2c94480`. They were trained on the embedding cache 88a4 (CPU fp32 re-encode of the Silo 1 texts; kept as data/cache/backup_cpu_fp32_20261103_*), not on the canonical Review 1 cache (e83f..., CUDA fp16).

They were replaced in `results/` by reruns on the canonical cache (Silo 1 reruns on the canonical cache e83f: DP at 62bd411 (2 threads), unseen-disaster shared-lr at 62bd411 (6 threads)). The per-run comparison (prediction agreement and metric deltas) is in `results/silo1_rerun_check/` (`*_88a4.json`); the conclusion-change report is `results/silo1_rerun_check/conclusions.json` (rendered in `docs/SILO1_RERUN_REPORT.md`).

Kept for the record only. Do not combine them with canonical-cache runs: the summaries refuse mixed caches.

Original training commits: `570941f` (41 runs), `9c4dc2e` (105 runs)
