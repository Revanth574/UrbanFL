# Legacy prototype binaries, untracked 2026-12-05

The CLAUDE.md rule "no new binary outputs or files >5 MB in git" came with untracking three binaries from the
minor-project prototype. No current code reads them:

- `istanbul_roads.gpickle` is read only by the legacy `src/data/real_data_loader.py`.
- `palu_network.graphml` and the WorldPop raster are read by nothing.

The Silo 3 planner fetches its own OSM graph, recorded in `results/silo3_plan/osm/fetched_files.json`.

They were removed with `git rm --cached`, so history was not rewritten and every blob is still in git, recoverable with
`git show <blob> > file`. Byte-identical copies are stored under `C:\data\legacy_prototype\`, with
`manifest.json` beside them.

| Repo path | Bytes | SHA-256 | Git blob |
|---|---|---|---|
| data/real/istanbul_roads.gpickle | 58,878,889 | `cc02fc0c2ea79044ce6a122a0fb690ba5d192c3e253eb73a5329d6a0fb87859c` | 89b0eb8f40cbf940948c3bcb34cbe06ec1d1957a |
| data/palu_real/palu_network.graphml | 19,319,347 | `f1416db6db3964c2490c9d76118d92707dd41349d68ddcf5f5f7a2ed85162549` | 102fe4ec60c8ad474b4d5456a65dbf68b1a4b2be |
| data/real/tur_pd_2020_1km_UNadj.tif | 5,333,740 | `324f64daec4366b75231e7d14bb45ec463918aa48bbc4a4f073d547675dbbdeb` | a7f0520e8b4a8521ad0c887d354eff6064ac23cf |

Other checkouts (the runner, the worktrees) delete their working copies of these files the next time they check out
a commit that contains the untracking. The copies above are the record.
