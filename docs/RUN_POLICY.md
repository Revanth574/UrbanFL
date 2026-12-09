# Run policy (decision of 2026-12-09)

1. Every run launches from a dedicated clean linked worktree, checked out detached at the commit to run:
   `C:\dev\UrbanFL-gpu` for GPU training, `C:\dev\UrbanFL-plan` for planner runs, `C:\dev\UrbanFL-cpu` for other CPU
   runs. Never from `C:\dev\UrbanFL`, where commits are made.
2. No commit, checkout or edit happens in a worktree while a run executes from it.
3. Provenance is the git state captured at START from the tree that runs (`require_clean_tree` +
   `require_dedicated_worktree` in `src/fl/utils.py`), written as `"git"` (`"captured": "start"`) by
   `write_metrics(..., git_start=...)`. The write-time state is kept as `"git_at_write"`, and
   `"tree_changed_during_run"` says whether they differ.
   The planner (`experiments/silo3_plan.py`) does this and refuses the main checkout unless `--allow-main-tree`
   is passed (smoke runs only).
4. Results are copied from the worktree into `C:\dev\UrbanFL` and committed there after the run ends.

Run accepted under the old layout: `results/silo3_plan/palu-tsunami/e2e` (started at clean 03774d0 in the main checkout;
write-time 7fe4d0a, dirty). No file under `src/` or `experiments/` differs between 03774d0 and 7fe4d0a
(`git diff --quiet`), and its loop summary records this.
