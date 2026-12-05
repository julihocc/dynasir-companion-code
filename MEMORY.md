# MEMORY.md

- 2026-12-05: Agent files added at the repository root only, following the owner's 2026-12-04 decision for code repositories.
- 2026-12-05: Pull request 2 merged with the owner's own fixes for both review comments; pull request 3 keeps those implementations and adds only regression tests and agent files. `_max_abs_diff` treats matching NaN padding as equal, reports any other finite or non-finite mismatch as infinity, and raises when nothing finite is compared. Reason: a review showed that dropping non-finite differences could report zero leakage for invalid forecasts.
- 2026-12-05: Short `end_date` slices (fewer than three dates) skip `pd.infer_freq` and keep no index frequency.
