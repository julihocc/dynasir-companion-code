# MEMORY.md

- 2026-12-05: Agent files added at the repository root only, following the owner's 2026-12-04 decision for code repositories.
- 2026-12-05: `_max_abs_diff` in the provenance audit now treats matching NaN padding as equal, reports any other finite or non-finite mismatch as infinity, and raises when nothing finite is compared. Reason: a review showed that dropping non-finite differences could report zero leakage for invalid forecasts.
- 2026-12-05: Short `end_date` slices no longer call `pd.infer_freq`, which needs at least three dates. Reason: review of pull request 2.
