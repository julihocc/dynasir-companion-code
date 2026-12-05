# CHANGELOG.md

## 2026-12-05
- Fixed `load_frozen_owid` failing with `ValueError` when an `end_date` slice has fewer than three dates.
- Hardened `_max_abs_diff` so invalid or empty forecast comparisons can no longer report zero leakage.
- Added regression tests for both fixes.
- Added root agent files: AGENTS.md, MEMORY.md, TODO.md, CHANGELOG.md.
