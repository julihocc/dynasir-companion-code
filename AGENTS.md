# AGENTS.md

## Purpose
Companion analysis code for the DynaSIR paper: scripts, notebooks, frozen data
snapshots and tests used to reproduce the paper's benchmarks and audits.

## Structure
- `scripts/`: analysis and audit scripts (for example the frozen OWID loader and the provenance audit).
- `notebooks/`: Jupyter notebooks for figures and reports.
- `data/frozen/`: pinned data snapshots with SHA-256 checksums in a provenance manifest.
- `tests/`: pytest checks; they need the `dynasir` library installed.

## Rules for agents
- Agent files (AGENTS.md, MEMORY.md, TODO.md, CHANGELOG.md) live only at the repository root.
- Never edit files under `data/frozen/` without regenerating the manifest checksums.
- This repository is a submodule of `julihocc/dynasir-paper`: merge pull requests with a merge commit, not a squash, so pinned commits stay reachable.
- Do not merge without the owner's explicit approval.
