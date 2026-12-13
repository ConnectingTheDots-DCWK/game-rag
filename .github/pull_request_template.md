<!-- Title: the org commit convention (ctd_harness context/core.md), because
a merge or squash commit takes it. -->

## Why

<!-- The problem, and the issue it closes: "Closes #12". -->

## What changed

## How it was checked

- [ ] `bash tool/check.sh` passes locally
- [ ] Tests that fail without this change (or: why none is possible)
- [ ] Accuracy: suite and before/after numbers, if retrieval changed
- [ ] Performance: bench and before/after numbers, if a hot path changed
- [ ] `CHANGELOG.md` under *Unreleased*, if a user would notice
- [ ] An ADR in `docs/adrs/`, if this decides something
