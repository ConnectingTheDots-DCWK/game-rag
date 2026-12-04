# Changelog

Every change a user of the crates would notice, newest first. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions
follow [Semantic Versioning](https://semver.org/); before 1.0, a minor
version may break the API.

## Unreleased

### Added

- `game-rag`: packs (format 0) written by `PackWriter` and opened from bytes
  the host supplies; `Rag`, with scopes whose searches see only the documents
  they have loaded, which must be accessible to them; one shared pool with a
  byte budget, exact accounting and least-recently-released eviction; exact
  search over i8 vectors, re-scored in f32.
- `game-rag-eval`: suites of graded relevance judgements, runs, and recall@k,
  precision@k, MRR and nDCG@k over them.
- `game-rag-testbed score`: scores any retriever's run file against a suite.
