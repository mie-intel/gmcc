# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Core API: `global_mean`, `pairwise_gmcc`, `gmcc`.
- Vectorised NumPy implementation (`_core`) with no per-pair Python loop;
  co-observed (`I_uv`) denominator per the paper (Eq. 6/7).
- Dense (`mask` / `NaN`) and SciPy sparse input; for sparse input the stored
  entries are the observed ones (a stored zero is an observed zero).
- `_reference` oracle vendored verbatim from the author's reference
  implementation (https://github.com/ocsmartboy/gmcc), under MIT.
- Golden tests against the reference, property tests (Hypothesis), and
  edge-case tests.
- Packaging: `pyproject.toml` (hatchling), typing marker `py.typed`, ruff,
  mypy, pytest + doctest, CI.
- `gmcc.lenskit.GMCCItemKNNScorer` — item-based LensKit scorer using GMCC
  similarity and stock item-kNN's item-mean-centred prediction, behind the optional
  `gmcc[lenskit]` extra. `import gmcc` stays free of `lenskit`/`torch`.
- Reproducible MovieLens 100K benchmark (`benchmarks/movielens100k/`):
  GMCC item-kNN vs LensKit's stock `ItemKNNScorer`, 5-fold, four sparsity
  levels, with diagnostic ablations (global-mean prediction; global-centred
  full-vector cosine, i.e. a minimal `center="global"`).

[Unreleased]: https://github.com/ocsmartboy/gmcc
