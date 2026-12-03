# MovieLens 100K benchmark: GMCC item-kNN vs LensKit item-kNN

Compares `gmcc.lenskit.GMCCItemKNNScorer` with LensKit's stock
`lenskit.knn.ItemKNNScorer` on MovieLens 100K, at full density and on
training sets thinned to simulate sparse data.

## Reproduce

```bash
pip install -e ".[lenskit]"
python benchmarks/movielens100k/download.py   # fetches + MD5-verifies ml-100k.zip
python benchmarks/movielens100k/run.py        # 5 folds x 4 sparsity levels
python benchmarks/movielens100k/run.py --quick  # smoke test: 1 fold, full density
```

The dataset is not committed. It is downloaded from GroupLens and used under
their terms (research use, no redistribution). Cite F. M. Harper and J. A.
Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015.

The evaluation runs on LensKit for Python. If you use these results, also
cite M. D. Ekstrand, *LensKit for Python: Next-Generation Software for
Recommender Systems Experiments*, CIKM '20,
[doi:10.1145/3340531.3412778](https://doi.org/10.1145/3340531.3412778).

Outputs:
- `results/folds-full.csv`: one row per fold, sparsity level and model.
- `results/summary-full.md`: mean ± std over folds, plus the environment.

## Protocol

| | |
|---|---|
| Split | 5-fold user-based CV (`crossfold_users`). Each test user's ratings are held out at random at 20% (`SampleFrac(0.2)`). Seed `20261203`. |
| Sparsity | Each fold's training set is thinned to a fraction *f* ∈ {1.0, 0.5, 0.25, 0.1} of its ratings, uniformly at random. One seeded thinning per (fold, *f*), shared by every model. Test sets are never thinned. |
| Models | `k = 20`, `min_sim = 1e-6`, explicit feedback, everything else at defaults. |
| RMSE / MAE | LensKit metrics. Pairs the scorer cannot predict fall back to `BiasScorer`, as in LensKit's standard `predicts_ratings=True` pipeline. |
| RMSE (common pairs) | Raw scorer, no fallback. Computed only on the test pairs that every kNN model can predict. |
| coverage | Fraction of test ratings the scorer predicts by itself. |
| nDCG@10 | LensKit `NDCG(n=10)`, binary relevance. Top-10 is ranked by predicted rating over every training item the user has not rated. |

Models:

| name | similarity | prediction baseline |
|---|---|---|
| `bias` | none (`BiasScorer`) | global + item + user bias |
| `itemknn` | LensKit stock: item-mean-centred cosine over full vectors | item mean |
| `gmcc-itemknn` | GMCC: global-μ centring, co-observed (`I_uv`) denominator | item mean (as stock) |
| `gmcc-sim+mupred` | GMCC (the same matrix as `gmcc-itemknn`) | global μ |
| `globalcos+itemmean` | global-μ-centred cosine over **full** vectors (not GMCC) | item mean (as stock) |

`gmcc-itemknn` is the scorer shipped in `gmcc.lenskit`. Its prediction is the
same item-mean-centred weighted average as stock, so `gmcc-itemknn` vs
`itemknn` isolates the GMCC similarity. If LensKit added exact GMCC as a
similarity option ("Option A-full"), this is what it would compute.

The last two rows are **diagnostic ablations**, defined in `ablations.py` and
not part of the package:

- `gmcc-sim+mupred` centres the *prediction* on the global μ:
  `μ + Σ s·(r − μ) / Σ|s|`. Early development versions of the scorer did
  this. The variant is kept here to document why that design was dropped.
- `globalcos+itemmean` is what a minimal `center="global"` switch in LensKit's
  item-kNN would compute ("Option A-small"). It is not GMCC: its denominator
  uses full vectors, not only co-observed users.

Sanity check: stock item-kNN re-implemented in the same framework (item-mean
centring instead of μ) gives RMSE 0.88184 vs LensKit's 0.88182 on fold 0,
with identical coverage. The residual comes from LensKit's float32 arithmetic
and from tie-breaking among neighbours.

## Results

Environment: Python 3.13.13, NumPy 2.5.5, pandas 3.1.2, LensKit 2026.5.0,
gmcc 0.1.0. Values are means over 5 folds. The fold-to-fold std is about
0.015–0.035 for every model, but all models share the same splits, so the
paired view below is the informative one.

RMSE with fallback (lower is better):

| *f* | bias | itemknn | gmcc-itemknn | gmcc-sim+mupred | globalcos+itemmean |
|---:|---:|---:|---:|---:|---:|
| 1.0  | 0.9305 | 0.9008 | 0.9181 | 0.9401 | **0.8979** |
| 0.5  | **0.9505** | 0.9591 | 0.9636 | 0.9963 | 0.9533 |
| 0.25 | **0.9933** | 1.0598 | 1.0511 | 1.0915 | 1.0544 |
| 0.1  | **1.0696** | 1.1761 | 1.1590 | 1.2036 | 1.1692 |

Paired RMSE difference vs `itemknn`: mean ± std over folds (negative is
better), then folds won out of 5:

| *f* | gmcc-itemknn | gmcc-sim+mupred | globalcos+itemmean |
|---:|---:|---:|---:|
| 1.0  | +0.017 ± 0.005 (0/5) | +0.039 ± 0.011 (0/5) | −0.003 ± 0.005 (4/5) |
| 0.5  | +0.004 ± 0.004 (1/5) | +0.037 ± 0.011 (0/5) | −0.006 ± 0.003 (5/5) |
| 0.25 | −0.009 ± 0.012 (3/5) | +0.032 ± 0.016 (0/5) | −0.005 ± 0.014 (3/5) |
| 0.1  | −0.017 ± 0.011 (5/5) | +0.027 ± 0.013 (0/5) | −0.007 ± 0.008 (4/5) |

RMSE on common pairs (raw kNN scorers, no fallback; about 2,850–3,990 test
pairs per fold):

| *f* | itemknn | gmcc-itemknn | gmcc-sim+mupred | globalcos+itemmean |
|---:|---:|---:|---:|---:|
| 1.0  | 0.9073 | 0.9385 | 0.9772 | **0.9067** |
| 0.5  | 0.9509 | 0.9635 | 1.0134 | **0.9453** |
| 0.25 | 1.0194 | **1.0094** | 1.0642 | 1.0137 |
| 0.1  | 1.1665 | **1.1288** | 1.1918 | 1.1469 |

Coverage is the share of test pairs a kNN scorer predicts without fallback.
It is identical for the three global-μ variants (0.999 / 0.997 / 0.980 /
0.771 at *f* = 1 / 0.5 / 0.25 / 0.1), against 0.996 / 0.989 / 0.966 / 0.741
for stock.

nDCG@10:

| *f* | itemknn | gmcc-itemknn | gmcc-sim+mupred | globalcos+itemmean |
|---:|---:|---:|---:|---:|
| 1.0  | 0.042 | 0.002 | **0.058** | 0.003 |
| 0.5  | **0.017** | 0.002 | 0.003 | 0.001 |
| 0.25 | **0.012** | 0.005 | 0.006 | 0.005 |
| 0.1  | **0.033** | 0.019 | 0.028 | 0.021 |

MAE and the remaining columns are in `results/summary-full.md`.

## Findings

1. **GMCC similarity helps most when data is sparse, as the paper claims.**
   With the predictor held equal to stock, `gmcc-itemknn` beats stock
   item-kNN in 5/5 folds at *f* = 0.1 (−0.017 RMSE; common pairs 1.129 vs
   1.167) and in 3/5 folds at *f* = 0.25. At *f* = 0.1 it also beats
   `globalcos+itemmean` in 5/5 folds. On dense data it is worse than stock
   (+0.017 at *f* = 1.0).
2. **Global centring alone (`globalcos+itemmean`) is a small but consistent
   improvement.** It wins 16 of 20 fold × sparsity cases, including at full
   density, by 0.003–0.007 RMSE. Except at *f* = 0.5 (5/5 folds), that gain
   is within one fold std.
3. **The prediction must stay item-mean-centred.** Centring the prediction on
   μ (`gmcc-sim+mupred`) loses to stock in all 20 cases, by 0.03–0.04.
   MovieLens has strong per-item effects, and a single global μ cannot absorb
   them. For this reason the packaged scorer uses item means.
4. **Caveat: at *f* ≤ 0.5, every kNN model is worse than `BiasScorer`.** With
   `k = 20`, no shrinkage and no tuning, kNN is the wrong tool in those
   regimes. The sparse-regime gains are relative to stock item-kNN, not
   absolute.
5. **nDCG@10 is not conclusive.** All explicit-rating models score near zero,
   because ranking by predicted rating favours obscure items. No ranking claim
   is made. A ranking evaluation would need an implicit-feedback setup.
6. **Cost:** GMCC inference here is about 3× slower than stock, a pure-NumPy
   loop against LensKit's Rust accelerator (about 4 s vs 1.2 s per fold at
   *f* = 1.0). Training takes under 1 s for both.

Limits: 5 folds on one dataset, and nothing was tuned (`k`, `min_sim`,
`min_co_observations`, shrinkage). The paper's own experimental setup has not
been reproduced here (Fase 2, CLAUDE.md §9).
