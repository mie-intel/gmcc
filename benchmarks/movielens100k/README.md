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
| `gmcc-itemknn` | GMCC: global-μ centring, co-observed (`I_uv`) denominator | global μ |
| `gmcc-sim+itemmean` | GMCC (the same matrix as `gmcc-itemknn`) | item mean (as stock) |

`gmcc-sim+itemmean` is a **diagnostic ablation**, defined in `ablations.py`.
It is not part of the package or of any proposal. `gmcc-itemknn` changes two
things relative to stock: the similarity measure and the prediction baseline.
The ablation changes only the similarity, so `gmcc-sim+itemmean` vs `itemknn`
isolates the effect of the GMCC similarity.

## Results

Environment: Python 3.13.13, NumPy 2.5.5, pandas 3.1.2, LensKit 2026.5.0,
gmcc 0.1.0. Values are mean ± std over 5 folds. "Folds won" counts the folds
(of 5) where the model's RMSE is below `itemknn` on the same split.

RMSE with fallback (lower is better):

| *f* | bias | itemknn | gmcc-itemknn | gmcc-sim+itemmean |
|---:|---:|---:|---:|---:|
| 1.0  | 0.9305 ± 0.018 | **0.9008** ± 0.015 | 0.9401 ± 0.025 (0/5) | 0.9181 ± 0.018 (0/5) |
| 0.5  | **0.9505** ± 0.017 | 0.9591 ± 0.020 | 0.9963 ± 0.029 (0/5) | 0.9636 ± 0.022 (1/5) |
| 0.25 | **0.9933** ± 0.024 | 1.0598 ± 0.028 | 1.0915 ± 0.030 (0/5) | 1.0511 ± 0.025 (3/5) |
| 0.1  | **1.0696** ± 0.036 | 1.1761 ± 0.031 | 1.2036 ± 0.033 (0/5) | 1.1590 ± 0.032 (5/5) |

RMSE on common pairs (raw kNN scorers, no fallback):

| *f* | itemknn | gmcc-itemknn | gmcc-sim+itemmean |
|---:|---:|---:|---:|
| 1.0  | **0.9073** | 0.9772 | 0.9385 |
| 0.5  | **0.9509** | 1.0134 | 0.9635 |
| 0.25 | 1.0194 | 1.0642 | **1.0094** |
| 0.1  | 1.1665 | 1.1918 | **1.1288** |

Coverage and nDCG@10:

| *f* | coverage itemknn | coverage GMCC | nDCG@10 itemknn | nDCG@10 gmcc-itemknn | nDCG@10 gmcc-sim+itemmean |
|---:|---:|---:|---:|---:|---:|
| 1.0  | 0.996 | 0.999 | 0.042 | **0.058** | 0.002 |
| 0.5  | 0.989 | 0.997 | **0.017** | 0.003 | 0.002 |
| 0.25 | 0.966 | 0.980 | **0.012** | 0.006 | 0.005 |
| 0.1  | 0.741 | 0.771 | **0.033** | 0.028 | 0.019 |

Full per-model numbers, including MAE, are in `results/summary-full.md`.

## Findings

1. **The packaged scorer (`gmcc-itemknn`) does not beat stock item-kNN on
   RMSE.** It loses in every fold at every sparsity level, by 0.03–0.04 RMSE.
2. **Most of that gap comes from the global-μ prediction baseline, not from
   the similarity.** Keeping the GMCC similarity but predicting around item
   means as stock does (`gmcc-sim+itemmean`) recovers 56% of the gap at full
   density, and all of it (and more) at *f* ≤ 0.25. MovieLens has strong per-item effects, and a single global μ cannot
   absorb them.
3. **The GMCC similarity helps in the sparse regime, consistent with the
   paper's claim.** With the predictor held fixed, GMCC similarity beats
   stock in 5/5 folds at *f* = 0.1 (RMSE 1.159 vs 1.176; common pairs 1.129
   vs 1.167) and in 3/5 folds at *f* = 0.25. It loses at full density. It
   also covers more test pairs at every *f*.
4. **Caveat: at *f* ≤ 0.5 every kNN model is worse than `BiasScorer`.** With
   `k = 20`, no shrinkage and no tuning, kNN is not the right tool in those
   regimes. The GMCC advantage there is relative to stock item-kNN, not an
   absolute win.
5. **nDCG@10 is near zero for every explicit-rating model and is not
   conclusive.** Ranking by predicted rating favours obscure items with few
   ratings. `gmcc-itemknn` has the best nDCG at *f* = 1.0 (0.058 vs 0.042),
   but the ordering flips at lower density. A ranking claim would need an
   implicit-feedback or popularity-aware setup.
6. **Cost:** GMCC inference is about 3× slower than stock (pure NumPy loop vs
   LensKit's Rust accelerator): about 4 s vs 1.2 s per fold at *f* = 1.0.
   Training is under 1 s for both.

Not tuned: `k`, `min_sim`, `min_co_observations` and any shrinkage were left
at defaults for every model. The paper's own experimental setup has not been
reproduced here (Fase 2, CLAUDE.md §9).
