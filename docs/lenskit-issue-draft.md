# Draft issue for `lenskit/lkpy`

> **Catatan untuk pengirim (hapus sebelum kirim):**
> - Kirim sebagai issue / Discussion di `lenskit/lkpy`, **bukan** PR. PR hanya
>   setelah maintainer merespons positif (CLAUDE.md §8, §10).
> - Link repo sudah diisi dengan `https://github.com/mie-intel/gmcc` (publik,
>   branch `master`). Pastikan CI di sana hijau sebelum kirim.
> - Tempat kirim: README lkpy menunjuk dua jalur, yaitu issue tracker
>   (https://github.com/lenskit/lkpy/issues) dan Discussions organisasi
>   (https://github.com/orgs/lenskit/discussions). Usulan fitur yang masih
>   minta pendapat lebih cocok di Discussions, sedangkan issue cocok kalau
>   sudah siap dikerjakan. Saranku: Discussions (kategori Ideas, kalau ada).
>   Cek juga apakah issue tracker punya template.
> - Semua angka berasal dari `benchmarks/movielens100k/results/folds-full.csv`.
>   Kalau benchmark diulang, perbarui angkanya. Nama model di benchmark:
>   `itemknn` = `itemknn`, `gmcc` = `gmcc-itemknn`, `globalcos` =
>   `globalcos+itemmean`, μ-prediction = `gmcc-sim+mupred`.
> - Pak Slamet di-mention sebagai `@ocsmartboy` (keputusan pengguna,
>   2026-12-03).
> - CONTRIBUTING lkpy mewajibkan pengungkapan penggunaan AI. Paragraf
>   "Disclosure" di akhir issue sudah disiapkan. Kalimat "I reviewed the code
>   and results" hanya boleh dipertahankan kalau memang sudah kamu review.
> - Paket belum ada di PyPI, jadi issue menulis "installable from the
>   repository". Kalau 0.1.0 sudah rilis duluan, ganti ke `pip install gmcc[lenskit]`.
> - **Untuk tahap PR nanti** (CONTRIBUTING lkpy):
>   - Setiap commit yang dibantu agen wajib punya trailer, misalnya
>     `Assisted-By: Claude Code 2.1.335 (Claude Opus 5.5)`. Ini menggantikan
>     trailer `Co-Authored-By` yang dipakai di repo kita.
>   - Deskripsi PR juga harus mengungkapkan penggunaan agen/LLM.
>   - Setup: fork, lalu `uv sync` dan `uv run prek install` (atau pakai
>     devcontainer). Butuh compiler Rust + C karena paketnya ada bagian Rust,
>     walaupun opsi (1) cukup mengubah Python (`_center_ratings`) saja.
>   - Test: `uv run just test`. Hook `prek` menangani format Python/Rust, Ruff,
>     dan Clippy. Alur kerja ada di wiki: https://github.com/lenskit/lkpy/wiki/DevWorkflow
>   - Docstring gaya Google (Sphinx Napoleon) untuk semua API publik.
>   - Behaviour test wajib; property test Hypothesis dianjurkan untuk fungsi inti.
>   - Pesan commit: ringkasan satu baris, baris kosong, lalu penjelasan.

---

**Title:** Proposal: global-mean centering option for `ItemKNNScorer` (GMCC similarity, with benchmark)

## Summary

I'd like to propose a small, opt-in change to item-kNN in explicit-feedback
mode: centre ratings on the **global mean** instead of per-item means *when
computing similarities*, while still using item means for prediction.

The motivation is **Global Mean-Centered Correlation (GMCC)**, a similarity
measure designed for sparse data:

> Wiyono, S., Adji, T. B., Nugroho, H. A., & Wibirama, S. (2026). Global
> mean-centered correlation: A variance-reduced and theoretically grounded
> similarity measure for sparse data environments. *Information Sciences*,
> 749, 123502. https://doi.org/10.1016/j.ins.2026.123502

cc @ocsmartboy (Slamet Wiyono, first author of the paper and of the reference
implementation, https://github.com/ocsmartboy/gmcc).

Pearson-style centring uses each entity's own mean. With few ratings that
mean is a noisy estimate. GMCC centres every rating on a single global mean μ
over all observed ratings, which is far more stable:

```
GMCC(i, j) = Σ_{u∈U_ij} (r_ui − μ)(r_uj − μ)
             / ( sqrt(Σ_{u∈U_ij} (r_ui − μ)²) · sqrt(Σ_{u∈U_ij} (r_uj − μ)²) )
```

Here `U_ij` is the set of users who rated both items.

Before opening a PR, I'd like to know whether this fits LensKit and which of
the shapes below you'd prefer.

## Benchmark (MovieLens 100K)

Reproducible script:
https://github.com/mie-intel/gmcc/tree/master/benchmarks/movielens100k. It uses
only public LensKit APIs (`crossfold_users`, `topn_pipeline`, `RunAnalysis`,
`RMSE`/`MAE`/`NDCG`).

- 5-fold user-based CV (`crossfold_users`, `SampleFrac(0.2)`), seed `20261203`.
- To probe sparsity, each fold's training set is also thinned to a fraction
  *f* ∈ {1.0, 0.5, 0.25, 0.1} of its ratings. The thinning is seeded and
  identical for all models; test sets are untouched.
- Every model uses `k = 20`, `min_sim = 1e-6`, explicit feedback and
  defaults otherwise. Nothing was tuned.
- RMSE comes from the standard `predicts_ratings=True` pipeline, with
  `BiasScorer` as fallback.
- LensKit 2026.5.0, Python 3.13, NumPy 2.5.

All variants keep LensKit's **item-mean prediction** and change only the
similarity:

| variant | similarity |
|---|---|
| `itemknn` | stock: item-mean-centred cosine over full vectors |
| `globalcos` | global-μ-centred cosine over full vectors (a minimal `center="global"`) |
| `gmcc` | exact GMCC: global-μ centring, co-rated (`U_ij`) denominator |

The `gmcc` row is exactly the third-party scorer
`gmcc.lenskit.GMCCItemKNNScorer`. The `globalcos` row is a benchmark-only
implementation of option (1) below.

To check that the comparison is fair, I re-implemented stock item-kNN inside
the same harness. It reproduces `ItemKNNScorer` on fold 0: RMSE 0.88184 vs
0.88182, with identical coverage.

**Paired RMSE difference vs stock `itemknn`.** Mean ± std over folds; negative
is better. The bracket is the number of folds won, out of 5.

| *f* | stock RMSE | `globalcos` | `gmcc` |
|---:|---:|---:|---:|
| 1.0  | 0.9008 | −0.003 ± 0.005 (4/5) | +0.017 ± 0.005 (0/5) |
| 0.5  | 0.9591 | −0.006 ± 0.003 (5/5) | +0.004 ± 0.004 (1/5) |
| 0.25 | 1.0598 | −0.005 ± 0.014 (3/5) | −0.009 ± 0.012 (3/5) |
| 0.1  | 1.1761 | −0.007 ± 0.008 (4/5) | −0.017 ± 0.011 (5/5) |

Item coverage (the share of test pairs scored without fallback) rises with
global centring: at *f* = 0.1 it is 0.771 vs 0.741 for stock.

## Caveats

- **The gains are small.** `globalcos` improves RMSE by 0.003–0.007 and wins
  16 of 20 fold × sparsity cases, but only at *f* = 0.5 is the gain clearly
  outside fold noise. Exact GMCC helps more on very sparse data (*f* = 0.1,
  5/5 folds) and hurts on dense data.
- **On thinned data no kNN variant beats `BiasScorer`.** At *f* ≤ 0.5,
  `BiasScorer` has lower RMSE than every kNN variant, the stock one included.
  The sparse-regime improvement is relative to stock item-kNN.
- **Prediction must stay item-mean-centred.** I also benchmarked a scorer that
  uses μ for prediction (`μ + Σ s·(r − μ) / Σ|s|`, with GMCC similarity). It
  is worse than stock in 20/20 cases, by 0.03–0.04 RMSE. Per-item effects matter for
  prediction. In `ItemKNNScorer` the same `item_means` currently serve both
  similarity centring and scoring, so the option must change only the former.
- **`center="global"` alone is not GMCC.** LensKit's cosine normalises over
  full item vectors, while GMCC normalises over co-rated users only. The
  benchmark shows the two behave differently, so they should not share a
  name.
- **The ranking results are inconclusive.** nDCG@10 is near zero for every
  explicit-rating variant (stock included), so I make no ranking claim.
- This is one dataset with 5 folds and no tuning.

## Possible shapes

1. **Small: centring option.** Add `center: Literal["item", "global"] = "item"`
   to `ItemKNNConfig`, used in explicit mode only. In `_center_ratings`,
   `"global"` subtracts μ for the similarity computation. `item_means` is
   still computed and used for scoring. No change to the Rust kernels, the
   default behaviour is unchanged, and the change comes with tests and docs.
   This captures the `globalcos` result.
2. **Larger: GMCC similarity.** Add a similarity whose denominator uses only
   co-rated users. This needs a new similarity path, since the current
   pipeline pre-normalises rows before the pairwise products. It captures the
   stronger sparse-data effect, at the cost of more code.
3. **Neither in core.** GMCC is already available as a third-party LensKit
   scorer, `gmcc.lenskit.GMCCItemKNNScorer`
   (https://github.com/mie-intel/gmcc; installable from the repository, PyPI
   release pending), built on the public `Component` / `Trainable` API. A
   pointer in the docs would be enough.

I'm happy to prepare a PR for (1) — or (2) if you think it's worthwhile —
following the project's conventions: Pydantic config, tests, docs and
changelog. Feedback on whether this belongs in LensKit at all is welcome too.

**Disclosure:** the `gmcc` package, the benchmark code and this write-up were
prepared with the help of a coding agent (Claude Code with Claude Opus 5.5).
I reviewed the code and results. Any PR would follow the `Assisted-By`
trailer policy in CONTRIBUTING.
