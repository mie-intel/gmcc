"""MovieLens 100K benchmark: GMCC item-kNN vs LensKit's stock item-kNN.

Protocol (fixed, reproducible):

* Data: MovieLens 100K (943 users, 1682 items, 100,000 ratings); run
  ``download.py`` first.
* Split: 5-fold user-based cross-validation
  (:func:`lenskit.splitting.crossfold_users`); for each test user, 20% of
  their ratings are held out at random (``SampleFrac(0.2)``). Seeded.
* Sparsity: each fold's training set is additionally thinned to a fraction
  ``f`` of its ratings, uniformly at random (seeded, identical for every
  model). ``f = 1.0`` is the standard setting; smaller ``f`` probes the sparse
  regime the GMCC paper targets. Test sets are never thinned.
* Models (all explicit feedback, ``k = 20`` neighbours, ``min_sim = 1e-6``):

  - ``bias``: :class:`lenskit.basic.BiasScorer` (reference floor);
  - ``itemknn``: :class:`lenskit.knn.ItemKNNScorer` (item-mean-centred
    cosine on full vectors);
  - ``gmcc-itemknn``: :class:`gmcc.lenskit.GMCCItemKNNScorer` (GMCC
    similarity: global-mean centring, co-observed denominator; item-mean
    prediction as stock, so only the similarity differs);
  - ``gmcc-sim+mupred``: diagnostic ablation (``ablations.py``, not part of
    the package): GMCC similarity with prediction centred on the global mean
    instead of item means;
  - ``globalcos+itemmean``: diagnostic ablation: global-mean-centred cosine
    over *full* vectors (a minimal ``center="global"``, not GMCC) with
    item-mean prediction.

* Metrics:

  - ``rmse`` / ``mae``: LensKit metrics on rating predictions with the
    standard :class:`~lenskit.basic.BiasScorer` fallback for pairs the scorer
    cannot predict (LensKit's ``predicts_ratings=True`` pipeline);
  - ``coverage``: fraction of test ratings the scorer predicts by itself;
  - ``rmse_common``: RMSE of the raw scorer on the test pairs that *every*
    kNN scorer can predict (no fallback, like-for-like);
  - ``ndcg10``: LensKit ``NDCG(n=10)`` (binary relevance: held-out items are
    relevant) on top-10 lists ranked by predicted rating over all training
    items the user has not rated.

Usage::

    python benchmarks/movielens100k/run.py            # full run
    python benchmarks/movielens100k/run.py --quick    # 1 fold, f = 1.0 only
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from ablations import (  # benchmark-only diagnostic
    GlobalCosItemMeanPred,
    GMCCSimGlobalMeanPred,
)
from lenskit.basic import BiasScorer
from lenskit.batch import BatchPipelineRunner
from lenskit.data import Dataset, from_interactions_df, load_movielens
from lenskit.knn import ItemKNNScorer
from lenskit.metrics import MAE, NDCG, RMSE, RunAnalysis
from lenskit.pipeline import Component, topn_pipeline
from lenskit.splitting import SampleFrac, TTSplit, crossfold_users

import gmcc
from gmcc.lenskit import GMCCItemKNNScorer

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "ml-100k.zip"
RESULTS = HERE / "results"

SEED = 20261203
N_FOLDS = 5
HOLDOUT_FRAC = 0.2
TRAIN_FRACS = (1.0, 0.5, 0.25, 0.1)
K = 20
MIN_SIM = 1.0e-6
TOPN = 10

MODELS: dict[str, Callable[[], Component]] = {
    "bias": lambda: BiasScorer(),
    "itemknn": lambda: ItemKNNScorer(max_nbrs=K, min_sim=MIN_SIM, feedback="explicit"),
    "gmcc-itemknn": lambda: GMCCItemKNNScorer(
        max_nbrs=K, min_sim=MIN_SIM, feedback="explicit"
    ),
    "gmcc-sim+mupred": lambda: GMCCSimGlobalMeanPred(
        max_nbrs=K, min_sim=MIN_SIM, feedback="explicit"
    ),
    "globalcos+itemmean": lambda: GlobalCosItemMeanPred(
        max_nbrs=K, min_sim=MIN_SIM, feedback="explicit"
    ),
}
KNN_MODELS = (
    "itemknn",
    "gmcc-itemknn",
    "gmcc-sim+mupred",
    "globalcos+itemmean",
)


def thin(train: Dataset, frac: float, rng: np.random.Generator) -> Dataset:
    """Keep a uniform random ``frac`` of the training ratings."""
    if frac >= 1.0:
        return train
    df = train.interaction_matrix(format="pandas", original_ids=True)
    keep = rng.random(len(df)) < frac
    return from_interactions_df(df[keep].reset_index(drop=True))


def run_model(
    name: str, train: Dataset, split: TTSplit
) -> tuple[dict[str, float], pd.DataFrame]:
    pipe = topn_pipeline(MODELS[name](), predicts_ratings=True, n=TOPN)
    t0 = time.perf_counter()
    pipe.train(train)
    t_train = time.perf_counter() - t0

    runner = BatchPipelineRunner(n_jobs=1)
    runner.score("scorer", output="raw")
    runner.predict()
    runner.recommend(n=TOPN)
    t0 = time.perf_counter()
    outs = runner.run(pipe, split.test)
    t_infer = time.perf_counter() - t0

    pa = RunAnalysis()
    pa.add_metric(RMSE())
    pa.add_metric(MAE())
    pred = pa.measure(outs.output("predictions"), split.test).list_summary()

    ra = RunAnalysis()
    ra.add_metric(NDCG(n=TOPN))
    rank = ra.measure(outs.output("recommendations"), split.test).list_summary()

    raw = outs.output("raw").to_df()[["user_id", "item_id", "score"]]
    covered = int(np.isfinite(raw["score"]).sum())
    n_test = len(split.test.to_df())

    row = {
        "rmse": float(pred.loc["RMSE", "mean"]),
        "mae": float(pred.loc["MAE", "mean"]),
        "ndcg10": float(rank.loc["NDCG@10", "mean"]),
        "coverage": covered / n_test,
        "train_s": t_train,
        "infer_s": t_infer,
    }
    return row, raw


def rmse_common(
    raws: dict[str, pd.DataFrame], test: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Test pairs (with every kNN raw score) that all kNN scorers cover."""
    merged = test[["user_id", "item_id", "rating"]]
    for name in KNN_MODELS:
        r = raws[name].rename(columns={"score": name})
        merged = merged.merge(r, on=["user_id", "item_id"], how="left")
    mask = np.all(np.isfinite(merged[list(KNN_MODELS)].to_numpy()), axis=1)
    return merged[mask], int(mask.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="1 fold, f = 1.0 only")
    args = ap.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.ParserWarning)
    if not DATA.exists():
        raise SystemExit(f"{DATA} missing: run download.py first")
    data = load_movielens(DATA)

    fracs = (1.0,) if args.quick else TRAIN_FRACS
    rng = np.random.default_rng(SEED)
    splits = list(
        crossfold_users(data, N_FOLDS, SampleFrac(HOLDOUT_FRAC, rng=rng), rng=rng)
    )
    if args.quick:
        splits = splits[:1]

    rows: list[dict[str, object]] = []
    for fold, split in enumerate(splits):
        test_df = split.test.to_df()
        for frac in fracs:
            # one thinning per (fold, frac), shared by every model
            thin_rng = np.random.default_rng([SEED, fold, int(frac * 1000)])
            train = thin(split.train, frac, thin_rng)
            raws: dict[str, pd.DataFrame] = {}
            for name in MODELS:
                row, raw = run_model(name, train, split)
                raws[name] = raw
                rows.append(
                    {
                        "fold": fold,
                        "train_frac": frac,
                        "n_train": train.interaction_count,
                        "model": name,
                        **row,
                    }
                )
                print(
                    f"fold={fold} f={frac:<4} {name:<13} "
                    f"rmse={row['rmse']:.4f} ndcg10={row['ndcg10']:.4f} "
                    f"cov={row['coverage']:.3f} "
                    f"({row['train_s']:.1f}s+{row['infer_s']:.1f}s)",
                    flush=True,
                )
            common, n_common = rmse_common(raws, test_df)
            for name in KNN_MODELS:
                err = common[name] - common["rating"]
                val = float(np.sqrt(np.mean(err**2)))
                for r in rows:
                    if (r["fold"], r["train_frac"], r["model"]) == (
                        fold,
                        frac,
                        name,
                    ):
                        r["rmse_common"] = val
                        r["n_common"] = n_common

    df = pd.DataFrame(rows)
    write_results(df, quick=args.quick)


def write_results(df: pd.DataFrame, *, quick: bool) -> None:
    import lenskit

    RESULTS.mkdir(exist_ok=True)
    tag = "quick" if quick else "full"
    df.to_csv(RESULTS / f"folds-{tag}.csv", index=False, float_format="%.6f")

    metrics = ["rmse", "mae", "rmse_common", "coverage", "ndcg10"]
    agg = df.groupby(["train_frac", "model"], sort=False)[metrics].agg(["mean", "std"])
    agg = agg.sort_index(level="train_frac", ascending=False, sort_remaining=False)

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lenskit": lenskit.__version__,
        "gmcc": gmcc.__version__,
        "seed": SEED,
        "folds": int(df["fold"].nunique()),
        "holdout_frac": HOLDOUT_FRAC,
        "k": K,
        "min_sim": MIN_SIM,
    }
    lines = [
        f"# MovieLens 100K: GMCC item-kNN vs LensKit item-kNN ({tag})",
        "",
        "Generated by `benchmarks/movielens100k/run.py`. "
        "Mean ± std over folds. Lower is better for RMSE/MAE; higher for "
        "coverage and nDCG@10.",
        "",
        "```json",
        json.dumps(env, indent=2),
        "```",
        "",
        "| train frac | model | RMSE | MAE | RMSE (common pairs) | coverage "
        "| nDCG@10 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for (frac, model), r in agg.iterrows():

        def fmt(m: str, r: pd.Series = r) -> str:
            mean, std = r[(m, "mean")], r[(m, "std")]
            if pd.isna(mean):
                return "–"
            return f"{mean:.4f} ± {0.0 if pd.isna(std) else std:.4f}"

        lines.append(
            f"| {frac:g} | {model} | {fmt('rmse')} | {fmt('mae')} | "
            f"{fmt('rmse_common')} | {fmt('coverage')} | {fmt('ndcg10')} |"
        )
    (RESULTS / f"summary-{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
