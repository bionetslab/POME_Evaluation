"""Impute the full datasets (their original missingness) with TabICL, as autoencoder input.

First stage of the "impute, then embed" competitor of the unsupervised clustering analysis
(``scripts/generate_unsupervised_figure.py``, method label TABICLAE / "TabICL-imputation+AE"):
an autoencoder (``scripts/embed_autoencoder.py``) is trained on the completed tables written
here. The imputer and its settings are those of the imputation benchmark
(``scripts/impute_tabicl.py``): ``TabICLUnsupervised`` of the ``tabicl`` package, fit on the
table and imputing that same table (transductive), ``n_estimators=8``, ``n_iterations=2``,
``temperature=1e-8`` (median / most probable level), seed 42, categorical variables passed
explicitly as their integer codes, local v2 checkpoints. The imputation is done once per
dataset; the 10 autoencoder runs share it.

    input : data/input_datasets/<graph file>  (via pome_evaluation.tabular_inputs.load_table)
    output: data/embeddings_competitors/{DATASET}/imputed/{DATASET}_tabicl.tsv
            (samples x variables, original labels, no missing values)

GPU:  sbatch container/submit.sh scripts/impute_full_tabicl.py [--datasets HANCOCK ...] [--overwrite]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import impute_tabicl  # noqa: E402
from pome_evaluation.tabular_inputs import DATASETS, imputed_path, load_table  # noqa: E402

SEED = 42
N_ESTIMATORS = 8
N_ITERATIONS = 2
TEMPERATURE = 1e-8


def fit_imputer(imputer_cls, context, cat_cols, device):
    """``TabICLUnsupervised`` with the benchmark settings, fit on ``context`` (DataFrame)."""
    import torch

    torch.manual_seed(SEED)
    cat_idx = [j for j, c in enumerate(context.columns) if c in set(cat_cols)]
    imputer = imputer_cls(n_estimators=N_ESTIMATORS, categorical_features=cat_idx,
                          random_state=SEED, device=device)
    imputer.fit(context.to_numpy(np.float32))
    return imputer


def impute_context_order(imputer, X):
    """``TabICLUnsupervised.impute`` with the column order taken from the fitted context.

    The package visits the incomplete columns of ``X`` in order of their missingness rate in
    ``X`` itself, so for rows other than the context the result of one row depends on which
    other rows are imputed with it. Here the order is the missingness rate in the context
    (``imputer.X_``, ties by position), the same for every call: each row's imputation then
    depends only on that row and the context. For ``X`` = the context this is exactly the
    package's ``impute`` (same order, same warm start, same per-column predictions).
    """
    X_imp = np.asarray(X, dtype=np.float32).copy()
    rng = np.random.default_rng(imputer.random_state)
    ctx_rate = np.isnan(imputer.X_).mean(axis=0)
    columns = sorted((j for j in range(imputer.n_features_in_) if np.isnan(X_imp[:, j]).any()),
                     key=lambda j: ctx_rate[j])
    masks = {j: np.isnan(X_imp[:, j]) for j in columns}
    for j in columns:                                  # warm start: context median / mode
        col = imputer.X_[:, j]
        if j in imputer.categorical_features_:
            vals, counts = np.unique(col[~np.isnan(col)], return_counts=True)
            fill = vals[np.argmax(counts)] if len(vals) > 0 else 0.0
        else:
            fill = float(np.nanmedian(col))
        X_imp[masks[j], j] = fill
    for _ in range(N_ITERATIONS):
        for j in columns:
            train_mask = ~np.isnan(imputer.X_[:, j])
            if train_mask.sum() < imputer._MIN_SAMPLES_PER_CONDITIONAL:
                X_imp[masks[j], j] = np.nanmean(imputer.X_[:, j])
                continue
            X_imp[masks[j], j] = imputer._sample_column(
                col_idx=j, cond_features=[k for k in range(imputer.n_features_in_) if k != j],
                X_test=X_imp[masks[j]], train_mask=train_mask, temperature=TEMPERATURE, rng=rng)
    return X_imp


def impute_rows(imputer, table, label, context_order=False):
    """Impute ``table`` with a fitted imputer; observed values are kept exactly.

    ``context_order=True`` uses ``impute_context_order`` (inductive use: rows that are not the
    context); otherwise the package's ``impute``.
    """
    values = table.to_numpy(np.float32)
    if context_order:
        out = impute_context_order(imputer, values).astype(float)
    else:
        out = imputer.impute(values, temperature=TEMPERATURE,
                             n_iterations=N_ITERATIONS).astype(float)
    observed = ~np.isnan(values)
    out[observed] = table.to_numpy(float)[observed]
    if np.isnan(out).any():
        raise RuntimeError("%s: %d values still missing" % (label, int(np.isnan(out).sum())))
    return pd.DataFrame(out, index=table.index, columns=table.columns)


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint-dir", default=None,
                   help="directory with the two TabICL checkpoints "
                        "(default: <pome_eval ws>/models/tabicl)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    imputer_cls = impute_tabicl.make_imputer_class(
        args.checkpoint_dir or impute_tabicl.default_checkpoint_dir())
    for dataset in args.datasets:
        out_path = imputed_path(dataset)
        if os.path.exists(out_path) and not args.overwrite:
            print("[skip] %s exists" % out_path)
            continue
        t0 = time.time()
        table, cat_cols = load_table(dataset)
        out = impute_rows(fit_imputer(imputer_cls, table, cat_cols, args.device), table, dataset)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        out.to_csv(out_path + ".tmp", sep="\t")
        os.replace(out_path + ".tmp", out_path)
        print("[done %4.0fs] %s -> %s" % (time.time() - t0, dataset, out_path), flush=True)


if __name__ == "__main__":
    main()
