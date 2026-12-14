"""Inductive TabICL-imputation + autoencoder embeddings (train-fit, test-transform) for linear probing.

Competitor of POME in the inductive linear-probing analysis
(``scripts/linear_probe_inductive_embeddings.py``). It is the train/test version of the
"impute, then embed" competitor of the clustering analysis (``scripts/impute_full_tabicl.py``
and ``scripts/embed_autoencoder.py``, method label TABICLAE / "TabICL-imputation+AE"), with the
same settings. It runs on the train/test splits that POME's inductive embeddings use
(``data/train_test_splits/<dataset>/split_NN_{train,test}_pome.tsv``). Nothing is fit on
test samples:

1. TabICL imputation (``TabICLUnsupervised`` with the benchmark settings of
   ``scripts/impute_tabicl.py``) is fit on the training split, i.e. the training rows are the
   in-context data of every conditional prediction. ``impute`` then fills in the training
   split and, in a separate call, the test split; each missing test cell is predicted with the
   training rows as context, given the test row's other values. The columns are visited in the
   order of their missingness in the training split (``impute_full_tabicl.impute_context_order``),
   not, as in the package's ``impute``, in that of the rows being imputed, so a test sample's
   imputation does not depend on which other test samples are imputed with it (up to float32
   noise of batched GPU inference); on the training split both orders coincide. The imputation is done once per split; it is cached under
   ``output/inductive_competitors/_tabiclae_imputed/<dataset>/split_NN_{train,test}.tsv`` and
   shared by all dims and runs.
2. Design matrix: continuous variables are z-scored with the training mean and std. Categorical
   variables are one-hot encoded over the categories seen in the training split, so a test
   category never seen in training gets an all-zero block. (LUAD's ID-like categoricals,
   "Other Patient ID" and "Form completion date", produce most of these.)
3. The autoencoder of ``embed_autoencoder.py`` (p-256-128-d, ReLU, MSE, Adam 1e-3, batch 64,
   100 epochs, seeds = run) is trained on the training rows only. The bottleneck of the
   frozen encoder embeds the training and test samples.

    output: output/inductive_competitors/tabiclae/<dataset>/split_NN/dim_D/run_RR_{train,test}.csv

GPU (TabICL; the autoencoder runs on CPU unless --device cuda):
    sbatch --job-name=ind_tabiclae container/submit.sh scripts/embed_tabiclae_inductive.py \
        [--datasets hancock] [--runs 0 1 2 3 4]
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
import embed_autoencoder as ae  # noqa: E402
import impute_full_tabicl as tabicl_imp  # noqa: E402
import impute_tabicl  # noqa: E402
from pome_evaluation.tabular_inputs import (INDUCTIVE_COMPETITOR_ROOT, SPLIT_DATASETS,  # noqa: E402
                                            inductive_paths, load_split_tables, split_ids,
                                            write_embedding_csv)

METHOD = "tabiclae"
IMPUTED_ROOT = os.path.join(INDUCTIVE_COMPETITOR_ROOT, "_tabiclae_imputed")


def impute_split(dataset, split, imputer_cls, device, overwrite=False):
    """Return (imputed train, imputed test, categorical columns) of one split, cached."""
    train, test, cat_cols = load_split_tables(dataset, split)
    paths = [os.path.join(IMPUTED_ROOT, dataset, "split_%02d_%s.tsv" % (split, part))
             for part in ("train", "test")]
    if not overwrite and all(os.path.exists(p) for p in paths):
        out = [pd.read_csv(p, sep="\t", index_col=0) for p in paths]
        for df in out:
            df.index = df.index.astype(str)
            df.columns = df.columns.astype(str)
        return out[0].loc[train.index, train.columns], out[1].loc[test.index, train.columns], cat_cols

    t0 = time.time()
    imputer = tabicl_imp.fit_imputer(imputer_cls, train, cat_cols, device)
    label = "%s split %d" % (dataset, split)
    imp_train = tabicl_imp.impute_rows(imputer, train, label + " train", context_order=True)
    imp_test = tabicl_imp.impute_rows(imputer, test[train.columns], label + " test",
                                      context_order=True)
    os.makedirs(os.path.dirname(paths[0]), exist_ok=True)
    for df, p in zip((imp_train, imp_test), paths):
        df.to_csv(p + ".tmp", sep="\t")
        os.replace(p + ".tmp", p)
    print("  [TabICL %4.0fs] %s split %02d" % (time.time() - t0, dataset, split), flush=True)
    if device.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()
    return imp_train, imp_test, cat_cols


def design_matrices(imp_train, imp_test, cat_cols):
    """z-score (train statistics) + one-hot (training categories) -> float32 train/test."""
    cat_set = set(cat_cols)
    cont_cols = [c for c in imp_train.columns if c not in cat_set]
    tr = imp_train[cont_cols].to_numpy(float)
    mean, std = tr.mean(0), tr.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    blocks_tr, blocks_te = [(tr - mean) / std], [(imp_test[cont_cols].to_numpy(float) - mean) / std]
    for col in cat_cols:
        cats = sorted(imp_train[col].astype(str).unique())
        blocks_tr.append(pd.get_dummies(pd.Categorical(imp_train[col].astype(str), cats)).to_numpy(float))
        blocks_te.append(pd.get_dummies(pd.Categorical(imp_test[col].astype(str), cats)).to_numpy(float))
    return (np.hstack(blocks_tr).astype(np.float32), np.hstack(blocks_te).astype(np.float32))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=SPLIT_DATASETS, default=list(SPLIT_DATASETS))
    p.add_argument("--splits", nargs="+", type=int, default=None, help="default: all")
    p.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--runs", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="autoencoder device (default cpu, as in the clustering analysis)")
    p.add_argument("--impute-device", default=None,
                   help="TabICL device (default: cuda if available, else cpu)")
    p.add_argument("--checkpoint-dir", default=None,
                   help="directory with the two TabICL checkpoints "
                        "(default: <pome_eval ws>/models/tabicl)")
    p.add_argument("--overwrite", action="store_true")
    opts = p.parse_args()

    import torch
    impute_device = opts.impute_device or ("cuda" if torch.cuda.is_available() else "cpu")
    imputer_cls = impute_tabicl.make_imputer_class(
        opts.checkpoint_dir or impute_tabicl.default_checkpoint_dir())
    device = torch.device(opts.device if opts.device == "cpu" or torch.cuda.is_available()
                          else "cpu")
    for dataset in opts.datasets:
        for split in (opts.splits or split_ids(dataset)):
            todo = [(dim, run) for dim in opts.dims for run in opts.runs
                    if opts.overwrite or not all(os.path.exists(q) for q in
                                                 inductive_paths(METHOD, dataset, split, dim, run))]
            if not todo:
                continue
            imp_train, imp_test, cat_cols = impute_split(dataset, split, imputer_cls, impute_device,
                                                         opts.overwrite)
            X_tr, X_te = design_matrices(imp_train, imp_test, cat_cols)
            for dim, run in todo:
                t0 = time.time()
                encoder, final_loss = ae.train(X_tr, dim, run, opts, device)
                train_out, test_out = inductive_paths(METHOD, dataset, split, dim, run)
                write_embedding_csv(ae.encode(encoder, X_tr, device), imp_train.index, train_out)
                write_embedding_csv(ae.encode(encoder, X_te, device), imp_test.index, test_out)
                print("[done %4.0fs, last-epoch MSE %.4f] tabiclae %s split %02d dim %d run %d  "
                      "design %s / %s" % (time.time() - t0, final_loss, dataset, split, dim, run,
                                          X_tr.shape, X_te.shape), flush=True)


if __name__ == "__main__":
    main()
