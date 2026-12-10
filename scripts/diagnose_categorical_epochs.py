#!/usr/bin/env python
"""Why does categorical balanced accuracy change with training epochs? Decoder scores per epoch.

Retrains POME (defaults of ``generate_imputation_epoch_results.py``: d = 32, z / 15 bins, seed 42,
MCAR masks) on a subset of masked files and, at each snapshot epoch, records for every entry of
every categorical variable the decoder score of each of its categories:

  split = "masked"    the held-out entries (what the imputation figures score)
  split = "observed"  the entries visible during training (training fit)

For binary variables the margin s(level 1) - s(level 0) is a continuous score: its AUC separates
the ranking quality of the embeddings from the argmax decision (margin > 0) that POME imputes with.

Output: output/imputation_epoch_diagnosis/{DATASET}_decoder_scores.csv (one row per entry x epoch),
analysed by scripts/analyze_categorical_epochs.py.

    sbatch --export=PYTHONHASHSEED=0 container/submit.sh scripts/diagnose_categorical_epochs.py \\
        --dataset mimic --ratios 0.15 0.45 0.75 --runs 0 1 2
"""
import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from generate_imputation_epoch_results import (  # noqa: E402
    DATASET_NA_ENCODING, DATASETS, DEFAULT_BINS, DEFAULT_DIM, DEFAULT_DISCRETIZATION, DEFAULT_SEED,
    MECHANISM_SUFFIX, POME_IMPUTATION_ROOT, groundtruth_path, impute_at_snapshot)

OUT_DIR = PROJECT_ROOT / "output" / "imputation_epoch_diagnosis"
EPOCHS = (50, 100, 200, 300, 500, 750, 1000, 1500, 2000)


def category_scores(embedder, entries):
    """Decoder score of every category for (sample, variable) entries -> list of dicts."""
    import torch

    rows = []
    for sample, variable in entries:
        cats = [v for v, ok in embedder._var_value_dict[variable] if ok]
        cat_idx = torch.tensor([embedder._value_node_dict[c] for c in cats], dtype=torch.long)
        smp_idx = torch.tensor([embedder._sample_node_dict[sample]] * len(cats), dtype=torch.long)
        with torch.no_grad():
            s = embedder._fitted_decoder(embedder._all_embeddings,
                                         torch.stack([smp_idx, cat_idx])).cpu().numpy().ravel()
        for c, score in zip(cats, s):
            rows.append({"sample": sample, "variable": variable,
                         "level": float(c.split("=")[1]), "score": float(score)})
    return rows


def run_file(label, ratio, run, args, device):
    from pome.gnn_embedding import Embedder, make_deterministic

    graph_path = (POME_IMPUTATION_ROOT / (label + MECHANISM_SUFFIX) / "simulated_data"
                  / f"masked_values_{ratio}_{float(run)}.tsv")
    with open(groundtruth_path(label + MECHANISM_SUFFIX, ratio, str(run)), "rb") as f:
        gt = pickle.load(f)
    na = DATASET_NA_ENCODING.get(label, -99.0)
    df = pd.read_csv(graph_path, sep="\t", index_col=0)
    df.columns = df.columns.astype(str)
    cat_vars = df.index[df["type"] != "cont"].tolist() if "type" in df.columns else None

    masked = {(str(s), v): val for (s, v), (val, t) in gt.items() if t != "cont"}
    if cat_vars is None:
        cat_vars = sorted({v for _, v in masked})
    data = df.drop(columns="type", errors="ignore")
    observed = {(s, v): float(data.loc[v, s]) for v in cat_vars for s in data.columns
                if float(data.loc[v, s]) != na and not pd.isna(data.loc[v, s])}

    want, snaps = set(args.epochs), {}

    def cb(epoch, ae):
        if epoch in want:
            snaps[epoch] = {k: v.detach().clone().cpu() for k, v in ae.state_dict().items()}

    make_deterministic(args.seed)
    emb = Embedder(embedding_dimension=args.dim, epochs=max(args.epochs),
                   bins_per_continuous=args.bins, discretization_type=args.discretization,
                   na_encoding=na, enable_imputation=True, device=device, inductive=False,
                   layer_type="GAT",  # run with GAT, POME's imputation default until 2026-12-10
                   epoch_callback=cb)
    emb.fit(df)

    out = []
    for epoch in sorted(snaps):
        make_deterministic(args.seed)
        impute_at_snapshot(emb, snaps[epoch], na)
        for split, entries in (("masked", masked), ("observed", observed)):
            for r in category_scores(emb, list(entries)):
                r.update(split=split, truth=entries[(r["sample"], r["variable"])], epoch=epoch,
                         na_ratio=float(ratio), run=int(run))
                out.append(r)
        print(f"    epoch {epoch}: {len(masked)} masked, {len(observed)} observed entries", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default="mimic", choices=list(DATASETS))
    p.add_argument("--ratios", nargs="+", default=["0.15", "0.45", "0.75"])
    p.add_argument("--runs", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", nargs="+", type=int, default=list(EPOCHS))
    p.add_argument("--dim", type=int, default=DEFAULT_DIM)
    p.add_argument("--bins", type=int, default=DEFAULT_BINS)
    p.add_argument("--discretization", default=DEFAULT_DISCRETIZATION)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    warnings.filterwarnings("ignore")
    label = DATASETS[args.dataset]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for ratio in args.ratios:
        for run in args.runs:
            print(f"[{label}] ratio {ratio} run {run}", flush=True)
            rows += run_file(label, ratio, run, args, device)
    path = OUT_DIR / f"{label}_decoder_scores.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"{len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
