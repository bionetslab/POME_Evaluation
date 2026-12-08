#!/usr/bin/env python
"""Score all imputers on the MCAR/MAR/MNAR benchmark into one tidy CSV.

For every dataset, mechanism and masked file (``data/imputation_groundtruth/{D}_{m}/``, written by
``scripts/generate_simulated_missingness.py``) the imputed values of each tool are compared with
the held-out ground truth, with the metrics of ``scripts/generate_imputation_results.py``:
MAE / MAPE (``mre_cont``) / per-variable range-normalized MAE (``nmae_cont``, ranges from the
original unmasked data) on the continuous entries and, on the categorical entries, accuracy
(``acc_cat``, pooled over all entries) and balanced accuracy (``bacc_cat``: mean per-class recall
per variable, averaged over the categorical variables with masked entries in the file).

Tools and where their imputations are read from (``data/imputation_data/<dir>/{D}_{m}/``):

    Mean/Mode, KNN, MissForest, AutoComplete   meanmode|knn|missforest|autocomplete/imputed_data
                                               (scripts/impute_baselines.py)
    HI-VAE, TabImpute, TabICL                  hivae|tabimpute|tabicl/imputed_data
                                               (scripts/impute_hivae.py / impute_tabimpute.py /
                                               impute_tabicl.py --mechanisms ...)
    POME                                       pome_based/imputed_{disc}_{bins}_{dim}{suffix}
                                               (src/pome_evaluation/impute_graph_based.py --mechanisms ...)

Output: ``data/imputation_mechanisms_results.csv`` with one row per (dataset, mechanism, ratio,
run, tool, dim). Missing imputed files are skipped; a coverage table (files scored per tool and
label) is printed so that incomplete cells are visible -- compare tools only on complete cells.

    python scripts/generate_mechanism_imputation_results.py
    python scripts/generate_mechanism_imputation_results.py --datasets HANCOCK --dims 16 32 64
"""
import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, mean_absolute_percentage_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from pome_evaluation import imputation_benchmark as ib  # noqa: E402
import generate_imputation_results as gir  # noqa: E402  (shared nMAE + variable ranges)

OUT_PATH = PROJECT_ROOT / "data" / "imputation_mechanisms_results.csv"
SAMPLE_TOOLS = (("Mean/Mode", "meanmode"), ("KNN", "knn"), ("MissForest", "missforest"),
                ("AutoComplete", "autocomplete"), ("HI-VAE", "hivae"), ("TabImpute", "tabimpute"),
                ("TabICL", "tabicl"))


def _read(path: Path, graph: bool) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", index_col=0, low_memory=False)
    if graph:
        df = df.drop(columns="type", errors="ignore").T
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    return df.apply(pd.to_numeric, errors="coerce")


def _macro_balanced_accuracy(truth, pred, variables) -> float:
    """Balanced accuracy per variable (mean recall over its true classes), averaged over variables."""
    if len(truth) == 0:
        return np.nan
    frame = pd.DataFrame({"v": variables, "t": truth, "p": pred})
    with warnings.catch_warnings():  # predicted classes absent from the truth of a variable
        warnings.simplefilter("ignore", UserWarning)
        return float(np.mean([balanced_accuracy_score(g["t"], g["p"]) for _, g in frame.groupby("v")]))


def score_file(gt_path: Path, lbl: str, args, scales: dict):
    with open(gt_path, "rb") as f:
        gt = pickle.load(f)
    samples = [str(s) for s, _ in gt]
    variables = [str(v) for _, v in gt]
    truth = np.array([val for val, _ in gt.values()], dtype=float)
    is_cont = np.array([t == "cont" for _, t in gt.values()])
    ratio, run = ib.parse_name(gt_path.name)
    name = ib.input_name(ratio, run)

    sources = [(tool, -1, ib.imputed_path(d, lbl, name), False) for tool, d in SAMPLE_TOOLS]
    sources += [("POME", dim, ib.IMPUTATION_ROOT / "pome_based" / lbl /
                 f"imputed_{args.discretization}_{args.bins}_{dim}{args.pome_suffix}" / name, True)
                for dim in args.dims]
    rows = []
    for tool, dim, path, graph in sources:
        if not path.exists():
            continue
        df = _read(path, graph)
        ri, ci = df.index.get_indexer(samples), df.columns.get_indexer(variables)
        if (ri < 0).any() or (ci < 0).any():
            raise ValueError(f"{path}: masked entries not found in the imputed table")
        pred = df.to_numpy(dtype=float)[ri, ci]
        if np.isnan(pred).any():
            raise ValueError(f"{path}: {int(np.isnan(pred).sum())} masked entries not imputed")
        cat_pred = pred[~is_cont] if tool == "POME" else np.round(pred[~is_cont])
        cont_truth, cont_pred = truth[is_cont], pred[is_cont]
        rows.append({
            "dataset": ib.base_dataset(lbl), "mechanism": lbl.rsplit("_", 1)[1],
            "na_ratio": ratio, "run": run, "tool": tool, "dim": dim,
            "mae_cont": mean_absolute_error(cont_truth, cont_pred) if is_cont.any() else np.nan,
            "nmae_cont": gir._macro_nmae(cont_truth, cont_pred, np.array(variables)[is_cont], scales),
            "mre_cont": (mean_absolute_percentage_error(cont_truth, cont_pred)
                         if is_cont.any() else np.nan),
            "acc_cat": accuracy_score(truth[~is_cont], cat_pred) if (~is_cont).any() else np.nan,
            "bacc_cat": _macro_balanced_accuracy(truth[~is_cont], cat_pred,
                                                 np.array(variables)[~is_cont]),
            "n_cont": int(is_cont.sum()), "n_cat": int((~is_cont).sum()),
        })
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--datasets", nargs="+", default=list(ib.BASE_DATASETS), choices=ib.BASE_DATASETS)
    p.add_argument("--mechanisms", nargs="+", default=list(ib.MECHANISMS), choices=ib.MECHANISMS)
    p.add_argument("--dims", nargs="+", type=int, default=[32], help="POME dims (default 32)")
    p.add_argument("--bins", type=int, default=15)
    p.add_argument("--discretization", default="z", choices=["z", "nonlinear"])
    p.add_argument("--pome-suffix", default="_pome",
                   help="POME output-dir suffix (impute_graph_based.py --output-suffix)")
    p.add_argument("--out", type=Path, default=OUT_PATH)
    args = p.parse_args()

    rows = []
    for dataset in args.datasets:
        scales = gir._load_variable_range(dataset)
        for mech in args.mechanisms:
            lbl = ib.label(dataset, mech)
            gt_files = sorted((ib.GT_ROOT / lbl).glob("masked_values_*.pkl"))
            if not gt_files:
                print(f"[skip] {lbl}: no ground truth")
                continue
            for gt_path in gt_files:
                rows.extend(score_file(gt_path, lbl, args, scales))
            print(f"[scored] {lbl}: {len(gt_files)} masked files")
    if not rows:
        sys.exit("nothing scored")

    res = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"\n{len(res)} rows -> {args.out}")
    coverage = (res.assign(tool=res["tool"] + np.where(res["dim"] >= 0, " d=" + res["dim"].astype(str), ""))
                .pivot_table(index=["dataset", "mechanism"], columns="tool", values="run",
                             aggfunc="count", fill_value=0))
    print("\nScored files per tool (complete = 50):")
    print(coverage.to_string())


if __name__ == "__main__":
    main()
