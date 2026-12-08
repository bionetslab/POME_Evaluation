#!/usr/bin/env python
"""Imputation figures of the MCAR/MAR/MNAR benchmark, one per embedding size and mechanism.

Same layout, metrics, ranking and significance tests as the main imputation figure
(``scripts/generate_imputation_figure.py``): average ranks across datasets per missingness
ratio (a, e) and per-dataset violins with Mann-Whitney tests against POME (b-d, f-h), for
categorical per-variable balanced accuracy and per-variable range-normalized MAE. Tools: POME (the given dim),
MissForest, KNN, AutoComplete, HI-VAE, TabImpute and TabICL -- the competitors of the main figure, so
order and colours match it; the Mean/Mode baseline is left out.

Input: ``data/imputation_mechanisms_results.csv`` from
``scripts/generate_mechanism_imputation_results.py --dims 16 32 64``.
Output: ``output/imputation_mechanisms/imputation_ranks_with_competitors_{dim}_{mechanism}.pdf``
plus the rank/distribution tables behind each figure (``..._{dim}_{mechanism}_{cont_ranks,
cat_ranks,metric_distributions}.csv``).

A (dim, mechanism) whose results are incomplete (not 50 scored files per tool and dataset) is
skipped with a message, so the figures never mix complete and partial tools.

    python scripts/generate_mechanism_imputation_figure.py
    python scripts/generate_mechanism_imputation_figure.py --dims 32 --mechanisms mnar
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from pome_evaluation.imputation_analysis import (  # noqa: E402
    _build_metric_distributions,
    _build_rank_tables_from_frames,
)
from pome_evaluation.imputation_plotting import plot_imputation_results  # noqa: E402

RESULTS = PROJECT_ROOT / "data" / "imputation_mechanisms_results.csv"
OUT_DIR = PROJECT_ROOT / "output" / "imputation_mechanisms"
TOOLS = ["POME", "MissForest", "KNN", "AutoComplete", "HI-VAE", "TabImpute", "TabICL"]
# Cohort keys of imputation_analysis (labels "TCGA-LUAD", "HANCOCK", "MIMIC IV").
COHORTS = {"tcga": "TCGA_LUAD", "hancock": "HANCOCK", "mimic": "MIMIC"}
N_FILES = 50  # 5 ratios x 10 runs


def cohort_frames(res: pd.DataFrame, dim: int, mechanism: str):
    """Per-cohort result frames of one (dim, mechanism), or None with the reason if incomplete."""
    sub = res[(res["mechanism"] == mechanism) & res["tool"].isin(TOOLS)
              & (((res["tool"] == "POME") & (res["dim"] == dim)) | (res["tool"] != "POME"))]
    frames, missing = {}, []
    for key, dataset in COHORTS.items():
        frame = sub[sub["dataset"] == dataset]
        counts = frame.groupby("tool").size().reindex(TOOLS, fill_value=0)
        missing += [f"{dataset}/{t}: {n}/{N_FILES}" for t, n in counts.items() if n != N_FILES]
        # Same row order as load_imputation_benchmark_data.
        frames[key] = frame.sort_values(by="tool", ascending=False)
    return (None, missing) if missing else (frames, [])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64], choices=[16, 32, 64])
    p.add_argument("--mechanisms", nargs="+", default=["mcar", "mar", "mnar"],
                   choices=["mcar", "mar", "mnar"])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    res = pd.read_csv(args.results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for dim in args.dims:
        for mech in args.mechanisms:
            frames, missing = cohort_frames(res, dim, mech)
            if frames is None:
                print(f"[skip] dim={dim} {mech}: incomplete results ({'; '.join(missing)})")
                continue
            cont_ranks, cat_ranks = _build_rank_tables_from_frames(frames)
            distributions = _build_metric_distributions(frames)
            stem = args.out_dir / f"imputation_ranks_with_competitors_{dim}_{mech}"
            cont_ranks.to_csv(f"{stem}_cont_ranks.csv", index=False)
            cat_ranks.to_csv(f"{stem}_cat_ranks.csv", index=False)
            distributions.to_csv(f"{stem}_metric_distributions.csv", index=False)
            fig, _ = plot_imputation_results(cont_ranks, cat_ranks, distributions,
                                             output_path=f"{stem}.pdf")
            plt.close(fig)
            written += 1
            print(f"[done] {stem}.pdf")
    print(f"{written} figure(s) written to {args.out_dir}")


if __name__ == "__main__":
    main()
