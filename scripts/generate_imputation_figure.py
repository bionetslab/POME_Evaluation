#!/usr/bin/env python
"""Generate the imputation benchmarking figure (MCAR, all competitors, one embedding size).

Reads ``data/{DATASET}_imputation_z_bins_15{suffix}.csv`` (``scripts/generate_imputation_results.py``)
and writes ``output/imputation_ranks_with_competitors_{dim}{suffix}.pdf`` plus the rank and
distribution tables behind it. The same figure for MCAR/MAR/MNAR side by side comes from
``scripts/generate_mechanism_imputation_figure.py``.
"""
import argparse
from pathlib import Path
import sys

import pandas as pd

# Add src to path so we can import hancock_survival modules
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pome_evaluation.imputation_analysis import build_imputation_figure_data
from pome_evaluation.imputation_plotting import plot_imputation_results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate imputation benchmarking figure for a selected embedding size.")
    parser.add_argument(
        "--dim",
        type=int,
        choices=[16, 32, 64],
        default=32,
        help="Embedding size to plot (default: 32).",
    )
    parser.add_argument(
        "--suffix",
        default="_pome_sage",
        help="Result variant: reads data/{DATASET}_imputation_z_bins_15{suffix}.csv (default "
             "_pome_sage, POME's defaults on the MCAR masks, GraphSAGE layers) and writes "
             "output/imputation_ranks_with_competitors_{dim}{tag}.pdf with tag _pome for the "
             "default, _pome_gat for _pome (former GAT default), else the suffix.",
    )
    return parser.parse_args()


def main() -> None:
    """Build imputation figure data and render the PDF figure."""
    args = parse_args()
    dim = args.dim
    bins = 15
    mode = "z"
    data_dir = "data"

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    sfx = args.suffix
    tag = {"_pome_sage": "_pome", "_pome": "_pome_gat"}.get(sfx, sfx)  # stable figure names
    output_pdf = output_dir / f"imputation_ranks_with_competitors_{dim}{tag}.pdf"
    cont_path = output_dir / f"imputation_cont_ranks_dim_{dim}{tag}.csv"
    cat_path = output_dir / f"imputation_cat_ranks_dim_{dim}{tag}.csv"
    dist_path = output_dir / f"imputation_metric_distributions_dim_{dim}{tag}.csv"

    # Always recomputed from the result tables (cached tables used to go stale silently).
    print(f"Computing imputation figure inputs for dim={dim}...")
    cont_ranks, cat_ranks, metric_distributions = build_imputation_figure_data(
        dim=dim,
        bins=bins,
        mode=mode,
        data_dir=data_dir,
        suffix=sfx,
    )
    cont_ranks.to_csv(cont_path, index=False)
    cat_ranks.to_csv(cat_path, index=False)
    metric_distributions.to_csv(dist_path, index=False)

    print(f"Generating figure and saving to {output_pdf}...")
    plot_imputation_results(
        cont_ranks=cont_ranks,
        cat_ranks=cat_ranks,
        metric_distributions=metric_distributions,
        output_path=str(output_pdf),
    )
    print("Done!")


if __name__ == "__main__":
    main()
