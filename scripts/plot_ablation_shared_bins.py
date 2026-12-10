#!/usr/bin/env python
"""Ablation 3: numeric-bin encodings shared across variables (POME) vs one per variable.

Paired comparison with POME on the simulated-missingness benchmark (z-discretization, 15 bins,
d = 64, 2000 epochs; 5 missingness ratios x 10 masking runs per dataset). Stars: paired Wilcoxon
signed-rank test vs POME per ratio (n = 10), BH-corrected within each panel; non-significant
comparisons are not marked (all tests in the _tests.csv). See src/pome_evaluation/ablation_plotting.py.

Inputs:  data/{DATASET}_imputation_z_bins_15_abl_{variant}.csv for variants sage (POME's GraphSAGE default),
         sage_unshared_bins
         (scripts/generate_imputation_ablation_runs.py, then generate_imputation_results.py
         --discretization z --bins 15 --dims 64 --pome-suffix _abl_{variant})
Outputs: output/imputation_ablation_shared_bins.pdf/.png, output/imputation_ablation_shared_bins_tests.csv

Usage:   container/run.sh scripts/plot_ablation_shared_bins.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pome_evaluation.ablation_plotting import load_ablation_results, plot_ablation_figure  # noqa: E402

LABELS = {
    "sage": "shared across numeric variables (POME)",
    "sage_unshared_bins": "separate per numeric variable",
}


def main():
    variants = list(LABELS)
    data = load_ablation_results(variants, data_dir=PROJECT_ROOT / "data")
    output = PROJECT_ROOT / "output" / "imputation_ablation_shared_bins.pdf"
    tests = plot_ablation_figure(data, variants, LABELS, output, legend_title="Numeric-bin encodings",
                                 metrics=("bacc_cat", "nmae_cont"), reference="sage")
    print(tests.to_string(index=False))
    print(f"Wrote {output.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
