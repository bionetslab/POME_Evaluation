#!/usr/bin/env python
"""
Generate survival analysis figure from HANCOCK dataset.

This script processes multiple HANCOCK sample files, computes k-NN based treatment
recommendations, and generates a manuscript-ready figure showing survivor fractions
and statistical test results.

It reuses the result CSVs of ``scripts/generate_survival_results.py`` found in
--output-dir (pass --recompute to rebuild them) and writes
``<output-dir>/survival_analysis.pdf``. Defaults: inductive POME embeddings
(``data/HANCOCK_survival_embeddings_inductive``) -> ``output/survival_inductive/``.

Usage: container/run.sh scripts/generate_survival_figure.py [--data-dir D] [--output-dir O] [--recompute]
"""
import argparse
import sys
from pathlib import Path
import pandas as pd

# Add src to path so we can import hancock_survival modules
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pome_evaluation.survival_analysis import compute_adjuvant_therapy_modality_fractions, process_multi_file_analysis
from pome_evaluation.survival_statistics import perform_wilcoxon_tests
from pome_evaluation.survival_plotting import create_survival_figure

DEFAULT_DATA_DIR = 'data/HANCOCK_survival_embeddings_inductive'
DEFAULT_OUTPUT_DIR = 'output/survival_inductive'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--n-neighbors', type=int, default=10)
    parser.add_argument('--tie-break', choices=['support', 'index'], default='support',
                        help='ties in the neighbours\' survival fraction: support = more neighbours,\n'
                             'then smaller mean distance (default); index = legacy (first in patient order)')
    parser.add_argument('--year', type=int, default=2019)
    parser.add_argument('--recompute', action='store_true',
                        help='ignore existing result CSVs in --output-dir')
    return parser.parse_args()


def main():
    """Main pipeline."""
    args = parse_args()
    data_glob = str(Path(args.data_dir) / 'HANCOCK_samples_*.tsv')
    output_dir = Path(args.output_dir)
    output_pdf = output_dir / 'survival_analysis.pdf'
    output_dir.mkdir(parents=True, exist_ok=True)

    def cached(name):
        return not args.recompute and (output_dir / name).exists()

    # Load output results if they exist to avoid re-computation
    if cached('survival_results.csv') and cached('proportions_results.csv'):
        print(f"Loading existing results from {output_dir}...")
        results_df = pd.read_csv(output_dir / 'survival_results.csv')
        proportions_df = pd.read_csv(output_dir / 'proportions_results.csv')
    else:
        print(f"Processing multi-file analysis ({data_glob})...")
        results_df, proportions_df = process_multi_file_analysis(
            data_glob,
            year_filter=args.year,
            n_neighbors=args.n_neighbors,
            tie_break=args.tie_break,
        )
        results_df.to_csv(output_dir / 'survival_results.csv', index=False)
        proportions_df.to_csv(output_dir / 'proportions_results.csv', index=False)

    # Load existing Wilcoxon results if they exist
    if cached('wilcoxon_results.csv'):
        print("Loading existing Wilcoxon test results...")
        wilcoxon_results_df = pd.read_csv(output_dir / 'wilcoxon_results.csv')
    else:
        print("\nPerforming statistical tests...")
        wilcoxon_results_df = perform_wilcoxon_tests(results_df)
        wilcoxon_results_df.to_csv(output_dir / 'wilcoxon_results.csv', index=False)

    # Load modality fractions if they exist
    if cached('modality_fractions.csv'):
        print("Loading existing modality fractions...")
        modality_fractions_df = pd.read_csv(output_dir / 'modality_fractions.csv')
    else:
        print(f"\nComputing modality fractions for {args.year}...")
        modality_fractions_df = compute_adjuvant_therapy_modality_fractions(year_filter=args.year)
        modality_fractions_df.to_csv(output_dir / 'modality_fractions.csv', index=False)

    print(f"\nGenerating figure and saving to {output_pdf}...")
    fig = create_survival_figure(
        results_df,
        proportions_df,
        wilcoxon_results_df,
        modality_fractions_df,
        output_path=output_pdf
    )

    print("Done!")


if __name__ == '__main__':
    main()
