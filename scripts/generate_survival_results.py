#!/usr/bin/env python
"""
Generate survival analysis result tables from HANCOCK dataset.

This script processes multiple HANCOCK sample files, computes k-NN based treatment
recommendations, and writes result CSV files for downstream plotting.

Defaults: the inductive POME embeddings of ``scripts/generate_survival_embeddings.py``
(``data/HANCOCK_survival_embeddings_inductive``) -> ``output/survival_inductive/``. The k-NN
uses all ``dim_*`` columns of each file. The original transductive embeddings can still be
analysed with ``--data-dir data/HANCOCK_survival_embeddings --output-dir output/survival_transductive``.

Outputs (in --output-dir): survival_results.csv, proportions_results.csv,
wilcoxon_results.csv, modality_fractions.csv, suggestions.csv (per evaluated patient and run)
and tie_breaks.csv (which criterion decided the suggestions; --tie-break support only).

Ties in the neighbours' survival fraction are broken by the number of neighbours with the
modality, then by their mean squared Euclidean distance (--tie-break support, default).

Usage: container/run.sh scripts/generate_survival_results.py [--data-dir D] [--output-dir O]
"""
import argparse
import sys
from pathlib import Path

# Add src to path so we can import hancock_survival modules
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pome_evaluation.survival_analysis import (TIE_BREAK_LEVELS, process_multi_file_analysis,
                                              compute_adjuvant_therapy_modality_fractions)
from pome_evaluation.survival_statistics import perform_wilcoxon_tests

DEFAULT_DATA_DIR = 'data/HANCOCK_survival_embeddings_inductive'
DEFAULT_OUTPUT_DIR = 'output/survival_inductive'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                        help='folder with HANCOCK_samples_<dim>_<run>.tsv files')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--n-neighbors', type=int, default=10)
    parser.add_argument('--tie-break', choices=['support', 'index'], default='support',
                        help='ties in the neighbours\' survival fraction: support = more neighbours,\n'
                             'then smaller mean distance (default); index = legacy (first in patient order)')
    parser.add_argument('--year', type=int, default=2019,
                        help='year of diagnosis of the evaluated patients (default: 2019)')
    return parser.parse_args()


def write_decisions(decisions, output_dir):
    """Per-patient suggestions (suggestions.csv) and how often each criterion decided them."""
    import pandas as pd
    dec = pd.DataFrame(decisions)
    dec.to_csv(output_dir / 'suggestions.csv', index=False)
    if dec['tie_level'].notna().any():
        counts = (dec.groupby('embedding_size')['tie_level'].value_counts()
                  .unstack(fill_value=0).reindex(columns=list(TIE_BREAK_LEVELS), fill_value=0))
        counts.loc['all'] = counts.sum()
        counts.to_csv(output_dir / 'tie_breaks.csv')
        print('\nDeciding criterion of the suggestions (evaluated patients x runs):')
        print(counts.to_string())


def main():
    """Main pipeline."""
    args = parse_args()
    data_glob = str(Path(args.data_dir) / 'HANCOCK_samples_*.tsv')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing multi-file analysis ({data_glob}, tie-break {args.tie_break})...")
    decisions = []
    results_df, proportions_df = process_multi_file_analysis(
        data_glob,
        year_filter=args.year,
        n_neighbors=args.n_neighbors,
        tie_break=args.tie_break,
        decisions=decisions,
    )
    write_decisions(decisions, output_dir)

    # Compute modality fractions for the evaluation year
    modality_fractions_df = compute_adjuvant_therapy_modality_fractions(year_filter=args.year)
    modality_fractions_df.to_csv(output_dir / 'modality_fractions.csv', index=False)

    print("\nPerforming statistical tests...")
    wilcoxon_results_df = perform_wilcoxon_tests(results_df)

    print(f"\nSaving results to {output_dir}...")
    results_df.to_csv(output_dir / 'survival_results.csv', index=False)
    proportions_df.to_csv(output_dir / 'proportions_results.csv', index=False)
    wilcoxon_results_df.to_csv(output_dir / 'wilcoxon_results.csv', index=False)

    print("Done!")


if __name__ == '__main__':
    main()
