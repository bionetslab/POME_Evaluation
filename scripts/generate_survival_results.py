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
tie_breaks.csv (which criterion decided the suggestions; --tie-break support only) and
subgroup_sizes.csv + subgroup_sizes.tex (patients per AT modality before / in the evaluation year, deaths, and the
POME-consistent / -inconsistent patients as median [min-max] over runs per embedding size).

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
from pome_evaluation.survival_data_processing import load_clinical, add_modality_column

MODALITY_ROWS = ['No therapy', 'Systemic and radiotherapy', 'Only radiotherapy', 'Only systemic therapy']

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
    dec['pome_consistent'] = (dec['actual'] == dec['suggested']).astype(int)
    dec.to_csv(output_dir / 'suggestions.csv', index=False)
    if dec['tie_level'].notna().any():
        counts = (dec.groupby('embedding_size')['tie_level'].value_counts()
                  .unstack(fill_value=0).reindex(columns=list(TIE_BREAK_LEVELS), fill_value=0))
        counts.loc['all'] = counts.sum()
        counts.to_csv(output_dir / 'tie_breaks.csv')
        print('\nDeciding criterion of the suggestions (evaluated patients x runs):')
        print(counts.to_string())


def write_subgroup_sizes(decisions, output_dir, year):
    """Subgroup sizes per AT modality (subgroup_sizes.csv).

    Fixed cohort sizes (patients diagnosed before / in ``year``, deaths in ``year``) and the
    number of POME-consistent / -inconsistent ``year`` patients, as median [min-max] over the
    runs of each embedding size. These are patient counts, not neighbour counts.
    """
    import pandas as pd
    clin = add_modality_column(load_clinical())
    y = clin['year_of_initial_diagnosis']
    mod = clin['adjuvant_therapy_modality']
    dead = clin['survival_status'].ne('living')
    table = pd.DataFrame({
        f'Patients before {year}': mod[y < year].value_counts(),
        f'Query patients from {year}': mod[y == year].value_counts(),
        f'Deaths in {year}': mod[(y == year) & dead].value_counts(),
    }).fillna(0).astype(int)
    table = table.reindex(MODALITY_ROWS)
    table.loc['All'] = table.sum()

    dec = pd.DataFrame(decisions)
    dec['pome_consistent'] = dec['actual'] == dec['suggested']
    files = dec[['embedding_size', 'file']].drop_duplicates()
    for emb, emb_files in files.groupby('embedding_size')['file']:
        for flag, label in ((True, 'consistent'), (False, 'inconsistent')):
            sub = dec[(dec['embedding_size'] == emb) & (dec['pome_consistent'] == flag)]
            counts = (sub.groupby(['file', 'actual']).size().unstack(fill_value=0)
                      .reindex(index=emb_files, columns=MODALITY_ROWS, fill_value=0))
            counts['All'] = counts.sum(axis=1)
            table[f'POME-{label} (d={emb})'] = [
                f"{int(counts[m].median())} [{counts[m].min()}-{counts[m].max()}]"
                if counts[m].median() == int(counts[m].median())
                else f"{counts[m].median():.1f} [{counts[m].min()}-{counts[m].max()}]"
                for m in table.index]
    table.index.name = 'AT modality'
    table.to_csv(output_dir / 'subgroup_sizes.csv')
    (output_dir / 'subgroup_sizes.tex').write_text(subgroup_sizes_latex(table.T, year))
    print('\nSubgroup sizes (patients; POME rows: median [min-max] over runs):')
    print(table.T.to_string())


def subgroup_sizes_latex(table, year=2019):
    """LaTeX table (tabularx/booktabs, manuscript style) of the transposed subgroup table."""
    def cell(v):  # "13 [9-16]" -> "13 [9--16]"
        s = str(v)
        return s.replace('-', '--') if '[' in s else s

    cols = list(table.columns)
    caption = (f'Subgroup sizes of the adjuvant therapy modality recommendation study. Numbers of patients '
               f'diagnosed before {year} (reference patients), of query patients diagnosed in {year}, and of '
               f'deaths among the query patients per adjuvant therapy (AT) modality. POME-consistent '
               f'(-inconsistent): query patients whose received AT modality equals (differs from) the '
               f'POME-based suggestion, given as median [min--max] over the 10 runs per embedding '
               f'dimensionality $d$.')
    lines = [r'\begin{table}[thb]', r'\centering',
             r'\caption[Subgroup sizes of the adjuvant therapy modality recommendation study.]{' + caption + '}',
             r'\begin{tabularx}{\linewidth}{l' + 'X' * len(cols) + '}', r'\toprule',
             ' & '.join(['AT modality'] + [c.replace('&', r'\&') for c in cols]) + r' \\', r'\midrule']
    for i, (name, row) in enumerate(table.iterrows()):
        if i >= 3 and (i - 3) % 2 == 0:  # separate cohort rows and each embedding size
            lines.append(r'\midrule')
        lines.append(' & '.join([name] + [cell(v) for v in row]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabularx}', r'\end{table}', '']
    return '\n'.join(lines)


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
    write_subgroup_sizes(decisions, output_dir, args.year)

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
