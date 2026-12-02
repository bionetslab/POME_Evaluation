"""Impute simulated-missingness datasets with POME's graph-based embedder.

For every graph-format ``.tsv`` under ``input_directory`` an
:class:`pome.gnn_embedding.Embedder` is fitted with imputation enabled and the
missing entries (encoded by ``na_encoding``) are filled in via
``impute_all()``. Continuous variables are imputed by POME's regression head (the
only continuous-imputation path in the current implementation): a head trained on
the frozen embeddings predicts the value directly. Categorical variables use the
decoder's nearest-category rule.

Outputs mirror the input file names: ``{name}.tsv`` (imputed matrix) plus a
``{name}.pkl`` sidecar storing the run's hyperparameters and AP score. POME is used with its own
defaults (POME >= 1.4); results go to ``imputed_{disc}_{bins}_{dim}_pome14`` (``--output-suffix``).

Run from the project root with the POME-enabled environment (conda env ``torch``):

    conda run -n torch python src/pome_evaluation/impute_graph_based.py

Inputs are the masks of ``scripts/generate_simulated_missingness.py``:
``pome_based/{DATASET}_{mechanism}/simulated_data`` (``--mechanisms``, default mcar), outputs
``pome_based/{DATASET}_{mechanism}/imputed_{disc}_{bins}_{dim}{suffix}``. Every file is fitted after
``make_deterministic(--seed)``; run with ``PYTHONHASHSEED=0`` (POME fits differ across processes
otherwise), e.g. one GPU job per dataset x mechanism in the main setting:

    sbatch --export=PYTHONHASHSEED=0 container/submit.sh src/pome_evaluation/impute_graph_based.py \
        --datasets HANCOCK --mechanisms mar --discretizations z --bins 15 --dims 32
"""
import argparse
import os
import pickle
from pathlib import Path

import pandas as pd

from pome.gnn_embedding import Embedder, make_deterministic

# --- Configuration -----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
POME_IMPUTATION_ROOT = PROJECT_ROOT / "data" / "imputation_data" / "pome_based"

# Per-dataset non-informative NA encoding used to mask simulated missingness.
DATASET_NA_ENCODING = {
    "HANCOCK": -99999.0,
    "TCGA_LUAD": -99.0,
    "MIMIC": -99.0,
}


def impute_graph_based(input_directory: str,
                       output_directory: str,
                       num_epochs: int,
                       na_encoding: float,
                       informative_nas: list,
                       num_dimensions: int,
                       num_bins: int,
                       discretization_type: str,
                       device: str = "cuda",
                       embedder_kwargs: dict = None,
                       seed: int = None):
    """Impute every simulated-missingness file in ``input_directory``.

    ``embedder_kwargs`` are passed on to the Embedder on top of the settings above (used by
    ``scripts/generate_imputation_ablation_runs.py``); they are also stored in the ``.pkl`` sidecar.
    With ``seed`` set, files are processed in sorted order and every fit is seeded with
    ``make_deterministic(seed)``, so each file's result is independent of which other files were
    processed before it (e.g. when resuming).
    """

    # Iterate over all files in the directory.
    filenames = os.listdir(input_directory)
    for filename in (sorted(filenames) if seed is not None else filenames):
        if not filename.endswith('.tsv'):
            continue

        file_path = os.path.join(input_directory, filename)
        name_without_ext = os.path.splitext(filename)[0]

        imputed_outfile_path = os.path.join(output_directory,
                                            name_without_ext + '.tsv')
        if os.path.exists(imputed_outfile_path):
            continue

        print("Processing: ", file_path, "...")

        # Load graph-format dataframe (rows = variables, cols = samples + type).
        df = pd.read_csv(file_path, sep='\t', index_col=0)
        if seed is not None:
            make_deterministic(seed)

        # Fit the embedder with imputation enabled. Continuous variables are
        # filled in by POME's regression head (the only path in current POME).
        embedder_params = {
            'na_encoding': na_encoding,
            'informative_nas': informative_nas,
            'device': device,
            'epochs': num_epochs,
            'bins_per_continuous': num_bins,
            'discretization_type': discretization_type,
            'enable_imputation': True,
            **(embedder_kwargs or {}),
        }
        embedder = Embedder(**embedder_params,
                            embedding_dimension=num_dimensions)
        embedder.fit(df)
        ap = embedder.return_ap_score()

        # Impute every entry flagged with the non-informative NA encoding.
        imputed_df = embedder.impute_all(na_value=na_encoding)
        imputed_df.to_csv(imputed_outfile_path, sep='\t', index=True)

        # Persist the run's parameters and AP score alongside the imputed file.
        params_record = dict(embedder_params)
        params_record['embedding_dimension'] = num_dimensions
        params_record['ap'] = ap
        params_outfile = os.path.join(output_directory,
                                      f"{name_without_ext}.pkl")
        with open(params_outfile, 'wb') as f:
            pickle.dump(params_record, f)

        del embedder


def main():
    """Run the POME imputation grid, scoped by CLI flags.

    The full grid is ``{z,nonlinear} x {7,11,15} x {16,32,64}`` per dataset and mechanism;
    ``container/submit_imputation_grid.sh`` submits one job per (discretization, bins, dim) cell
    (MCAR), ``container/submit_imputation_mechanisms.sh`` the z / 15 bins cells per dataset x
    mechanism. Existing imputed ``.tsv`` files are skipped, so jobs are resumable.
    """
    parser = argparse.ArgumentParser(
        description="POME graph-based imputation over a (discretization, bins, "
                    "dim) grid; scope one cell per Slurm job with the flags below.")
    parser.add_argument("--discretizations", nargs="+", default=["z", "nonlinear"],
                        choices=["z", "nonlinear"],
                        help="discretization strategies (default: both)")
    parser.add_argument("--bins", nargs="+", type=int, default=[7, 11, 15],
                        help="bin counts per continuous variable (default: 7 11 15)")
    parser.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64],
                        help="POME embedding dimensions (default: 16 32 64)")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NA_ENCODING),
                        choices=list(DATASET_NA_ENCODING),
                        help="datasets to impute (default: all with simulated_data)")
    parser.add_argument("--epochs", type=int, default=2000,
                        help="training epochs per fit (default: 2000)")
    parser.add_argument("--mechanisms", nargs="+", choices=["mcar", "mar", "mnar"],
                        default=["mcar"],
                        help="impute {DATASET}_{mechanism} (scripts/generate_simulated_missingness.py; "
                             "default: mcar)")
    parser.add_argument("--seed", type=int, default=42,
                        help="per-file seed: every file is fitted after make_deterministic(seed), so "
                             "jobs split over datasets/mechanisms/cells reproduce (default: 42)")
    parser.add_argument("--output-suffix", default="_pome14",
                        help="appended to imputed_{disc}_{bins}_{dim} (default: _pome14; "
                             "_pome14_e{N} for the training-epoch comparison)")
    args = parser.parse_args()

    informative_na = []
    print(f"Datasets: {args.datasets} | discretizations: {args.discretizations} "
          f"| bins: {args.bins} | dims: {args.dims} | epochs: {args.epochs}")

    seed = args.seed
    labels = [(d, f"{d}_{m}") for d in args.datasets for m in args.mechanisms]
    for base, dataset in labels:
        na_encoding = DATASET_NA_ENCODING[base]
        input_directory = POME_IMPUTATION_ROOT / dataset / "simulated_data"
        if not input_directory.is_dir():
            print(f"[skip] no simulated_data for {dataset} ({input_directory})")
            continue

        for discretization in args.discretizations:
            for bin_count in args.bins:
                for dim in args.dims:
                    make_deterministic(42)
                    output_directory = (POME_IMPUTATION_ROOT / dataset /
                                        f"imputed_{discretization}_{bin_count}_{dim}"
                                        f"{args.output_suffix}")
                    output_directory.mkdir(parents=True, exist_ok=True)

                    impute_graph_based(
                        str(input_directory),
                        str(output_directory),
                        args.epochs,
                        na_encoding,
                        informative_na,
                        num_dimensions=dim,
                        num_bins=bin_count,
                        discretization_type=discretization,
                        seed=seed,
                    )
        print(f"Finished {dataset} imputation!")


if __name__ == "__main__":
    main()
