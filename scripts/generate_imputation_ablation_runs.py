#!/usr/bin/env python
"""POME imputation ablations: impute the simulated-missingness benchmark with modified POME variants.

Four design choices of POME are ablated in the Fig. 2 imputation setting (z-discretization, 15 bins, d = 64, 2000 epochs,
the 50 MCAR-masked files per dataset = 5 missingness ratios x 10 masking runs, from
``scripts/generate_simulated_missingness.py``, dataset labels ``{DATASET}_mcar``):

  1. GNN layer type         ``gat`` (single-head GAT), ``gcn``, ``sage`` (POME's imputation layer)
  2. Sample encodings       ``sage_samp_learn_spectral``     spectral init, trained freely
                            ``sage_samp_fixed_random``       random (Xavier, unit-length) init, fixed
                            ``sage_samp_learn_random``       random init, trained freely
                            (POME: spectral init, fixed)
  3. Numeric-bin encodings  ``sage_unshared_bins``           one value row per (variable, bin)
                            (POME: 15 bin rows e_b shared by all numeric variables)
  4. Regression-head input  ``sage_reg_embedding``           sample embedding (GNN output)
                            (POME: sample encoding, i.e. the pre-GNN input)

All four ablations compare with ``sage``, i.e. POME's GraphSAGE imputation. The figures are
drawn by ``scripts/plot_ablation_{layer_type,sample_encodings,shared_bins,regressor_input}.py``.

The layer type is a POME option (``layer_type``); the options of ablations 2-4 are not part of POME
itself: ``patches/pome_imputation_ablations.patch`` adds them to POME (commit named in the patch), and ``container/prepare_pome_patch.sh pome_imputation_ablations`` builds that
patched copy in ``build/pome_imputation_ablations`` (gitignored). With default options it gives the
same embeddings and imputations as unpatched POME.

Outputs (per dataset and variant):
  data/imputation_data/pome_based/{DATASET}_mcar/imputed_z_15_64_abl_{variant}/{masked file}.tsv|.pkl

Usage (one GPU job per dataset x variant; PYTHONHASHSEED must be fixed, otherwise the value-node
ordering and hence every fit differ between processes):

  container/prepare_pome_patch.sh pome_imputation_ablations   # once: build/pome_imputation_ablations

  for DS in HANCOCK TCGA_LUAD MIMIC; do
    for V in $(container/run.sh scripts/generate_imputation_ablation_runs.py --list); do
      sbatch --time=03:00:00 --job-name=abl_${V}_${DS} \\
        --export=PYTHONHASHSEED=0,POME_REPO=$PWD/build/pome_imputation_ablations \\
        container/submit.sh scripts/generate_imputation_ablation_runs.py \\
        --datasets $DS --variants $V
    done
  done

Then score (CPU) and plot:
  for V in ...; do container/run.sh scripts/generate_imputation_results.py --discretization z \\
      --bins 15 --dims 64 --pome-suffix _abl_$V; done
  for A in layer_type sample_encodings shared_bins regressor_input; do
    container/run.sh scripts/plot_ablation_$A.py; done

Every masked file is fitted with make_deterministic(42) (independent of processing order).
Existing imputed files are skipped, so jobs are resumable.
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Variant name -> (ablation group, Embedder options on top of the patched POME's defaults, whose
# imputation layer is GraphSAGE). Only the variants shown in the supplement ablation figures.
VARIANTS = {
    "sage": ("reference", {"layer_type": "SAGE"}),    # = POME's imputation default; reference of 1-4
    "gcn": ("layer", {"layer_type": "GCN"}),
    "gat": ("layer", {"layer_type": "GAT"}),          # the imputation layer up to 2026-12-10
}
# Ablations 2-4 change one more option on top of POME's GraphSAGE imputation (``sage_*``).
VARIANTS.update({f"sage_{name}": (group, {"layer_type": "SAGE", **kwargs}) for name, (group, kwargs) in {
    "samp_learn_spectral": ("sample_encoding", {"sample_encodings": "learnable"}),
    "samp_fixed_random": ("sample_encoding", {"sample_encoding_init": "random"}),
    "samp_learn_random": ("sample_encoding", {"sample_encodings": "learnable",
                                              "sample_encoding_init": "random"}),
    "unshared_bins": ("bins", {"shared_bins": False}),
    "reg_embedding": ("regressor", {"regressor_inputs": "embedding"}),
}.items()})

DATASETS = ["HANCOCK", "TCGA_LUAD", "MIMIC"]
DISCRETIZATION, BINS, DIM, EPOCHS = "z", 15, 64, 2000


def output_suffix(variant):
    return f"_abl_{variant}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--list", action="store_true", help="print the variant names and exit")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list:
        print(" ".join(VARIANTS))
        return
    if os.environ.get("PYTHONHASHSEED") in (None, "random"):
        raise SystemExit("Set PYTHONHASHSEED (e.g. sbatch --export=PYTHONHASHSEED=0,...): POME "
                         "fits are not reproducible across processes otherwise.")

    import inspect

    from pome.gnn_embedding import Embedder
    if "regressor_inputs" not in inspect.signature(Embedder).parameters:
        raise SystemExit("The imported POME has no ablation options: build the patched copy with "
                         "container/prepare_pome_patch.sh pome_imputation_ablations and pass POME_REPO=<that copy>.")
    from pome_evaluation.impute_graph_based import (DATASET_NA_ENCODING, POME_IMPUTATION_ROOT,
                                                    impute_graph_based)

    for dataset in args.datasets:
        label = f"{dataset}_mcar"
        input_directory = POME_IMPUTATION_ROOT / label / "simulated_data"
        if not input_directory.is_dir():
            print(f"[skip] no simulated_data for {label}")
            continue
        for variant in args.variants:
            _, kwargs = VARIANTS[variant]
            out = (POME_IMPUTATION_ROOT / label /
                   f"imputed_{DISCRETIZATION}_{BINS}_{DIM}{output_suffix(variant)}")
            print(f"[{dataset}] {variant}: {kwargs} -> {out.relative_to(PROJECT_ROOT)}")
            if args.dry_run:
                continue
            out.mkdir(parents=True, exist_ok=True)
            impute_graph_based(str(input_directory), str(out), args.epochs,
                               DATASET_NA_ENCODING[dataset], [], num_dimensions=DIM,
                               num_bins=BINS, discretization_type=DISCRETIZATION,
                               device=args.device, embedder_kwargs=kwargs, seed=42)


if __name__ == "__main__":
    main()
