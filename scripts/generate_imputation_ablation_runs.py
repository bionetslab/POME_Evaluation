#!/usr/bin/env python
"""POME imputation ablations: impute the simulated-missingness benchmark with modified POME variants.

Four design choices of POME are ablated, each against the unchanged default (variant
``default``), in the Fig. 2 imputation setting (z-discretization, 15 bins, d = 64, 2000 epochs,
the 50 MCAR-masked files per dataset = 5 missingness ratios x 10 masking runs, from
``scripts/generate_simulated_missingness.py``, dataset labels ``{DATASET}_mcar``):

  1. GNN layer type         ``gcn``, ``sage``                (default: single-head GAT)
  2. Sample encodings       ``samp_learn_spectral``          spectral init, trained freely
                            ``samp_fixed_random``            random (Xavier, unit-length) init, fixed
                            ``samp_learn_random``            random init, trained freely
                            (default: spectral init, fixed)
  3. Numeric-bin encodings  ``unshared_bins``                one value row per (variable, bin)
                            (default: 15 bin rows e_b shared by all numeric variables)
  4. Regression-head input  ``reg_embedding``                sample embedding (GNN output)
                            (default: sample encoding, i.e. the pre-GNN input)

These variants modify the former default with GAT layers (``default``). Since POME imputes with
GraphSAGE layers, ablations 2-4 are repeated on the GraphSAGE base as ``sage_{variant}`` (reference
``sage``).

The sample-encoding variants change both imputation paths (the decoder via the GNN and, with the
default head, the regression input itself). The ``*_regemb`` variants cross them with the
embedding-based head, so the effect on numeric imputation through the GNN can be separated from
the effect of feeding the head different features.

The POME options are not part of POME itself: ``patches/pome_imputation_ablations.patch`` adds them
to POME (commit named in the patch), and ``container/prepare_pome_patch.sh pome_imputation_ablations`` builds that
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

Then score (CPU) and analyse:
  for V in ...; do container/run.sh scripts/generate_imputation_results.py --discretization z \\
      --bins 15 --dims 64 --pome-suffix _abl_$V; done
  container/run.sh scripts/analyze_imputation_ablations.py

Every masked file is fitted with make_deterministic(42) (independent of processing order).
Existing imputed files are skipped, so jobs are resumable.
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Variant name -> (ablation group, Embedder options on top of the POME defaults).
VARIANTS = {
    "default": ("reference", {}),
    "gcn": ("layer", {"layer_type": "GCN"}),
    "sage": ("layer", {"layer_type": "SAGE"}),
    "samp_learn_spectral": ("sample_encoding", {"sample_encodings": "learnable"}),
    "samp_fixed_random": ("sample_encoding", {"sample_encoding_init": "random"}),
    "samp_learn_random": ("sample_encoding", {"sample_encodings": "learnable",
                                              "sample_encoding_init": "random"}),
    "unshared_bins": ("bins", {"shared_bins": False}),
    "reg_embedding": ("regressor", {"regressor_inputs": "embedding"}),
    "samp_learn_spectral_regemb": ("sample_encoding", {"sample_encodings": "learnable",
                                                       "regressor_inputs": "embedding"}),
    "samp_fixed_random_regemb": ("sample_encoding", {"sample_encoding_init": "random",
                                                     "regressor_inputs": "embedding"}),
    "samp_learn_random_regemb": ("sample_encoding", {"sample_encodings": "learnable",
                                                     "sample_encoding_init": "random",
                                                     "regressor_inputs": "embedding"}),
}

# Since 2026-12-10 POME imputes with GraphSAGE layers (``layer_type=None`` with enable_imputation).
# The sample-encoding, bin and regressor ablations are therefore repeated on that base as
# ``sage_{variant}``, with ``sage`` as their reference; the variants above keep the former GAT base.
VARIANTS.update({f"sage_{name}": (group, {"layer_type": "SAGE", **kwargs})
                 for name, (group, kwargs) in list(VARIANTS.items())
                 if group not in ("reference", "layer")})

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
