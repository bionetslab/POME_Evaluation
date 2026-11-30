#!/usr/bin/env python
"""Inductive POME embeddings for the HANCOCK adjuvant-therapy recommendation use case.

The use case (``scripts/generate_survival_results.py``) recommends an adjuvant therapy
(AT) modality to each patient diagnosed in the test year (default 2019) from the survival
of their k nearest neighbours among the patients diagnosed *earlier*. This script makes
that a strict inductive setting:

* **train** = patients with ``year_of_initial_diagnosis < test_year`` (725 for 2019).
  An ``Embedder(inductive=True)`` is fit on them with the POME >= 1.7 defaults (epochs
  chosen by CV early stopping on the smoothed held-out link AUC within the 2000-epoch
  budget). Their embeddings are the transductive ones (``get_embeddings()``).
* **test** = patients with ``year_of_initial_diagnosis == test_year`` (38 for 2019),
  embedded with ``transform()`` (one forward pass of the frozen encoder). They never
  influence training. Patients diagnosed after the test year are not used.

POME input is ``data/input_datasets/hancock_wo_targets_graph.tsv`` (79 variables; no
outcome, follow-up or therapy variables), with the hyperparameters of
``generate_inductive_embeddings.py`` (15 z-bins, -99 = missing). Embedding coordinates
are written raw (not standardized), as in the original transductive use case.

Output: ``<output-dir>/HANCOCK_samples_<dim>_<run>.tsv`` -- one row per used patient
(index = graph sample id), columns ``dim_*``, ``split`` (train/test) and the 29
outcome/therapy columns of ``survival_data_processing.load_clinical()``; the file layout is
the one ``survival_analysis.process_multi_file_analysis`` reads. Next to it,
``HANCOCK_samples_<dim>_<run>.json`` records the selected epochs, seed and runtime.

Run seeds are ``seed + run`` (default 42 + run). Run with ``PYTHONHASHSEED=0`` (POME's graph
construction iterates over string sets), e.g.

    sbatch --export=NONE container/submit.sh scripts/generate_survival_embeddings.py --dims 16

(``container/submit_survival_embeddings.sh`` submits one job per embedding size and sets
PYTHONHASHSEED). Existing outputs are skipped unless ``--overwrite``.
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import pandas as pd

from pome_evaluation.survival_data_processing import HANCOCK_GRAPH, load_clinical

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "HANCOCK_survival_embeddings_inductive"
DIMENSIONS = (16, 32, 64)
N_RUNS = 10
NA_ENCODING = -99.0
DEFAULT_BINS = 15
DEFAULT_DISCRETIZATION = "z"
DEFAULT_SEED = 42
DEFAULT_TEST_YEAR = 2019


def split_by_year(graph: pd.DataFrame, years: pd.Series, test_year: int):
    """Graph-format train (< test_year) and test (== test_year) inputs."""
    samples = [c for c in graph.columns if c != "type"]
    sample_years = years.reindex([int(s) for s in samples]).to_numpy()
    if pd.isna(sample_years).any():
        raise ValueError("graph samples without year_of_initial_diagnosis")
    train = [s for s, y in zip(samples, sample_years) if y < test_year]
    test = [s for s, y in zip(samples, sample_years) if y == test_year]
    return graph[train + ["type"]], graph[test + ["type"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dims", nargs="+", type=int, default=list(DIMENSIONS))
    parser.add_argument("--runs", type=int, default=N_RUNS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="base seed; run r uses seed + r (default: 42)")
    parser.add_argument("--test-year", type=int, default=DEFAULT_TEST_YEAR,
                        help="year of diagnosis of the test patients (default: 2019)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="POME inductive budget; early stopping selects the epochs "
                             "within it (default: POME's, 2000)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch
    from pome.gnn_embedding import Embedder, make_deterministic
    import pome
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.environ.get("PYTHONHASHSEED") != "0":
        print("WARNING: PYTHONHASHSEED is not 0 -- fits are not reproducible across processes")

    clinical = load_clinical()
    graph = pd.read_csv(HANCOCK_GRAPH, sep="\t", index_col=0)
    train_df, test_df = split_by_year(graph, clinical["year_of_initial_diagnosis"], args.test_year)
    n_train, n_test = train_df.shape[1] - 1, test_df.shape[1] - 1
    print(f"POME {getattr(pome, '__version__', '?')} from {pome.__file__} | device={device}")
    print(f"test year {args.test_year}: {n_train} train / {n_test} test patients, "
          f"{graph.shape[0]} variables | dims {args.dims} | runs {args.runs}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    warnings.filterwarnings("ignore")
    for dim in args.dims:
        for run in range(args.runs):
            out = args.output_dir / f"HANCOCK_samples_{dim}_{run}.tsv"
            if out.exists() and not args.overwrite:
                print(f"[skip] {out.name}")
                continue
            seed = args.seed + run
            t0 = time.perf_counter()
            make_deterministic(seed)
            embedder = Embedder(embedding_dimension=dim, epochs=args.epochs,
                                bins_per_continuous=DEFAULT_BINS,
                                discretization_type=DEFAULT_DISCRETIZATION,
                                na_encoding=NA_ENCODING, device=device, inductive=True)
            embedder.fit(train_df)
            train_emb, *_ = embedder.get_embeddings()
            test_emb = embedder.transform(test_df)
            emb = pd.concat([train_emb.assign(split="train"), test_emb.assign(split="test")])
            emb.index = emb.index.astype(int)
            emb = emb.join(clinical, how="left").sort_index()
            emb.to_csv(out, sep="\t")
            meta = {"dim": dim, "run": run, "seed": seed, "test_year": args.test_year,
                    "n_train": n_train, "n_test": n_test,
                    "selected_epochs": int(embedder.num_epochs),
                    "budget": args.epochs, "runtime_s": round(time.perf_counter() - t0, 1)}
            out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
            print(f"{out.name}: epochs {meta['selected_epochs']}, {meta['runtime_s']} s")
    print("Done.")


if __name__ == "__main__":
    main()
