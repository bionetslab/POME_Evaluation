#!/usr/bin/env python
"""Impute the simulated-missingness files with TabICL (Qu et al.), via ``TabICLUnsupervised``.

TabICL is a pre-trained tabular in-context-learning model. Its package (``tabicl`` 2.2.0,
installed in ``$(ws_find pome_eval)/pylib``) ships an unsupervised wrapper whose
``impute`` fills every incomplete column with a TabICL prediction conditioned on all
other columns. This script runs it on every masked file of the benchmark and writes the
imputed tables next to the other baselines:

    input : data/imputation_data/missforest/{DATASET}_{m}/simulated_data/masked_values_{r}_{run}.tsv
    output: data/imputation_data/tabicl/{DATASET}_{m}/imputed_data/masked_values_{r}_{run}.tsv

for every mechanism ``m`` in mcar/mar/mnar (``scripts/generate_simulated_missingness.py``).
Inputs are the MissForest copies (samples x variables, NaN for every missing entry), as
for HI-VAE and TabImpute; outputs keep their row/column labels.

What ``TabICLUnsupervised`` does (upstream code, package defaults unless stated):
- ``fit(X)`` stores the masked table as context; ``impute(X)`` then imputes that same
  table (transductive, like every other tool in the benchmark).
- Missing cells start at the column median (continuous) or mode (categorical). Then, in
  ``n_iterations=2`` passes over the incomplete columns (fewest missing first), each
  column is predicted from all other columns by a ``TabICLRegressor`` (continuous) or
  ``TabICLClassifier`` (categorical), using the rows where that column is observed as
  in-context training set. Context rows keep their own NaNs in the conditioning columns;
  TabICL mean-imputes those internally.
- ``temperature=1e-8``: continuous values are the median of the predicted distribution,
  categoricals the most probable level.
- 8-member ensemble per prediction (``n_estimators=8``), ``random_state=--seed``.
- Columns with < 5 observed values fall back to the observed mean (upstream rule).
- Categorical variables are given explicitly (the dataset's ``cat`` list), not
  auto-detected. As conditioning features they enter as their integer codes.

Checkpoints: ``tabicl-{classifier,regressor}-v2-20260212.ckpt`` from the Hugging Face repo
``jingang/TabICL``, read from ``--checkpoint-dir`` (default
``$(ws_find pome_eval)/models/tabicl``) because compute nodes cannot download. The only
change to the package is that each of the two shared models is loaded from its own
local file (``_load_shared_model`` would otherwise pass one ``model_path`` to both).

Run from the repo root on a GPU node:

    sbatch container/submit.sh scripts/impute_tabicl.py --datasets hancock luad mimic
    ... --ratios 0.1 --runs 0 --dry-run     # list what would be done
    ... --mechanisms mnar                   # one mechanism only (default: all three)
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMPUTATION_ROOT = PROJECT_ROOT / "data" / "imputation_data"
INPUT_METHOD_DIR = "missforest"          # where the samples x variables inputs live
OUTPUT_METHOD_DIR = "tabicl"
CHECKPOINTS = {"classifier": "tabicl-classifier-v2-20260212.ckpt",
               "regressor": "tabicl-regressor-v2-20260212.ckpt"}

DATASETS = {"hancock": "HANCOCK", "luad": "TCGA_LUAD", "mimic": "MIMIC"}
MECHANISMS = ["mcar", "mar", "mnar"]


def default_checkpoint_dir():
    try:
        ws = subprocess.run(["ws_find", "pome_eval"], capture_output=True, text=True,
                            check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        ws = "/hnvme/workspace/y105dc10-pome_eval"
    return os.path.join(ws, "models", "tabicl")


def make_imputer_class(checkpoint_dir):
    from tabicl import TabICLClassifier, TabICLUnsupervised

    class LocalTabICLUnsupervised(TabICLUnsupervised):
        """``TabICLUnsupervised`` that loads each shared model from its local checkpoint."""

        def _load_shared_model(self, estimator_cls):
            kind = "classifier" if estimator_cls is TabICLClassifier else "regressor"
            est = estimator_cls(**self._estimator_kwargs,
                                model_path=os.path.join(checkpoint_dir, CHECKPOINTS[kind]),
                                checkpoint_version=CHECKPOINTS[kind],
                                allow_auto_download=False)
            est._resolve_device()
            est._load_model()
            est.model_.to(est.device_)
            return est.model_

    return LocalTabICLUnsupervised


def impute_file(imputer_cls, in_path: Path, out_path: Path, cat_vars, opts) -> float:
    import torch

    t0 = time.time()
    df = pd.read_csv(in_path, sep="\t", index_col=0)
    values = df.to_numpy(dtype=np.float32)
    cat_idx = [j for j, c in enumerate(df.columns) if c in cat_vars]

    torch.manual_seed(opts.seed)
    imputer = imputer_cls(n_estimators=opts.n_estimators, categorical_features=cat_idx,
                          random_state=opts.seed, device=opts.device)
    imputer.fit(values)
    out = imputer.impute(values, temperature=opts.temperature,
                         n_iterations=opts.n_iterations).astype(float)

    observed = ~np.isnan(values)
    out[observed] = values[observed]                   # keep observed values exact
    if np.isnan(out).any():
        raise RuntimeError(f"{int(np.isnan(out).sum())} imputed values are NaN")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tsv.tmp")
    pd.DataFrame(out, index=df.index, columns=df.columns).to_csv(tmp, sep="\t")
    os.replace(tmp, out_path)
    if opts.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return time.time() - t0


def _ratio_run(path: Path):
    # masked_values_{ratio}_{run}.tsv
    _, _, ratio, run = path.stem.split("_")
    return float(ratio), int(float(run))


def categorical_variables(label):
    """Variables typed ``cat`` in the ``type`` column of the label's POME-layout inputs."""
    files = sorted((IMPUTATION_ROOT / "pome_based" / label / "simulated_data").glob(
        "masked_values_*.tsv"))
    if not files:
        return None
    types = pd.read_csv(files[0], sep="\t", index_col=0, low_memory=False)["type"]
    return set(types.index[types == "cat"].astype(str))


def collect_tasks(opts):
    tasks = []
    for key in opts.datasets:
        for mech in opts.mechanisms:
            label = f"{DATASETS[key]}_{mech}"
            cat_vars = categorical_variables(label)
            in_dir = IMPUTATION_ROOT / INPUT_METHOD_DIR / label / "simulated_data"
            files = sorted(in_dir.glob("masked_values_*.tsv"))
            if cat_vars is None or not files:
                print(f"[skip] {label}: no inputs")
                continue
            for path in files:
                ratio, run = _ratio_run(path)
                if opts.ratios and ratio not in opts.ratios:
                    continue
                if opts.runs and run not in opts.runs:
                    continue
                out = IMPUTATION_ROOT / OUTPUT_METHOD_DIR / label / "imputed_data" / path.name
                if out.exists() and not opts.overwrite:
                    continue
                tasks.append((path, out, cat_vars))
    return tasks


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--ratios", nargs="+", type=float, help="only these missingness ratios")
    p.add_argument("--runs", nargs="+", type=int, help="only these simulation runs")
    p.add_argument("--mechanisms", nargs="+", choices=MECHANISMS, default=MECHANISMS,
                   help="impute {DATASET}_{mechanism} (default: all three)")
    p.add_argument("--n-estimators", type=int, default=8, help="ensemble size per prediction")
    p.add_argument("--n-iterations", type=int, default=2, help="passes over incomplete columns")
    p.add_argument("--temperature", type=float, default=1e-8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint-dir", default=None,
                   help="directory with the two TabICL checkpoints "
                        "(default: <pome_eval ws>/models/tabicl)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    opts = p.parse_args()
    ckpt_dir = opts.checkpoint_dir or default_checkpoint_dir()

    tasks = collect_tasks(opts)
    print(f"{len(tasks)} file(s) to impute with TabICL on {opts.device} "
          f"(n_estimators={opts.n_estimators}, n_iterations={opts.n_iterations})")
    if opts.dry_run:
        for in_path, out, _ in tasks:
            print(f"  {in_path.relative_to(PROJECT_ROOT)} -> {out.relative_to(PROJECT_ROOT)}")
        return
    if not tasks:
        return
    for name in CHECKPOINTS.values():
        if not os.path.isfile(os.path.join(ckpt_dir, name)):
            raise SystemExit(f"checkpoint not found: {ckpt_dir}/{name} (pass --checkpoint-dir)")

    imputer_cls = make_imputer_class(ckpt_dir)
    for in_path, out, cat_vars in tasks:
        if opts.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        secs = impute_file(imputer_cls, in_path, out, cat_vars, opts)
        peak = (f", peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
                if opts.device.startswith("cuda") else "")
        print(f"[done {secs:6.1f}s{peak}] {out.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
