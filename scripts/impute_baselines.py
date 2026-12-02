#!/usr/bin/env python
"""Impute the simulated-missingness files with the CPU baselines: Mean/Mode, KNN, MissForest, AutoComplete.

Replaces the per-dataset notebooks/scripts under ``data/imputation_data/{knn,missforest,autocomplete}/``
(``ohe_simulated_data.ipynb``, ``impute_knn.ipynb``, ``impute_missforest.ipynb``/``.py``,
``impute_ac.py``/``.sh``, ``rename_ohe.py``, ``remove_imputed_ohe.ipynb``) and
``scripts/postimpute_autocomplete_na.py`` with one script that treats every dataset and every
missingness mechanism the same way. Settings follow the published notebooks:

- **Mean/Mode**: observed mean (continuous) / most frequent level (categorical, ties -> smallest).
- **KNN**: ``sklearn.impute.KNNImputer()`` defaults (k=5, uniform weights, nan-Euclidean on the
  raw values) after one-hot encoding the categoricals with more than two levels.
- **MissForest**: the ``missforest`` package with its defaults, the dataset's categorical
  variables passed as ``categorical`` and columns renamed to their positions while fitting
  (LightGBM cannot take arbitrary names). Deterministic.
- **AutoComplete**: ``fit.py`` of github.com/sriramlab/AutoComplete @ de78189 (the last commit
  that has ``fit.py``; ``$AUTOCOMPLETE_REPO``, default ``~/Projects/AutoComplete.git``) with the
  published arguments ``--batch_size 1024 --epochs 50 --lr 0.1 --device cpu:0`` plus ``--seed``,
  on the same one-hot table (columns renamed to positions; ``ID`` column). ``--quality`` (used
  for HANCOCK only in the published run) is not passed: it simulates extra missingness during
  fitting. Cells AutoComplete leaves NaN are filled with Mean/Mode (as
  ``postimpute_autocomplete_na.py`` did); their number is logged as ``n_fallback``.

Differences from the published notebooks (all bug fixes; they change KNN/AutoComplete
categorical results relative to the published tables):

- One-hot blocks are decoded by position. The notebooks matched columns by substring and read the
  level from the last three characters of the column name, so e.g. ``1p Status`` also took the
  ``11p Status`` columns, ``resection_status`` took the ``resection_status_carcinoma_in_situ``
  columns, and levels >= 10 were read as their last digit.
- Binary categoricals are mapped to the nearest observed level (the scorer rounded them, which is
  the same for 0/1 codes).

Inputs: ``data/imputation_data/missforest/{D}_{m}/simulated_data/*.tsv`` (samples x variables,
NaN), variable types from the graph-layout copies. Outputs:
``data/imputation_data/{meanmode,knn,missforest,autocomplete}/{D}_{m}/imputed_data/*.tsv``
(samples x variables, original labels, no NaN). A per-file log (seconds, AutoComplete fallbacks)
is appended to ``output/imputation_mechanisms/impute_baselines_log.csv``.

Run from the repo root (CPU; files in parallel, each worker pinned to its own cores):

    container/run.sh scripts/impute_baselines.py --jobs 16
    container/run.sh scripts/impute_baselines.py --methods knn --datasets HANCOCK \\
        --mechanisms mar --ratios 0.1 --runs 0 --dry-run
"""
import argparse
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from pome_evaluation import imputation_benchmark as ib  # noqa: E402

METHODS = {"meanmode": "Mean/Mode", "knn": "KNN", "missforest": "MissForest",
           "autocomplete": "AutoComplete"}
LOG_PATH = PROJECT_ROOT / "output" / "imputation_mechanisms" / "impute_baselines_log.csv"
AUTOCOMPLETE_REPO = Path(os.environ.get("AUTOCOMPLETE_REPO",
                                        Path.home() / "Projects" / "AutoComplete.git"))
# Rough relative cost, to start the slow files first.
COST = {"meanmode": 0.01, "knn": 0.2, "missforest": 5, "autocomplete": 1}


# --- imputers: (samples x variables with NaN, categorical vars, cpus, seed) -> (imputed, n_fallback)

def impute_meanmode(df, cat_vars, cpus, seed):
    return ib.mean_mode_fill(df, cat_vars), 0


def impute_knn(df, cat_vars, cpus, seed):
    from sklearn.impute import KNNImputer

    encoded, blocks = ib.one_hot(df, cat_vars)
    # KNNImputer drops all-NaN columns; there are none (every variable has observed values).
    imputed = pd.DataFrame(KNNImputer().fit_transform(encoded), index=encoded.index,
                           columns=encoded.columns)
    return ib.decode(imputed, df, blocks, cat_vars), 0


def impute_missforest(df, cat_vars, cpus, seed):
    from missforest import MissForest

    positions = {col: str(i) for i, col in enumerate(df.columns)}
    imputer = MissForest(categorical=[positions[c] for c in df.columns if c in cat_vars])
    out = imputer.fit_transform(df.rename(columns=positions))
    out = out.rename(columns={v: k for k, v in positions.items()})[df.columns]
    out.index = df.index
    return ib.decode(out.astype(float), df, {}, cat_vars), 0


def impute_autocomplete(df, cat_vars, cpus, seed):
    fit_py = AUTOCOMPLETE_REPO / "fit.py"
    if not fit_py.is_file():
        raise FileNotFoundError(f"{fit_py} not found (set AUTOCOMPLETE_REPO; commit de78189)")
    encoded, blocks = ib.one_hot(df, cat_vars)
    # fit.py z-scores with the stats of its training split (the first 80 % of rows, unshuffled);
    # a column that is constant or empty there becomes 0/0 = NaN and makes the loss NaN from the
    # first epoch on (the model then stays at its initialization). Such columns cannot be learned
    # anyway, so they are left out: a dropped one-hot level never wins the argmax, other dropped
    # variables fall back to Mean/Mode below.
    train = encoded.iloc[: int(len(encoded) * 0.8)]
    learnable = train.std(ddof=0).fillna(0) > 0
    names = {col: f"v{i}" for i, col in enumerate(encoded.columns[learnable])}
    table = encoded.loc[:, learnable].rename(columns=names)
    table.insert(0, "ID", [f"s{i}" for i in range(len(table))])

    workdir = tempfile.mkdtemp(prefix="autocomplete_", dir=os.environ.get("TMPDIR"))
    try:
        # fit.py derives the model path from the data file's directory (so pass it absolute)
        # and appends "_seed{N}" to --output.
        data_csv = Path(workdir) / "data.csv"
        table.to_csv(data_csv, index=False)
        cmd = [sys.executable, str(fit_py), str(data_csv), "--id_name", "ID",
               "--save_model_path", str(Path(workdir) / "model.pth"),
               "--batch_size", "1024", "--epochs", "50", "--lr", "0.1",
               "--save_imputed", "--device", "cpu:0", "--output", "imputed.csv",
               "--seed", str(seed), "--num_torch_threads", str(max(1, len(cpus)))]
        with open(Path(workdir) / "fit.log", "w") as log:
            res = subprocess.run(cmd, cwd=workdir, stdout=log, stderr=subprocess.STDOUT)
        if res.returncode != 0:
            tail = (Path(workdir) / "fit.log").read_text()[-2000:]
            raise RuntimeError(f"AutoComplete fit.py exited with {res.returncode}:\n{tail}")
        imputed = pd.read_csv(Path(workdir) / f"imputed.csv_seed{seed}").set_index("ID")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    imputed = imputed.loc[table["ID"]].rename(columns={v: k for k, v in names.items()})
    imputed.index = df.index
    imputed = imputed.reindex(columns=encoded.columns)   # dropped columns -> NaN
    out = ib.decode(imputed.astype(float), df, blocks, cat_vars)
    n_fallback = int(out.isna().sum().sum())
    return ib.mean_mode_fill(out, cat_vars) if n_fallback else out, n_fallback


IMPUTERS = {"meanmode": impute_meanmode, "knn": impute_knn, "missforest": impute_missforest,
            "autocomplete": impute_autocomplete}


# --- workers ---------------------------------------------------------------------------------------

_CPUS = []


def _init_worker(cpu_queue):
    """Pin the worker to its cores and cap BLAS/OpenMP threads before any imputer is imported."""
    global _CPUS
    _CPUS = cpu_queue.get()
    if _CPUS and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, _CPUS)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(max(1, len(_CPUS)))


def run_task(method, lbl, in_path, out_path, cat_vars, seed):
    t0 = time.time()
    df = ib.read_sample_table(in_path)
    out, n_fallback = IMPUTERS[method](df, cat_vars, _CPUS, seed)
    out = out[df.columns]
    if out.isna().any().any():
        raise RuntimeError(f"{int(out.isna().sum().sum())} values still missing")
    observed = df.notna().to_numpy()
    if not np.array_equal(out.to_numpy()[observed], df.to_numpy()[observed]):
        raise RuntimeError("observed values were changed")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tsv.tmp")
    out.to_csv(tmp, sep="\t")
    os.replace(tmp, out_path)
    ratio, run = ib.parse_name(in_path.name)
    return {"tool": METHODS[method], "label": lbl, "ratio": ratio, "run": run,
            "seconds": round(time.time() - t0, 1), "n_fallback": n_fallback}


def collect_tasks(args):
    tasks = []
    for dataset in args.datasets:
        for mech in args.mechanisms:
            lbl = ib.label(dataset, mech)
            files = ib.simulated_files(lbl, "sample", args.ratios, args.runs)
            if not files:
                print(f"[skip] {lbl}: no inputs (run scripts/generate_simulated_missingness.py)")
                continue
            types = ib.variable_types(lbl)
            cat_vars = set(types.index[types == "cat"])
            for method in args.methods:
                for ratio, run, path in files:
                    out = ib.imputed_path(method, lbl, path.name)
                    if out.exists() and not args.overwrite:
                        continue
                    cost = COST[method] * (6 if dataset == "MIMIC" else 1)
                    tasks.append((cost, method, lbl, path, out, cat_vars, args.seed + run))
    return sorted(tasks, key=lambda t: -t[0])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--datasets", nargs="+", default=list(ib.BASE_DATASETS), choices=ib.BASE_DATASETS)
    p.add_argument("--mechanisms", nargs="+", default=list(ib.MECHANISMS), choices=ib.MECHANISMS)
    p.add_argument("--ratios", nargs="+", type=float, help="only these missingness ratios")
    p.add_argument("--runs", nargs="+", type=int, help="only these simulation runs")
    p.add_argument("--seed", type=int, default=0, help="AutoComplete seed = seed + run")
    p.add_argument("--jobs", type=int, default=1, help="files imputed in parallel")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    tasks = collect_tasks(args)
    print(f"{len(tasks)} file(s) to impute")
    if args.dry_run:
        for _, method, lbl, path, out, _, _ in tasks:
            print(f"  {METHODS[method]:12s} {path.relative_to(PROJECT_ROOT)} -> "
                  f"{out.relative_to(PROJECT_ROOT)}")
        return
    if not tasks:
        return

    available = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") \
        else list(range(os.cpu_count() or 1))
    jobs = max(1, min(args.jobs, len(tasks), len(available)))
    per_job = len(available) // jobs
    ctx = multiprocessing.get_context("spawn")
    cpu_queue = ctx.Manager().Queue()
    for i in range(jobs):
        cpu_queue.put(available[i * per_job:(i + 1) * per_job])
    print(f"{jobs} worker(s) x {per_job} core(s)")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_init_worker,
                             initargs=(cpu_queue,)) as pool:
        futures = {pool.submit(run_task, method, lbl, path, out, cat_vars, seed):
                   (method, path) for _, method, lbl, path, out, cat_vars, seed in tasks}
        for fut in as_completed(futures):
            method, path = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:                     # keep going, report at the end
                failures += 1
                print(f"[FAILED] {METHODS[method]} {path.relative_to(PROJECT_ROOT)}: {exc}",
                      flush=True)
                continue
            pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", header=not LOG_PATH.exists(),
                                       index=False)
            extra = f", {row['n_fallback']} fallback" if row["n_fallback"] else ""
            print(f"[done {row['seconds']:6.1f}s{extra}] {row['tool']} {row['label']} "
                  f"{row['ratio']} run {row['run']}", flush=True)
    if failures:
        sys.exit(f"{failures} of {len(tasks)} file(s) failed")


if __name__ == "__main__":
    main()
