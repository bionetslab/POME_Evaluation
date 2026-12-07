#!/usr/bin/env python
"""Simulate MCAR, MAR and MNAR missingness for the imputation benchmark.

Extends the original MCAR-only simulation (``src/pome_evaluation/generate_simulated_missingness.ipynb``)
with informative mechanisms (reviewer request). All three mechanisms share one sampler, so they
differ *only* in what the masking probability depends on:

For every masked variable ``j`` with ``n_j`` observed entries, exactly ``ratio * n_j`` of them
(stochastically rounded) are masked, drawn without replacement with probability proportional to
``exp(beta * score_ij)`` (Gumbel top-k). Continuous scores are replaced by rank-based normal scores
(``Phi^-1((rank - 0.5) / n)``) over the observed entries of ``j``, so ``beta`` has the same meaning
for skewed variables (e.g. lab values) as for symmetric ones: one SD higher score multiplies the
masking odds by ``exp(beta)``. Binary scores stay 0/1, so the high-score entries get ``exp(beta)``
times the masking odds.

- ``mcar``: ``score = 0`` -> uniform draw, independent of all values. All variables are masked,
  the drivers included.
- ``mar``:  ``score`` = prediction of ``j`` from the driver variables (linear regression for
  continuous ``j``; for categorical ``j`` the logistic-regression probability of *not* being its
  most frequent level), fitted on the observed entries of ``j``. Depends only on the drivers, which
  are never masked under MAR, so the mechanism is MAR.
- ``mnar``: ``score`` = the entry's own value (continuous ``j``), or the indicator of not being the
  most frequent level (categorical ``j``) -- self-masking. All variables are masked, the drivers
  included.

Direction: under ``mar`` and ``mnar`` a fair coin per variable decides whether the score is used as
is or reversed, i.e. whether high or low values (continuous), resp. the less frequent levels or the
most frequent level (categorical), are masked preferentially. The coin is drawn once per (dataset,
variable) from (--seed, dataset, variable name) and shared by ``mar`` and ``mnar`` and all ratios
and runs, so a variable is masked in the same direction everywhere; ``direction`` in the
diagnostics (+1: high values / less frequent levels, -1: low values / most frequent level).

Drivers (a few well-observed baseline variables per dataset, no outcomes) are the inputs of the MAR
regression. Categorical drivers are one-hot encoded (their integer codes need not be ordinal);
missing driver entries get the column mean.

The unmasked base tables are ``data/imputation_base/{DATASET}.tsv`` (POME graph layout: variables x
samples + ``type`` column, real missing entries = the dataset's NA sentinel; MIMIC gitignored). They
were rebuilt from the originally published MCAR files (``masked_values_0.1_0`` with its ground truth
restored) and verified against a second published file (``masked_values_0.5_0``, both layouts, exact
match); the published files were removed afterwards, these new MCAR masks replace them. So the inputs
have exactly the published preprocessing, layout, sample/variable order and NA sentinel.

Outputs, per dataset ``D`` and mechanism ``m`` (dataset label ``D_m``, e.g. ``HANCOCK_mar``):

- ``data/imputation_groundtruth/D_m/masked_values_{ratio}_{run}.pkl`` -- ``{(sample, var): (value, type)}``
- ``data/imputation_data/pome_based/D_m/simulated_data/masked_values_{ratio}_{run}.0.tsv`` --
  POME graph layout (variables x samples + ``type``; original and simulated NAs = dataset sentinel).
  Also the input layout of KNN/AutoComplete for HANCOCK/TCGA_LUAD.
- ``data/imputation_data/missforest/D_m/simulated_data/masked_values_{ratio}_{run}.0.tsv`` --
  sample layout (samples x variables, NAs empty). Input of missForest, HI-VAE, TabImpute and of
  KNN for MIMIC.
- ``output/simulated_missingness/diagnostics.csv`` -- per (dataset, mechanism, ratio, run, variable):
  ``shift`` (continuous: mean rank-normal score of the masked minus the kept entries, in SD units;
  categorical: total-variation distance between the level distributions of masked and kept entries)
  and ``driver_auc`` (5-fold cross-validated AUC of a logistic regression predicting the mask from
  the drivers -- for a driver variable from the *other* drivers; ~0.5 for MCAR, NaN with fewer than
  5 masked entries). ``shift`` is signed in the raw direction (high values / less frequent levels
  positive), so under MAR/MNAR its sign follows ``direction``.

Every draw is seeded from (dataset, mechanism, ratio, run, --seed), every coin from (dataset,
variable, --seed); nothing depends on
``PYTHONHASHSEED``. Existing output files are kept unless ``--overwrite`` is given (the masks are
deterministic, so diagnostics are always recomputed and match the files on disk).

Run from the project root:

    python scripts/generate_simulated_missingness.py
    python scripts/generate_simulated_missingness.py --datasets HANCOCK --mechanisms mar --dry-run
"""
import argparse
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_ROOT = PROJECT_ROOT / "data" / "imputation_base"
GT_ROOT = PROJECT_ROOT / "data" / "imputation_groundtruth"
IMPUTATION_ROOT = PROJECT_ROOT / "data" / "imputation_data"
DIAGNOSTICS_DIR = PROJECT_ROOT / "output" / "simulated_missingness"

# id: fixed integer for seeding. na: sentinel for missing entries in the POME graph layout (same as
# DATASET_NA_ENCODING in src/pome_evaluation/impute_graph_based.py). sample_index: index name of the
# sample-layout files (as in the published ones). drivers: inputs of the MAR regression;
# never masked under MAR, masked like every other variable under MCAR and MNAR.
DATASETS = {
    "HANCOCK": {
        "id": 0,
        "na": -99999.0,
        "sample_index": None,
        "drivers": ["age_at_initial_diagnosis", "sex", "smoking_status", "pT_stage", "pN_stage"],
    },
    "TCGA_LUAD": {
        "id": 1,
        "na": -99.0,
        "sample_index": "Sample ID",
        "drivers": [
            "Diagnosis Age",
            "Sex",
            "Neoplasm Disease Stage American Joint Committee on Cancer Code",
            "Neoplasm Disease Lymph Node Stage American Joint Committee on Cancer Code",
        ],
    },
    "MIMIC": {
        "id": 2,
        "na": -99.0,
        "sample_index": None,
        # Hemoglobin, platelet count, white blood cells, creatinine, urea nitrogen.
        "drivers": ["51222", "51265", "51301", "50912", "51006"],
    },
}
MECHANISMS = {"mcar": 0, "mar": 1, "mnar": 2}
DRIVERS_MASKED = {"mcar": True, "mar": False, "mnar": True}
COIN_STREAM = 3  # seed component separating the direction coins from the mask draws
DEFAULT_RATIOS = [0.15, 0.3, 0.45, 0.6, 0.75]

# --- base data ---------------------------------------------------------------------------------

def _paths(label: str, ratio: float, run: int):
    name = f"masked_values_{ratio}_{float(run)}.tsv"
    return {
        "gt": GT_ROOT / label / f"masked_values_{ratio}_{run}.pkl",
        "graph": IMPUTATION_ROOT / "pome_based" / label / "simulated_data" / name,
        "sample": IMPUTATION_ROOT / "missforest" / label / "simulated_data" / name,
    }


def load_base(dataset: str):
    """The unmasked base table ``data/imputation_base/{dataset}.tsv``.

    Returns ``(values, types, graph_index_name, sample_index_name)`` where ``values`` is
    samples x variables with ``NaN`` for the originally missing entries.
    """
    path = BASE_ROOT / f"{dataset}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing (MIMIC: licensed, not in git; copy it in)")
    graph = pd.read_csv(path, sep="\t", index_col=0, low_memory=False)
    graph.index = graph.index.astype(str)
    types = graph["type"].astype(str)
    values = graph.drop(columns="type").T.astype(float)
    values = values.mask(values == DATASETS[dataset]["na"])
    return values, types, graph.index.name, DATASETS[dataset]["sample_index"]


# --- mechanisms --------------------------------------------------------------------------------

def driver_matrix(values: pd.DataFrame, types: pd.Series, drivers: list) -> np.ndarray:
    """One-hot categorical / z-scored continuous drivers; missing entries -> column mean."""
    blocks = []
    for d in drivers:
        x = values[d]
        if types[d] == "cat":
            onehot = pd.get_dummies(x, prefix=d, dtype=float)
            onehot.loc[x.isna()] = onehot[x.notna()].mean().to_numpy()
            blocks.append(onehot)
        else:
            blocks.append(((x - x.mean()) / x.std()).fillna(0.0).rename(d))
    return pd.concat(blocks, axis=1).to_numpy()


def _zscore(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)


def _normal_scores(s: np.ndarray) -> np.ndarray:
    """Rank-based normal scores (ties averaged); robust to skewed and heavy-tailed values."""
    if s.std() == 0:
        return np.zeros_like(s)
    return _zscore(norm.ppf((rankdata(s) - 0.5) / len(s)))


def direction_coin(seed: int, dataset_id: int, var: str) -> int:
    """Fair coin per (dataset, variable): +1 = mask high values / less frequent levels
    preferentially, -1 = low values / the most frequent level. Seeded from the variable name
    (crc32), so independent of the column order."""
    rng = np.random.default_rng([seed, dataset_id, COIN_STREAM, zlib.crc32(var.encode())])
    return 1 if rng.random() < 0.5 else -1


def mechanism_score(mechanism: str, x_obs: pd.Series, is_cat: bool, d_obs: np.ndarray,
                    direction: int = 1) -> np.ndarray:
    """Masking score of the observed entries of one variable (0 everywhere -> uniform).

    ``direction`` +1 gives high values (continuous) / the less frequent levels (categorical) the
    high score, -1 low values / the most frequent level.
    """
    zeros = np.zeros(len(x_obs))
    if mechanism == "mcar":
        return zeros
    if is_cat:
        mode = x_obs.value_counts().sort_index().idxmax()  # ties -> smallest level, deterministic
        not_mode = (x_obs != mode).to_numpy(dtype=float)
        if not_mode.min() == not_mode.max():
            return zeros
        if mechanism == "mar":
            p_minority = LogisticRegression(max_iter=1000).fit(d_obs, not_mode).predict_proba(d_obs)[:, 1]
            return direction * _normal_scores(p_minority)
        # Raw 0/1, not z-scored: an entry of the preferred group (less frequent levels for +1, the
        # most frequent level for -1) has exp(beta) times the masking odds of the others. z-scoring
        # would give rare levels a score of sqrt((1-p)/p) and mask almost only them.
        return not_mode if direction > 0 else 1.0 - not_mode
    y = x_obs.to_numpy(dtype=float)
    if mechanism == "mar":
        y = LinearRegression().fit(d_obs, y).predict(d_obs)
    return direction * _normal_scores(y)


def draw_mask(score: np.ndarray, ratio: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Indices of ``ratio * n`` (stochastically rounded) entries, P proportional to exp(beta*score)."""
    expected = ratio * len(score)
    k = int(expected) + int(rng.random() < expected - int(expected))
    keys = beta * score + rng.gumbel(size=len(score))
    return np.argsort(-keys, kind="stable")[:k]


# --- diagnostics -------------------------------------------------------------------------------

def mask_shift(x_obs: pd.Series, masked: np.ndarray, is_cat: bool) -> float:
    if masked.all() or not masked.any():
        return np.nan
    if is_cat:
        p_masked = x_obs[masked].value_counts(normalize=True)
        p_kept = x_obs[~masked].value_counts(normalize=True)
        return 0.5 * p_masked.sub(p_kept, fill_value=0).abs().sum()
    z = _normal_scores(x_obs.to_numpy(dtype=float))
    return z[masked].mean() - z[~masked].mean()


def driver_auc(d_obs: np.ndarray, masked: np.ndarray, seed) -> float:
    """Cross-validated AUC of predicting the mask from the drivers (in-sample AUC overfits)."""
    if min(masked.sum(), (~masked).sum()) < 5:
        return np.nan
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(LogisticRegression(max_iter=1000), d_obs, masked, cv=cv,
                          method="predict_proba")[:, 1]
    return roc_auc_score(masked, p)


# --- main --------------------------------------------------------------------------------------

def write_outputs(paths: dict, values: pd.DataFrame, types: pd.Series, mask: pd.DataFrame,
                  na: float, graph_index_name, sample_index_name):
    gt = {}
    for var in mask.columns[mask.any()]:
        for sample in mask.index[mask[var]]:
            gt[(sample, var)] = (values.at[sample, var], types[var])
    masked = values.mask(mask)

    graph = masked.fillna(na).T
    graph["type"] = types
    graph.index.name = graph_index_name
    sample = masked.copy()
    sample.index.name = sample_index_name

    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(paths["gt"], "wb") as f:
        pickle.dump(gt, f)
    graph.to_csv(paths["graph"], sep="\t")
    sample.to_csv(paths["sample"], sep="\t")
    return len(gt)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--mechanisms", nargs="+", default=list(MECHANISMS), choices=list(MECHANISMS))
    parser.add_argument("--ratios", nargs="+", type=float, default=DEFAULT_RATIOS)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="strength of the dependence on the score (ignored for mcar; default 1)")
    parser.add_argument("--seed", type=int, default=0, help="base seed (default 0)")
    parser.add_argument("--overwrite", action="store_true", help="rewrite existing output files")
    parser.add_argument("--dry-run", action="store_true", help="draw masks, print, write nothing")
    parser.add_argument("--no-diagnostics", action="store_true", help="skip the driver-AUC fits")
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        cfg = DATASETS[dataset]
        if not (BASE_ROOT / f"{dataset}.tsv").exists():
            print(f"[skip] {dataset}: no base table {BASE_ROOT / f'{dataset}.tsv'}")
            continue
        values, types, graph_index_name, sample_index_name = load_base(dataset)
        missing = [d for d in cfg["drivers"] if d not in values.columns]
        if missing:
            raise ValueError(f"{dataset}: drivers not in data: {missing}")
        D = driver_matrix(values, types, cfg["drivers"])
        # Diagnostics of a masked driver: predict its mask from the *other* drivers.
        D_other = {d: driver_matrix(values, types, [o for o in cfg["drivers"] if o != d])
                   for d in cfg["drivers"]}
        directions = {v: direction_coin(args.seed, cfg["id"], v) for v in values.columns}
        n_up = sum(c > 0 for c in directions.values())
        print(f"{dataset}: {values.shape[0]} samples, {values.shape[1]} variables, "
              f"drivers {cfg['drivers']} ({D.shape[1]} regression features); "
              f"direction coins {n_up} x +1, {len(directions) - n_up} x -1")

        for mechanism in args.mechanisms:
            label = f"{dataset}_{mechanism}"
            targets = [v for v in values.columns
                       if DRIVERS_MASKED[mechanism] or v not in cfg["drivers"]]
            # Scores are deterministic per variable; only the draw changes between ratios/runs.
            per_var = {}
            for var in targets:
                obs = values[var].notna().to_numpy()
                if obs.sum() < 2:
                    continue
                x_obs = values[var][obs]
                is_cat = types[var] == "cat"
                d_diag = (D_other[var] if var in cfg["drivers"] else D)[obs]
                per_var[var] = (obs, x_obs, is_cat, d_diag,
                                mechanism_score(mechanism, x_obs, is_cat, D[obs], directions[var]))

            for ratio in args.ratios:
                for run in range(args.runs):
                    rng = np.random.default_rng(
                        [args.seed, cfg["id"], MECHANISMS[mechanism], round(ratio * 10000), run])
                    mask = pd.DataFrame(False, index=values.index, columns=values.columns)
                    for var, (obs, x_obs, is_cat, d_obs, score) in per_var.items():
                        pick = draw_mask(score, ratio, args.beta, rng)
                        masked_obs = np.zeros(len(x_obs), dtype=bool)
                        masked_obs[pick] = True
                        mask.loc[x_obs.index[masked_obs], var] = True
                        rows.append({
                            "dataset": dataset, "mechanism": mechanism, "beta": args.beta,
                            "ratio": ratio, "run": run, "variable": var,
                            "is_driver": var in cfg["drivers"],
                            "direction": 0 if mechanism == "mcar" else directions[var],
                            "type": types[var], "n_obs": len(x_obs), "n_masked": int(masked_obs.sum()),
                            "shift": mask_shift(x_obs, masked_obs, is_cat),
                            "driver_auc": (np.nan if args.no_diagnostics
                                           else driver_auc(d_obs, masked_obs, run)),
                        })

                    paths = _paths(label, ratio, run)
                    if args.dry_run:
                        continue
                    if not args.overwrite and all(p.exists() for p in paths.values()):
                        continue
                    write_outputs(paths, values, types, mask, cfg["na"],
                                  graph_index_name, sample_index_name)
            print(f"  {label}: {len(args.ratios)} ratios x {args.runs} runs "
                  f"{'(dry run, nothing written)' if args.dry_run else 'done'}")

    if not rows:
        return
    diag = pd.DataFrame(rows)
    diag["abs_shift"] = diag["shift"].abs()
    summary = (diag.groupby(["dataset", "mechanism", "ratio"])
               .agg(masked_share=("n_masked", "sum"), n_obs=("n_obs", "sum"),
                    median_abs_shift=("abs_shift", "median"), median_driver_auc=("driver_auc", "median"))
               .reset_index())
    summary["masked_share"] = summary["masked_share"] / summary["n_obs"]
    print("\nMasked share of observed target entries, median |shift| and median driver AUC "
          "(over variables and runs):")
    print(summary.drop(columns="n_obs").round(3).to_string(index=False))
    if not args.dry_run:
        DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
        out = DIAGNOSTICS_DIR / "diagnostics.csv"
        diag = diag.drop(columns="abs_shift")
        if out.exists():
            # Replace only the (dataset, mechanism) cells of this invocation, keep the others.
            old = pd.read_csv(out, dtype={"variable": str})
            keep = ~(old["dataset"].isin(args.datasets) & old["mechanism"].isin(args.mechanisms))
            diag = pd.concat([old[keep], diag], ignore_index=True)
        diag.to_csv(out, index=False)
        print(f"\nDiagnostics -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
