"""Shared paths, file discovery and encodings for the missingness-mechanism imputation benchmark.

The benchmark inputs are written by ``scripts/generate_simulated_missingness.py`` for every
dataset ``D`` and mechanism ``m`` under the dataset label ``D_m`` (e.g. ``HANCOCK_mar``):

    data/imputation_groundtruth/D_m/masked_values_{ratio}_{run}.pkl
    data/imputation_data/pome_based/D_m/simulated_data/masked_values_{ratio}_{run}.0.tsv   (graph layout)
    data/imputation_data/missforest/D_m/simulated_data/masked_values_{ratio}_{run}.0.tsv   (sample layout)

Every imputer writes ``data/imputation_data/{tool_dir}/D_m/imputed_data/<same name>.tsv``:
samples x variables with the original labels (POME: its own variables x samples layout under
``imputed_{disc}_{bins}_{dim}{suffix}``).
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GT_ROOT = PROJECT_ROOT / "data" / "imputation_groundtruth"
IMPUTATION_ROOT = PROJECT_ROOT / "data" / "imputation_data"

BASE_DATASETS = ("HANCOCK", "TCGA_LUAD", "MIMIC")
MECHANISMS = ("mcar", "mar", "mnar")
# NA sentinel of the graph (POME) layout per base dataset; the sample layout uses NaN.
NA_ENCODING = {"HANCOCK": -99999.0, "TCGA_LUAD": -99.0, "MIMIC": -99.0}
# CLI keys used by the older per-tool scripts.
DATASET_KEYS = {"hancock": "HANCOCK", "luad": "TCGA_LUAD", "mimic": "MIMIC"}


def label(dataset: str, mechanism: str) -> str:
    return f"{dataset}_{mechanism}"


def base_dataset(lbl: str) -> str:
    """``HANCOCK_mar`` -> ``HANCOCK``; base labels map to themselves."""
    for mech in MECHANISMS:
        if lbl.endswith("_" + mech):
            return lbl[: -len(mech) - 1]
    return lbl


def parse_name(name: str):
    """``masked_values_{ratio}_{run}[.0].{tsv,pkl}`` -> ``(ratio, run)``."""
    stem = name.rsplit(".", 1)[0]
    if stem.endswith(".0"):
        stem = stem[:-2]
    _, _, ratio, run = stem.split("_")
    return float(ratio), int(float(run))


def input_name(ratio: float, run: int) -> str:
    return f"masked_values_{ratio}_{float(run)}.tsv"


def simulated_files(lbl: str, layout: str = "sample", ratios=None, runs=None):
    """Sorted ``[(ratio, run, path)]`` of one label's inputs; layout ``sample`` or ``graph``."""
    tool_dir = "missforest" if layout == "sample" else "pome_based"
    files = []
    for path in sorted((IMPUTATION_ROOT / tool_dir / lbl / "simulated_data").glob("masked_values_*.tsv")):
        ratio, run = parse_name(path.name)
        if ratios and ratio not in ratios:
            continue
        if runs and run not in runs:
            continue
        files.append((ratio, run, path))
    return files


def imputed_path(tool_dir: str, lbl: str, name: str) -> Path:
    return IMPUTATION_ROOT / tool_dir / lbl / "imputed_data" / name


def read_sample_table(path: Path) -> pd.DataFrame:
    """Samples x variables, NaN for missing entries, string column labels."""
    df = pd.read_csv(path, sep="\t", index_col=0, low_memory=False)
    df.columns = df.columns.astype(str)
    return df.astype(float)


def variable_types(lbl: str) -> pd.Series:
    """``{variable: 'cat'|'cont'}`` from the ``type`` column of the label's graph-layout inputs."""
    files = simulated_files(lbl, layout="graph")
    if not files:
        raise FileNotFoundError(f"no graph-layout inputs for {lbl}")
    types = pd.read_csv(files[0][2], sep="\t", index_col=0, usecols=lambda c: True,
                        low_memory=False)["type"]
    types.index = types.index.astype(str)
    return types.astype(str)


# --- one-hot encoding of the non-binary categoricals (KNN, AutoComplete) -------------------------

def one_hot(df: pd.DataFrame, cat_vars):
    """One-hot encode the categoricals with more than two observed levels.

    Returns ``(encoded, blocks)``: ``encoded`` has the continuous and binary columns unchanged,
    followed by one 0/1 column per (variable, level) -- NaN in every column of the block where the
    variable is missing -- and ``blocks`` maps each encoded variable to its ``[(column, level)]``.
    Columns are named by position (``ohe{i}_{k}``), so no variable name is parsed back.
    """
    blocks = {}
    keep = [c for c in df.columns if not (c in cat_vars and df[c].nunique(dropna=True) > 2)]
    parts = [df[keep]]
    for i, var in enumerate(df.columns):
        if var in keep:
            continue
        levels = np.sort(df[var].dropna().unique())
        missing = df[var].isna()
        block = pd.DataFrame({f"ohe{i}_{k}": (df[var] == level).astype(float).mask(missing)
                              for k, level in enumerate(levels)}, index=df.index)
        blocks[var] = list(zip(block.columns, levels))
        parts.append(block)
    return pd.concat(parts, axis=1), blocks


def decode(imputed: pd.DataFrame, original: pd.DataFrame, blocks: dict, cat_vars) -> pd.DataFrame:
    """Back to the original variables: argmax over each one-hot block, other categoricals to the
    nearest observed level, observed entries restored exactly."""
    out = pd.DataFrame(index=original.index, columns=original.columns, dtype=float)
    for var in original.columns:
        if var in blocks:
            cols = [c for c, _ in blocks[var]]
            levels = np.array([lv for _, lv in blocks[var]])
            values = imputed[cols].to_numpy(dtype=float)
            # A block that is entirely NaN (an imputer that failed on it) stays NaN.
            best = np.where(np.isnan(values).all(axis=1), -1,
                            np.nanargmax(np.where(np.isnan(values), -np.inf, values), axis=1))
            out[var] = np.where(best >= 0, levels[np.clip(best, 0, None)], np.nan)
        elif var in cat_vars:
            out[var] = nearest_level(imputed[var].to_numpy(dtype=float), original[var])
        else:
            out[var] = imputed[var].to_numpy(dtype=float)
    observed = original.notna()
    out[observed] = original[observed]
    return out


def nearest_level(values: np.ndarray, observed_column: pd.Series) -> np.ndarray:
    levels = np.sort(observed_column.dropna().unique())
    out = np.full(len(values), np.nan)
    ok = ~np.isnan(values)
    out[ok] = levels[np.abs(values[ok, None] - levels[None, :]).argmin(axis=1)]
    return out


def mean_mode_fill(df: pd.DataFrame, cat_vars, only=None) -> pd.DataFrame:
    """Fill NaNs with the observed mean (continuous) / most frequent level (categorical, ties ->
    smallest level). ``only``: optional boolean frame restricting which cells are filled."""
    out = df.copy()
    for var in df.columns:
        observed = df[var].dropna()
        if observed.empty:
            continue
        if var in cat_vars:
            counts = observed.value_counts()
            fill = float(min(counts[counts == counts.max()].index))
        else:
            fill = float(observed.mean())
        cells = out[var].isna() if only is None else (out[var].isna() & only[var])
        out.loc[cells, var] = fill
    return out


def macro_balanced_accuracy(truth, pred, variables) -> float:
    """Categorical imputation score ``bacc_cat`` of one masked file.

    Balanced accuracy per variable (sklearn: mean recall over the classes present in that
    variable's held-out truth), then the unweighted mean over the variables. Every variable and,
    within it, every class counts equally, so majority classes cannot hide poor recall of rare ones.
    NaN if the file has no categorical entries.
    """
    import warnings

    from sklearn.metrics import balanced_accuracy_score

    if len(truth) == 0:
        return np.nan
    frame = pd.DataFrame({"v": np.asarray(variables), "t": np.asarray(truth, dtype=float),
                          "p": np.asarray(pred, dtype=float)})
    with warnings.catch_warnings():  # predicted classes absent from a variable's truth
        warnings.simplefilter("ignore", UserWarning)
        return float(np.mean([balanced_accuracy_score(g["t"], g["p"]) for _, g in frame.groupby("v")]))
