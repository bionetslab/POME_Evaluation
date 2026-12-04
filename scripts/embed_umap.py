"""UMAP baseline sample embeddings of the clustering analysis (scriptable embed_UMAP_combined).

Scriptable port of ``src/pome_evaluation/embed_UMAP_combined.py`` with the same settings:
RobustScaler on the continuous variables, a Euclidean UMAP on them and, except for MIMIC, a
Hamming UMAP on the categorical variables, intersected (``numeric * categorical``);
``n_components`` = embedding size, ``random_state`` = run. MIMIC is numeric-only, as in the
legacy script (its UMAP input table has no categorical columns). Requires the NA-aware umap
fork (``container/run.sh`` puts ``$UMAP_REPO`` first on PYTHONPATH).

Difference to the legacy script: the continuous / categorical columns keep the order of the
input table instead of Python ``set`` order (which depends on PYTHONHASHSEED).

The stored HANCOCK / TCGA-LUAD embeddings (``data/embeddings``) are the published ones; the
MIMIC ones were not kept and are regenerated with this script. MIMIC data are not
redistributed (``.gitignore``), so they stay local.

    container/run.sh scripts/embed_umap.py --datasets MIMIC
      -> data/embeddings/{DATASET}/embeddings/{DATASET}_UMAP_{dim}_{run}.csv
    container/run.sh scripts/embed_umap.py --datasets HANCOCK --dims 16 --runs 1 \
        --out-root <tmp>      # reproduction check against the stored embeddings
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "input_datasets"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "data" / "embeddings"
INPUTS = {   # dataset -> (sample table, categorical-variable list)
    "HANCOCK": ("hancock_wo_targets.csv", "hancock_cat_variables.csv"),
    "MIMIC": ("mimic_aggregated_wo_targets_umap.csv", "mimic_aggregated_cat_variables.csv"),
    "TCGA_LUAD": ("TCGA_LUAD_wo_targets.csv", "TCGA_LUAD_cat_vars.csv"),
}
NUMERIC_ONLY = {"MIMIC"}


def import_na_aware_umap():
    import umap
    import umap.distances as umap_dist
    if not hasattr(umap_dist, "parallel_nan_euclidean"):
        sys.exit(f"{umap.__file__} is stock umap-learn, not the NA-aware fork; "
                 "run through container/run.sh (UMAP_REPO)")
    return umap


def load(dataset):
    table, cat_file = INPUTS[dataset]
    df = pd.read_csv(INPUT_DIR / table, index_col=0)
    cat_set = set(pd.read_csv(INPUT_DIR / cat_file)["cat_var"])
    cat = [c for c in df.columns if c in cat_set]
    cont = [c for c in df.columns if c not in cat_set]
    return df, cont, cat


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--datasets", nargs="+", default=["MIMIC"], choices=list(INPUTS))
    p.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    umap = import_na_aware_umap()

    for dataset in args.datasets:
        df, cont, cat = load(dataset)
        numeric = RobustScaler().fit_transform(df[cont])
        categorical = df[cat].values
        out_dir = args.out_root / dataset / "embeddings"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"{dataset}: {len(df)} samples, {len(cont)} continuous, {len(cat)} categorical"
              f"{' (unused)' if dataset in NUMERIC_ONLY else ''}", flush=True)
        for dim in args.dims:
            for run in range(args.runs):
                path = out_dir / f"{dataset}_UMAP_{dim}_{run}.csv"
                if path.exists() and not args.overwrite:
                    continue
                mapper = umap.UMAP(n_components=dim, random_state=run).fit(
                    numeric.copy(), ensure_all_finite="allow-nan")
                if dataset not in NUMERIC_ONLY:
                    mapper = mapper * umap.UMAP(n_components=dim, metric="hamming",
                                                random_state=run).fit(
                        categorical.copy(), ensure_all_finite="allow-nan")
                emb = mapper.embedding_
                if not np.isfinite(emb).all():
                    sys.exit(f"non-finite UMAP embedding: {dataset} dim {dim} run {run}")
                pd.DataFrame(emb, index=df.index,
                             columns=[f"dim_{i}" for i in range(dim)]).to_csv(path)
                print(f"  [umap] {dataset} dim {dim} run {run} -> {path}", flush=True)


if __name__ == "__main__":
    main()
