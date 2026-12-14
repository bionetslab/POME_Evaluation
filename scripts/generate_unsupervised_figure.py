"""Unsupervised clustering / 2D-visualization figure (manuscript Fig. 3).

Replaces the notebook chain of the published figure (removed; see git history before
2026-12-04), with the same metrics and settings, Leiden seeded for reproducibility, and every
method clustered and scored here from its embeddings. Parameterized by the POME embedding root
(by default the POME embeddings of ``generate_embeddings.py`` under ``data/embeddings_pome``).
The HANCOCK case-study panels of the published figure are not part of this script, nor is
its best-median panel. Layout: a 3 x 4 grid: one column per dataset (letters a-c; rows
Silhouette, Davies-Bouldin and cluster stability, the latter new, not in the published figure)
and a column with the 2D preservation of POME (letter d). Axis labels carry an arrow for the
better direction of the score.

Steps (each cached; rerun with --overwrite to recompute):
  1. Clustering scores. Per dataset x dim (16, 32, 64) x run (0-9): Leiden (RBConfiguration)
     on the kNN graph (k = 5 % of samples, squared Euclidean) of the POME sample embedding;
     Silhouette (squared Euclidean) and Davies-Bouldin (custom, squared Euclidean). As
     published, POME is clustered and scored in squared Euclidean (= cosine; unit-length
     embeddings), all other methods in Euclidean (steps 1b, 1c).
     -> output/unsupervised/{DATASET}_leiden_knn_clustering_scores{tag}.csv
     -> output/unsupervised/{DATASET}_leiden_knn_labels{tag}.csv
  1b. Competitor scores (independent of the POME tag). Embeddings of the same sizes and runs
     from data/embeddings_competitors/{DATASET}/embeddings/{DATASET}_{METHOD}_{dim}_{run}.tsv:
     HIVAE (scripts/embed_hivae.py), SAINT (SAINT's own missing-value masking,
     scripts/embed_saint.py) and TABICLAE = TabICL imputation + autoencoder
     (scripts/impute_full_tabicl.py, scripts/embed_autoencoder.py). Scored like UMAP: Leiden
     (RBConfiguration, seed 0) on the Euclidean kNN graph (k = 5 % of samples), Euclidean
     Silhouette, sklearn Davies-Bouldin. A method is skipped while any of its embeddings is
     missing.
     -> output/unsupervised/{DATASET}_leiden_knn_clustering_scores_competitors.csv
     -> output/unsupervised/{DATASET}_leiden_knn_labels_competitors.csv
  1c. UMAP scores, clustered and scored like the competitors (step 1b) on the UMAP embeddings
     data/embeddings/{DATASET}/embeddings/{DATASET}_UMAP_{dim}_{run}.csv
     (src/pome_evaluation/embed_UMAP_combined.py, scripts/embed_umap.py). Those of MIMIC are
     not in this repo (MIMIC data are not redistributed); regenerate them with
     scripts/embed_umap.py --datasets MIMIC. Skipped while any embedding is missing.
     -> output/unsupervised/{DATASET}_leiden_knn_clustering_scores_umap.csv
     -> output/unsupervised/{DATASET}_leiden_knn_labels_umap.csv
  1d. Cluster stability. Per dataset x dim x method, from the Leiden labels of the 10 runs
     (steps 1-1c): for every pair of samples (i, j) the co-clustering fraction p_ij = share of
     runs in which i and j are in the same cluster, and its binary entropy
     H_ij = -p log2 p - (1 - p) log2(1 - p) (0 bits: the pair is always or never together;
     1 bit: together in half the runs). All runs use the same Leiden seed (LEIDEN_SEED), so
     they differ only in the embedding (training run). Per sample: the mean of H_ij over all other samples j (plotted, one box
     point per sample); the mean over all pairs is printed.
     -> output/unsupervised/{DATASET}_cluster_stability{tag}.csv
  2. 2D projections (PCA, UMAP, t-SNE of the standardized embedding; random_state 42).
     -> {embeddings-root}/{DATASET}/visualization/{DATASET}_samples_{dim}_{run}.tsv
  3. Distance preservation: mean Jaccard overlap of each sample's K nearest neighbours
     (K = 10, 30, 50) in the embedding vs. the projection; cluster preservation: Silhouette /
     Davies-Bouldin of the step-1 Leiden labels computed in the 2D projection.
     -> output/unsupervised/visualization_{distance,cluster}_preservation_results{tag}.csv
  4. Figure -> output/unsupervised/unsupervised_clustering{tag}.pdf

Difference to the legacy code: Leiden is seeded (one fixed seed, 0, for all runs) so that the
scores are reproducible and the cluster stability reflects the embedding, not the seed; and step 3 reuses the step-1 labels instead of re-running unseeded Leiden.

CPU:  container/run.sh scripts/generate_unsupervised_figure.py
      (= --embeddings-root data/embeddings_pome --tag _pome)
"""

import argparse
import sys
import warnings
from pathlib import Path

import igraph as ig
import leidenalg as la
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms as transforms  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import davies_bouldin_score, silhouette_score  # noqa: E402
from sklearn.neighbors import kneighbors_graph  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from pome_evaluation.clustering_metrics import (  # noqa: E402
    davies_bouldin_score_custom)
from pome_evaluation.tabular_inputs import embedding_path  # noqa: E402

DEFAULT_EMB_ROOT = PROJECT_ROOT / "data" / "embeddings_pome"
UMAP_EMB_ROOT = PROJECT_ROOT / "data" / "embeddings"
OUT_DIR = PROJECT_ROOT / "output" / "unsupervised"
DATASETS = ["HANCOCK", "MIMIC", "TCGA_LUAD"]
DISPLAY = {"HANCOCK": "HANCOCK", "MIMIC": "MIMIC-IV", "TCGA_LUAD": "TCGA-LUAD"}
DIMS = [16, 32, 64]
N_RUNS = 10
LEIDEN_SEED = 0   # one seed for all runs, so runs differ in the embedding, not the seed
K_LIST = [10, 30, 50]
PROJECTIONS = ["UMAP", "PCA", "tSNE"]
# file label of a competitor embedding -> name in the figure
COMPETITORS = {"HIVAE": "HI-VAE", "SAINT": "SAINT", "TABICLAE": "TabICL-imputation+AE"}
DISPLAY_METHOD = {"POME": "POME", "UMAP": "UMAP", **COMPETITORS}
DEFAULT_METHODS = ["POME", "UMAP", "HI-VAE", "SAINT", "TabICL-imputation+AE"]


# --- 1. clustering ------------------------------------------------------------

def leiden_labels(X, seed, metric="sqeuclidean"):
    n_neighbors = int(0.05 * len(X))
    adj = kneighbors_graph(X, n_neighbors=n_neighbors, mode="connectivity",
                           include_self=False, metric=metric)
    src, dst = adj.nonzero()
    graph = ig.Graph(n=adj.shape[0], edges=list(zip(src, dst)), directed=False)
    part = la.find_partition(graph, la.RBConfigurationVertexPartition, seed=seed)
    return np.array(part.membership)


def sample_path(root, dataset, dim, run):
    return root / dataset / "embeddings" / f"{dataset}_samples_{dim}_{run}.tsv"


def load_embedding(root, dataset, dim, run):
    df = pd.read_csv(sample_path(root, dataset, dim, run), sep="\t", index_col=0)
    df.index = df.index.astype(str)
    return df


def clustering_scores(root, dataset, tag, overwrite):
    out = OUT_DIR / f"{dataset}_leiden_knn_clustering_scores{tag}.csv"
    labels_out = OUT_DIR / f"{dataset}_leiden_knn_labels{tag}.csv"
    if out.exists() and labels_out.exists() and not overwrite:
        return
    rows, labels = [], []
    for dim in DIMS:
        for run in range(N_RUNS):
            emb = load_embedding(root, dataset, dim, run)
            X = emb.to_numpy()
            lab = leiden_labels(X, seed=LEIDEN_SEED)
            rows.append(dict(run=run, k=len(np.unique(lab)),
                             silhouette=silhouette_score(X, lab, metric="sqeuclidean"),
                             db_custom=davies_bouldin_score_custom(X, lab, metric="sqeuclidean"),
                             method="POME_KNN_Leiden", dim=dim))
            labels.append(pd.DataFrame(dict(sample=emb.index, dim=dim, run=run, label=lab)))
            print(f"  [cluster] {dataset} dim {dim} run {run}: k={rows[-1]['k']} "
                  f"sil={rows[-1]['silhouette']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.concat(labels, ignore_index=True).to_csv(labels_out, index=False)


def competitor_scores(dataset, overwrite):
    out = OUT_DIR / f"{dataset}_leiden_knn_clustering_scores_competitors.csv"
    labels_out = OUT_DIR / f"{dataset}_leiden_knn_labels_competitors.csv"
    cached = out.exists() and labels_out.exists() and not overwrite
    old = pd.read_csv(out) if cached else None
    old_labels = pd.read_csv(labels_out, dtype={"sample": str}) if cached else None
    known = [f"{m}_KNN_Leiden" for m in COMPETITORS]
    if old is not None:
        old = old[old["method"].isin(known)]
        old_labels = old_labels[old_labels["method"].isin(known)]
    frames = [] if old is None else [old]
    label_frames = [] if old_labels is None else [old_labels]
    changed = False
    for method in COMPETITORS:
        tag = f"{method}_KNN_Leiden"
        paths = {(dim, run): Path(embedding_path(dataset, method, dim, run))
                 for dim in DIMS for run in range(N_RUNS)}
        if (old is not None and (old["method"] == tag).sum() == len(paths)
                and old_labels.loc[old_labels["method"] == tag, ["dim", "run"]]
                .drop_duplicates().shape[0] == len(paths)):
            continue
        missing = [p for p in paths.values() if not p.exists()]
        if missing:
            print(f"  [skip] {dataset} {method}: {len(missing)} of {len(paths)} embeddings missing")
            continue
        frames = [f[f["method"] != tag] for f in frames]
        label_frames = [f[f["method"] != tag] for f in label_frames]
        rows = []
        for (dim, run), path in paths.items():
            emb = pd.read_csv(path, sep="\t", index_col=0)
            X = emb.to_numpy()
            lab = leiden_labels(X, seed=LEIDEN_SEED, metric="euclidean")
            rows.append(dict(run=run, k=len(np.unique(lab)),
                             silhouette=silhouette_score(X, lab),
                             davies_bouldin=davies_bouldin_score(X, lab),
                             method=tag, dim=dim))
            label_frames.append(pd.DataFrame(dict(sample=emb.index.astype(str), dim=dim,
                                                  run=run, label=lab, method=tag)))
            print(f"  [cluster] {dataset} {method} dim {dim} run {run}: k={rows[-1]['k']} "
                  f"sil={rows[-1]['silhouette']:.3f}", flush=True)
        frames.append(pd.DataFrame(rows))
        changed = True
    if changed:
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        pd.concat(label_frames, ignore_index=True).to_csv(labels_out, index=False)


def umap_scores(dataset, overwrite):
    out = OUT_DIR / f"{dataset}_leiden_knn_clustering_scores_umap.csv"
    labels_out = OUT_DIR / f"{dataset}_leiden_knn_labels_umap.csv"
    if out.exists() and labels_out.exists() and not overwrite:
        return
    paths = {(dim, run): UMAP_EMB_ROOT / dataset / "embeddings" / f"{dataset}_UMAP_{dim}_{run}.csv"
             for dim in DIMS for run in range(N_RUNS)}
    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        print(f"  [skip] {dataset} UMAP: {len(missing)} of {len(paths)} embeddings missing "
              f"(scripts/embed_umap.py)")
        return
    rows, frames = [], []
    for (dim, run), path in paths.items():
        emb = pd.read_csv(path, index_col=0)
        X = emb.to_numpy()
        lab = leiden_labels(X, seed=LEIDEN_SEED, metric="euclidean")
        rows.append(dict(run=run, k=len(np.unique(lab)), silhouette=silhouette_score(X, lab),
                         davies_bouldin=davies_bouldin_score(X, lab),
                         method="UMAP_KNN_Leiden", dim=dim))
        frames.append(pd.DataFrame(dict(sample=emb.index.astype(str), dim=dim, run=run,
                                        label=lab, method="UMAP_KNN_Leiden")))
        print(f"  [cluster] {dataset} UMAP dim {dim} run {run}: k={rows[-1]['k']} "
              f"sil={rows[-1]['silhouette']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.concat(frames, ignore_index=True).to_csv(labels_out, index=False)


def binary_entropy(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return np.nan_to_num(h)          # p = 0 or 1 -> 0 bits


def coclustering_entropy(labels):
    """labels: samples x runs. Per-sample mean binary entropy of the co-clustering fractions
    over all other samples, and the mean over all pairs."""
    n, runs = labels.shape
    together = np.zeros((n, n), dtype=np.int32)
    for r in range(runs):
        together += labels[:, r][:, None] == labels[:, r][None, :]
    h = binary_entropy(together / runs)                       # diagonal: p = 1 -> 0 bits
    per_sample = h.sum(axis=1) / (n - 1)
    return per_sample, float(per_sample.mean())


def cluster_stability(dataset, tag, overwrite):
    out = OUT_DIR / f"{dataset}_cluster_stability{tag}.csv"
    sources = [OUT_DIR / f"{dataset}_leiden_knn_labels{tag}.csv",
               OUT_DIR / f"{dataset}_leiden_knn_labels_competitors.csv",
               OUT_DIR / f"{dataset}_leiden_knn_labels_umap.csv"]
    # cached unless a label file is newer (e.g. a competitor was added)
    if (out.exists() and not overwrite and all(
            src.stat().st_mtime <= out.stat().st_mtime for src in sources if src.exists())):
        return
    frames = []
    for path in sources:
        if path.exists():
            df = pd.read_csv(path, dtype={"sample": str})
            if "method" not in df:
                df["method"] = "POME_KNN_Leiden"
            frames.append(df)
    labels = pd.concat(frames, ignore_index=True)
    rows = []
    for (method, dim), df in labels.groupby(["method", "dim"]):
        wide = df.pivot(index="sample", columns="run", values="label")
        if wide.shape[1] != N_RUNS or wide.isna().any().any():
            print(f"  [skip] {dataset} {method} dim {dim}: incomplete labels")
            continue
        per_sample, mean = coclustering_entropy(wide.to_numpy())
        rows.append(pd.DataFrame(dict(sample=wide.index, dim=dim, method=method,
                                      entropy=per_sample)))
        print(f"  [stability] {dataset} {method} dim {dim}: mean pair entropy {mean:.3f} bits",
              flush=True)
    pd.concat(rows, ignore_index=True).to_csv(out, index=False, float_format="%.6g")


# --- 2. projections -------------------------------------------------------------

def project(root, dataset, overwrite):
    import umap.umap_ as umap
    vis_dir = root / dataset / "visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for dim in DIMS:
        for run in range(N_RUNS):
            path = vis_dir / f"{dataset}_samples_{dim}_{run}.tsv"
            if path.exists() and not overwrite:
                continue
            emb = load_embedding(root, dataset, dim, run)
            X = StandardScaler().fit_transform(emb.to_numpy())
            parts = {
                "PCA": PCA(n_components=2, random_state=42).fit_transform(X),
                "UMAP": umap.UMAP(n_components=2, metric="euclidean",
                                  random_state=42).fit_transform(X),
                "tSNE": TSNE(n_components=2, init="pca", random_state=42).fit_transform(X),
            }
            df = pd.concat([pd.DataFrame(v, index=emb.index, columns=[f"{k}_1", f"{k}_2"])
                            for k, v in parts.items()], axis=1)
            df.to_csv(path, sep="\t")
            print(f"  [project] {dataset} dim {dim} run {run}", flush=True)


# --- 3. preservation ------------------------------------------------------------

def knn_order(X):
    return np.argsort(cdist(X, X, metric="sqeuclidean"), axis=1)


def jaccard(order_a, order_b, k):
    a, b = order_a[:, 1:k + 1], order_b[:, 1:k + 1]
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)]))


def preservation(root, tag, overwrite, datasets=DATASETS):
    dist_out = OUT_DIR / f"visualization_distance_preservation_results{tag}.csv"
    clust_out = OUT_DIR / f"visualization_cluster_preservation_results{tag}.csv"
    if dist_out.exists() and clust_out.exists() and not overwrite:
        return
    dist_rows, clust_rows = [], []
    for dataset in datasets:
        labels = pd.read_csv(OUT_DIR / f"{dataset}_leiden_knn_labels{tag}.csv",
                             dtype={"sample": str})
        for dim in DIMS:
            for run in range(N_RUNS):
                emb = load_embedding(root, dataset, dim, run)
                vis = pd.read_csv(root / dataset / "visualization" /
                                  f"{dataset}_samples_{dim}_{run}.tsv", sep="\t", index_col=0)
                vis.index = vis.index.astype(str)
                vis = vis.loc[emb.index]
                lab = labels[(labels["dim"] == dim) & (labels["run"] == run)]
                lab = lab.set_index("sample").loc[emb.index, "label"].to_numpy()
                emb_order = knn_order(emb.to_numpy())
                for method in PROJECTIONS:
                    P = vis[[f"{method}_1", f"{method}_2"]].to_numpy()
                    p_order = knn_order(P)
                    for k in K_LIST:
                        dist_rows.append(dict(run=run, dim=dim, method=method, K=k,
                                              jaccard_index=jaccard(emb_order, p_order, k),
                                              dataset=dataset))
                    clust_rows.append(dict(run=run, dim=dim, method=method,
                                           silhouette=silhouette_score(P, lab),
                                           davies_bouldin=davies_bouldin_score_custom(P, lab),
                                           dataset=dataset))
                print(f"  [preserve] {dataset} dim {dim} run {run}", flush=True)
    pd.DataFrame(dist_rows).to_csv(dist_out, index=False)
    pd.DataFrame(clust_rows).to_csv(clust_out, index=False)


# --- 4. figure --------------------------------------------------------------------

def load_scores(tag, methods):
    frames = []
    for dataset in DATASETS:
        df = pd.read_csv(OUT_DIR / f"{dataset}_leiden_knn_clustering_scores{tag}.csv")
        for extra in ("_umap", "_competitors"):
            path = OUT_DIR / f"{dataset}_leiden_knn_clustering_scores{extra}.csv"
            if path.exists():
                df = pd.concat([df, pd.read_csv(path)], ignore_index=True)
        df["Dataset"] = DISPLAY[dataset]
        frames.append(df)
    scores = pd.concat(frames, ignore_index=True)
    scores["Method"] = scores["method"].str.split("_").str[0].map(DISPLAY_METHOD)
    # POME: custom (squared-Euclidean) DB index; others: sklearn DB index.
    scores["db_final"] = np.where(scores["Method"] == "POME", scores["db_custom"],
                                  scores["davies_bouldin"])
    absent = [m for m in methods if m not in set(scores["Method"])]
    if absent:
        raise SystemExit(f"no scores for {absent}; compute them first (steps 1b, 1c)")
    return scores[scores["Method"].isin(methods)]


def preservation_frames(tag):
    dist = pd.read_csv(OUT_DIR / f"visualization_distance_preservation_results{tag}.csv")
    clust = pd.read_csv(OUT_DIR / f"visualization_cluster_preservation_results{tag}.csv")
    dist = dist[dist["K"] == 10]
    mean_dist = dist.groupby(["dataset", "method", "run"], as_index=False)["jaccard_index"].mean()
    sil = clust.groupby(["dataset", "method", "run"], as_index=False)["silhouette"].mean()
    db = clust.groupby(["dataset", "run", "method"], as_index=False)["davies_bouldin"].mean()
    names = {"TCGA_LUAD": "TCGA-LUAD", "MIMIC": "MIMIC-IV"}
    return [f.replace(names) for f in (mean_dist, sil, db)]


def ylim_covering(ax, lo, hi, values):
    values = np.asarray(values, dtype=float)
    pad = 0.05 * (hi - lo)
    ax.set_ylim(min(lo, np.nanmin(values) - pad), max(hi, np.nanmax(values) + pad))
    if np.nanmin(values) < lo or np.nanmax(values) > hi:     # fixed ticks would not cover it
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))


def load_stability(tag, methods):
    frames = []
    for dataset in DATASETS:
        df = pd.read_csv(OUT_DIR / f"{dataset}_cluster_stability{tag}.csv")
        df["Dataset"] = DISPLAY[dataset]
        frames.append(df)
    stab = pd.concat(frames, ignore_index=True)
    stab["Method"] = stab["method"].str.split("_").str[0].map(DISPLAY_METHOD)
    return stab[stab["Method"].isin(methods)]


def plot(tag, out_path, methods):
    order = list(methods)
    scores = load_scores(tag, order)
    stability = load_stability(tag, order)
    mean_dist, sil, db = preservation_frames(tag)
    datasets = ["HANCOCK", "MIMIC-IV", "TCGA-LUAD"]

    # columns: one per dataset (a-c) and the 2D preservation of POME (d); rows of the
    # dataset columns: Silhouette, Davies-Bouldin, cluster stability. Only the top panel of
    # each column carries the column's letter.
    mosaic = [["sil0", "sil1", "sil2", "dist"],
              ["db0", "db1", "db2", "csil"],
              ["ent0", "ent1", "ent2", "cdb"]]
    fig, axes = plt.subplot_mosaic(mosaic, figsize=(17.5, 14), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.2)      # room between x labels and the titles below
    label_fs, title_fs, tick_fs, legend_fs, legend_title_fs = 19, 19, 15, 15, 17
    offset = transforms.ScaledTranslation(-36 / 72, 27 / 72, fig.dpi_scale_trans)
    set2 = sns.color_palette("Set2")
    # unfilled boxes: edges, whiskers and median in the group colour, so that boxes of
    # nearly constant scores (small run-to-run variance) still show their colour
    box_kw = dict(fill=False, linewidth=1.6)
    # better direction of each score, appended to its axis label
    up, down = " \u2191", " \u2193"

    def color_patches(names, palette):
        return ([matplotlib.patches.Patch(facecolor=palette[i], edgecolor="none")
                 for i in range(len(names))], list(names))

    def letter(key, text):
        axes[key].text(0.0, 1.0, text, transform=axes[key].transAxes + offset,
                       fontsize=label_fs, fontweight="bold")

    def style(ax, xlabel, ylabel, title):
        ax.set_xlabel(xlabel, fontsize=label_fs)
        ax.set_ylabel(ylabel, fontsize=label_fs)
        ax.tick_params(axis="both", labelsize=tick_fs)
        ax.set_title(title, fontsize=title_fs)

    stab_max = stability["entropy"].max()
    for i, ds in enumerate(datasets):
        data = scores[scores["Dataset"] == ds]
        ax = axes[f"sil{i}"]
        sns.boxplot(data=data, x="dim", y="silhouette", hue="Method", hue_order=order,
                    ax=ax, dodge=True, gap=.2, legend=False, palette=set2, **box_kw)
        style(ax, "Embedding size", "Silhouette score" + up, ds)
        ax.set_yticks([0.15, 0.3, 0.45, 0.6])
        ylim_covering(ax, 0.1, 0.65, data["silhouette"])
        letter(f"sil{i}", "abc"[i])

        ax = axes[f"db{i}"]
        sns.boxplot(data=data, x="dim", y="db_final", hue="Method", hue_order=order,
                    ax=ax, legend=False, palette=set2, **box_kw)
        style(ax, "Embedding size", "Davies-Bouldin index" + down, ds)
        ax.set_yticks([0.5, 1.3, 2.1, 2.9])
        ylim_covering(ax, 0.25, 3.1, data["db_final"])

        # one point per sample: its mean co-clustering entropy over all other samples
        ax = axes[f"ent{i}"]
        sns.boxplot(data=stability[stability["Dataset"] == ds], x="dim", y="entropy",
                    hue="Method", hue_order=order, ax=ax, legend=False, palette=set2,
                    showfliers=False, **box_kw)
        style(ax, "Embedding size", "Co-clustering entropy" + down, ds)
        ax.set_ylim(0, 1.05 * stab_max)

    # 2D preservation (POME only): the score is on the x axis, so its arrow is there
    husl = sns.color_palette("husl", 3)
    sns.boxplot(data=mean_dist, x="jaccard_index", y="dataset", hue="method",
                hue_order=PROJECTIONS, order=datasets, ax=axes["dist"], legend=False,
                palette=husl, **box_kw)
    style(axes["dist"], "Mean Jaccard index" + up, "", "Distance preservation")
    letter("dist", "d")
    sns.boxplot(data=sil, x="silhouette", y="dataset", hue="method", hue_order=PROJECTIONS,
                order=datasets, ax=axes["csil"], legend=False, palette=husl, showfliers=False,
                **box_kw)
    style(axes["csil"], "Silhouette score" + up, "", "Cluster preservation")
    sns.boxplot(data=db, x="davies_bouldin", y="dataset", hue="method", hue_order=PROJECTIONS,
                order=datasets, ax=axes["cdb"], legend=False, palette=husl, showfliers=False,
                **box_kw)
    style(axes["cdb"], "Davies-Bouldin index" + down, "", "Cluster preservation")

    # Legends above their columns: freeze the constrained layout first, so that the axes
    # positions used for centring are final.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    pos = {k: axes[k].get_position() for k in ("sil0", "sil2", "dist")}
    top = max(ax.get_tightbbox().transformed(fig.transFigure.inverted()).y1
              for ax in (axes["sil0"], axes["dist"]))
    handles, labels = color_patches(order, set2)
    legend1 = fig.legend(handles, labels, loc="lower center",
                         bbox_to_anchor=((pos["sil0"].x0 + pos["sil2"].x1) / 2, top + 0.005),
                         ncol=len(labels), fontsize=legend_fs, frameon=True, fancybox=False,
                         title="Embedding of POM data", title_fontsize=legend_title_fs)
    handles2, labels2 = color_patches(PROJECTIONS, husl)
    legend2 = fig.legend(handles2, labels2, loc="lower center",
                         bbox_to_anchor=((pos["dist"].x0 + pos["dist"].x1) / 2, top + 0.005),
                         ncol=len(labels2), fontsize=legend_fs, frameon=True, fancybox=False,
                         title="2D projection of embeddings", title_fontsize=legend_title_fs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", bbox_extra_artists=[legend1, legend2])
    print(f"wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--embeddings-root", type=Path, default=DEFAULT_EMB_ROOT,
                   help="POME embedding root (<root>/<DATASET>/embeddings/...)")
    p.add_argument("--tag", default="_pome",
                   help="suffix of the result CSVs / figure (default: _pome)")
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                   choices=list(DISPLAY_METHOD.values()),
                   help="methods in columns a-c, in this order (default: %(default)s; "
                        "POME UMAP = the methods of the published figure)")
    p.add_argument("--plot-only", action="store_true", help="skip steps 1-3")
    p.add_argument("--no-plot", action="store_true",
                   help="skip step 4 (e.g. when only a subset of datasets was computed)")
    p.add_argument("--overwrite", action="store_true", help="recompute cached steps")
    args = p.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    if not args.plot_only:
        for dataset in args.datasets:
            clustering_scores(args.embeddings_root, dataset, args.tag, args.overwrite)
            competitor_scores(dataset, args.overwrite)
            umap_scores(dataset, args.overwrite)
            cluster_stability(dataset, args.tag, args.overwrite)
            project(args.embeddings_root, dataset, args.overwrite)
        preservation(args.embeddings_root, args.tag, args.overwrite, args.datasets)
    if not args.no_plot:
        suffix = "" if args.methods == ["POME", "UMAP"] else "_competitors"
        plot(args.tag, OUT_DIR / f"unsupervised_clustering{args.tag}{suffix}.pdf", args.methods)


if __name__ == "__main__":
    main()
