#!/usr/bin/env python
"""Clustering ablation: GNN layer type inside POME (SAGEConv = POME vs GCN vs GAT).

Downstream unsupervised clustering of the POME sample embeddings, scored exactly as in the
clustering figure (``scripts/generate_unsupervised_figure.py``, steps 1 and 1d): per dataset x
embedding size (16, 32, 64) x training run (0-9), Leiden (RBConfiguration, fixed seed
LEIDEN_SEED = 0) on the squared-Euclidean kNN graph (k = 5 % of samples), Silhouette score
(squared Euclidean) and the custom squared-Euclidean Davies-Bouldin index; cluster stability as
the per-sample mean co-clustering entropy over the 10 runs (binary entropy of the fraction of runs
in which two samples share a cluster).

Layout: 3 x 3 grid, columns HANCOCK, MIMIC-IV, TCGA-LUAD; rows Silhouette (one box point per
run), Davies-Bouldin (per run) and co-clustering entropy (one box point per sample, fliers hidden);
x = embedding size, one box per layer type. Silhouette and Davies-Bouldin rows: two-sided
Mann-Whitney U tests of each layer vs SAGEConv per dataset x size (runs, n = 10 vs 10, BH-corrected
within each dataset x score), significant ones marked with stars (green bracket = SAGEConv/POME better,
red = the other layer better; also in _tests.csv). Entropy row: two-sided Wilcoxon signed-rank
test of each layer vs SAGEConv paired by sample (same samples in every layer; zero differences dropped;
thousands of samples, so even small shifts become significant), direction from the mean paired
difference, BH-corrected within each dataset, marked the same way. The _tests.csv column delta
(variant - SAGEConv) sets the colour: difference of medians for Silhouette/DB, mean paired
difference for entropy.

Inputs (embeddings of scripts/generate_embeddings.py, 2000 epochs, seeds 0-9). POME embeds with
SAGEConv layers unless it runs inductively (since 2026-12-11):
  SAGEConv  data/embeddings_pome       (POME itself; scores/labels tag _pome, shared with Fig. 3)
  GCN       data/embeddings_pome_gcn   (--layer-type GCN)
  GAT       data/embeddings_pome_gat   (--layer-type GAT)

  for k in hancock luad mimic; do for L in GCN GAT; do
    sbatch --time=12:00:00 --export=PYTHONHASHSEED=0 \\
      container/submit.sh scripts/generate_embeddings.py --datasets $k --dims 16 32 64 --runs 10 --layer-type $L
  done; done

Outputs:
  output/unsupervised/{DATASET}_leiden_knn_{clustering_scores,labels}_pome_{gcn,gat}.csv  (cached)
  output/clustering_ablations/layer_type_scores.csv      Silhouette / DB per dataset, dim, run, layer
  output/clustering_ablations/layer_type_stability.csv   per-sample co-clustering entropy
  output/clustering_ablations/layer_type_summary.csv     medians / means per dataset, dim, layer
  output/clustering_ablation_layer_type_tests.csv
  output/clustering_ablation_layer_type.{pdf,png}

Usage:  container/run.sh scripts/plot_ablation_layer_type_clustering.py [--overwrite] [--plot-only]
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from generate_unsupervised_figure import (DATASETS, DIMS, DISPLAY, N_RUNS, OUT_DIR,  # noqa: E402
                                          clustering_scores, coclustering_entropy)
from pome_evaluation.ablation_plotting import POME_COLOR, VARIANT_COLORS, _bh  # noqa: E402
from pome_evaluation.imputation_plotting import (POME_BETTER_COLOR, POME_WORSE_COLOR,  # noqa: E402
                                                 DirectionalAnnotator)

# layer -> (embedding root, result tag, figure label)
LAYERS = {
    "SAGE": (PROJECT_ROOT / "data" / "embeddings_pome", "_pome", "SAGEConv (POME)"),
    "GCN": (PROJECT_ROOT / "data" / "embeddings_pome_gcn", "_pome_gcn", "GCN"),
    "GAT": (PROJECT_ROOT / "data" / "embeddings_pome_gat", "_pome_gat", "GAT"),
}
REF = "SAGE"                                     # POME's layer; the others are tested against it
OTHERS = [layer for layer in LAYERS if layer != REF]
COLORS = {"SAGE": POME_COLOR, "GCN": VARIANT_COLORS[0], "GAT": VARIANT_COLORS[1]}
TABLE_DIR = PROJECT_ROOT / "output" / "clustering_ablations"
FIG_PATH = PROJECT_ROOT / "output" / "clustering_ablation_layer_type.pdf"
# score column -> (axis label, better direction)
SCORES = {"silhouette": "Silhouette score ↑", "db_custom": "Davies-Bouldin index ↓",
          "entropy": "Co-clustering entropy ↓"}
HIGHER_BETTER = {"silhouette": True, "db_custom": False, "entropy": False}


def compute(overwrite):
    """Cluster every layer's embeddings (cached per tag) and collect scores and stability."""
    scores, stability = [], []
    for layer, (root, tag, _) in LAYERS.items():
        for dataset in DATASETS:
            clustering_scores(root, dataset, tag, overwrite)
            sc = pd.read_csv(OUT_DIR / f"{dataset}_leiden_knn_clustering_scores{tag}.csv")
            scores.append(sc.assign(dataset=dataset, layer=layer))
            labels = pd.read_csv(OUT_DIR / f"{dataset}_leiden_knn_labels{tag}.csv",
                                 dtype={"sample": str})
            for dim, df in labels.groupby("dim"):
                wide = df.pivot(index="sample", columns="run", values="label")
                if wide.shape[1] != N_RUNS or wide.isna().any().any():
                    raise SystemExit(f"{dataset} {layer} dim {dim}: incomplete labels")
                per_sample, mean = coclustering_entropy(wide.to_numpy())
                stability.append(pd.DataFrame(dict(dataset=dataset, layer=layer, dim=dim,
                                                   sample=wide.index, entropy=per_sample)))
                print(f"  [stability] {dataset} {layer} dim {dim}: mean pair entropy "
                      f"{mean:.3f} bits", flush=True)
    scores = pd.concat(scores, ignore_index=True)[
        ["dataset", "layer", "dim", "run", "k", "silhouette", "db_custom"]]
    stability = pd.concat(stability, ignore_index=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(TABLE_DIR / "layer_type_scores.csv", index=False)
    stability.to_csv(TABLE_DIR / "layer_type_stability.csv", index=False, float_format="%.6g")
    return scores, stability


def summarize(scores, stability):
    run_level = scores.groupby(["dataset", "dim", "layer"]).agg(
        k_median=("k", "median"), silhouette_median=("silhouette", "median"),
        db_median=("db_custom", "median"))
    ent = stability.groupby(["dataset", "dim", "layer"]).agg(
        entropy_median=("entropy", "median"), entropy_mean=("entropy", "mean"))
    summary = run_level.join(ent).reset_index()
    summary.to_csv(TABLE_DIR / "layer_type_summary.csv", index=False, float_format="%.4f")

    rows = []
    for dataset in DATASETS:
        for score in ("silhouette", "db_custom"):
            block = []
            for dim in DIMS:
                sub = scores[(scores["dataset"] == dataset) & (scores["dim"] == dim)]
                ref = sub.loc[sub["layer"] == REF, score]
                for layer in OTHERS:
                    var = sub.loc[sub["layer"] == layer, score]
                    block.append(dict(dataset=dataset, score=score, dim=dim, layer=layer,
                                      n_ref=len(ref), n=len(var),
                                      median_ref=ref.median(), median=var.median(),
                                      delta_median=var.median() - ref.median(),
                                      delta=var.median() - ref.median(),
                                      p=stats.mannwhitneyu(var, ref).pvalue))
            block = pd.DataFrame(block)
            block["q_bh"] = _bh(block["p"])
            rows.append(block)
    for dataset in DATASETS:
        block = []
        for dim in DIMS:
            sub = stability[(stability["dataset"] == dataset) & (stability["dim"] == dim)]
            wide = sub.pivot(index="sample", columns="layer", values="entropy")
            for layer in OTHERS:
                diff = (wide[layer] - wide[REF]).dropna()
                block.append(dict(dataset=dataset, score="entropy", dim=dim, layer=layer,
                                  n_ref=len(diff), n=len(diff),
                                  median_ref=wide[REF].median(), median=wide[layer].median(),
                                  delta_median=wide[layer].median() - wide[REF].median(),
                                  delta=diff.mean(),
                                  p=stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0))
        block = pd.DataFrame(block)
        block["q_bh"] = _bh(block["p"])
        rows.append(block)
    tests = pd.concat(rows, ignore_index=True)
    tests.to_csv(FIG_PATH.with_name(FIG_PATH.stem + "_tests.csv"), index=False,
                 float_format="%.4g")
    return summary, tests


def plot(scores, stability, tests):
    order = list(LAYERS)
    palette = [COLORS[layer] for layer in order]
    fig, axes = plt.subplots(3, 3, figsize=(16, 13), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15)
    label_fs, tick_fs, legend_fs = 19, 15, 16
    box_kw = dict(linewidth=1, fliersize=2)
    dims = sorted(scores["dim"].unique())
    for j, dataset in enumerate(DATASETS):
        for i, (score, ylabel) in enumerate(SCORES.items()):
            ax = axes[i, j]
            data = (stability if score == "entropy" else scores)
            data = data[data["dataset"] == dataset]
            sns.boxplot(data=data, x="dim", y=score, hue="layer", hue_order=order, ax=ax,
                        palette=palette, legend=False, showfliers=score != "entropy", **box_kw)
            if score in HIGHER_BETTER:
                res = tests[(tests["dataset"] == dataset) & (tests["score"] == score)]
                pairs = [((r.dim, REF), (r.dim, r.layer)) for r in res.itertuples()]
                colors = {(r.dim, r.layer): POME_BETTER_COLOR
                          if (r.delta < 0) == HIGHER_BETTER[score] else POME_WORSE_COLOR
                          for r in res.itertuples()}
                annot = DirectionalAnnotator(ax, pairs, data=data, x="dim", y=score, hue="layer",
                                             order=dims, hue_order=order, verbose=False,
                                             pair_colors=colors)
                annot.configure(text_format="star", loc="inside", hide_non_significant=True,
                                fontsize=tick_fs - 2, line_height=0.01, line_width=1)
                annot.set_pvalues(res["q_bh"].tolist())
                annot.annotate()
            ax.set_xlabel("Embedding size", fontsize=label_fs)
            ax.set_ylabel(ylabel, fontsize=label_fs)
            ax.tick_params(axis="both", labelsize=tick_fs)
            ax.set_title(DISPLAY[dataset], fontsize=label_fs)
            if score == "entropy":
                ax.set_ylim(0, None)
        axes[0, j].text(-0.13, 1.08, "abc"[j], transform=axes[0, j].transAxes,
                        fontsize=label_fs + 2, fontweight="bold")
    handles = [Patch(facecolor=COLORS[layer], edgecolor="0.25") for layer in order]
    fig.legend(handles, [LAYERS[layer][2] for layer in order], loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncol=len(order), fontsize=legend_fs,
               title="GNN layer", title_fontsize=legend_fs + 1, frameon=True, fancybox=False)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {FIG_PATH.relative_to(PROJECT_ROOT)} (+ .png)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--overwrite", action="store_true", help="recluster cached tags")
    p.add_argument("--plot-only", action="store_true",
                   help="read the tables of a previous run instead of clustering")
    args = p.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.plot_only:
        scores = pd.read_csv(TABLE_DIR / "layer_type_scores.csv")
        stability = pd.read_csv(TABLE_DIR / "layer_type_stability.csv", dtype={"sample": str})
    else:
        scores, stability = compute(args.overwrite)
    summary, tests = summarize(scores, stability)
    with pd.option_context("display.width", 200):
        print(summary.to_string(index=False, float_format="%.3f"))
        print(tests.to_string(index=False, float_format="%.3g"))
    plot(scores, stability, tests)


if __name__ == "__main__":
    main()
