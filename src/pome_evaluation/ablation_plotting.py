"""Manuscript figures for the POME imputation ablations.

Each figure compares POME (``default``) with one or more ablated variants on the simulated-
missingness benchmark (z-discretization, 15 bins, d = 64, 50 masked files per dataset). Panels:
rows = metric (categorical balanced accuracy, numeric nMAE), columns = dataset; x = missingness ratio,
one box per variant over the 10 masking runs. Stars mark two-sided paired Wilcoxon signed-rank
tests of variant vs the reference (POME) on the same masked files (per ratio, n = 10),
Benjamini-Hochberg corrected within each panel; non-significant comparisons are not marked. Bracket
and stars are green where POME is better than the variant and red where the variant is better. All
tests are also written to *_tests.csv next to each figure.

Inputs: data/{DATASET}_imputation_z_bins_15_abl_{variant}.csv (generate_imputation_results.py
--pome-suffix _abl_{variant}); runs from scripts/generate_imputation_ablation_runs.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from matplotlib.patches import Patch
from statannotations.Annotator import Annotator

from .imputation_analysis import POME_DATASET_LABELS, POME_DATASET_ORDER
from .imputation_plotting import _annotate_panel_letters

METRICS = {
    "bacc_cat": ("Categorical variables", "Balanced accuracy ↑"),
    "nmae_cont": ("Numeric variables", "Norm. MAE (per-variable range) ↓"),
}
_TAB10 = sns.color_palette("tab10", n_colors=10)
POME_COLOR = _TAB10[3]
VARIANT_COLORS = [_TAB10[0], _TAB10[2], _TAB10[4], _TAB10[1]]

POME_BETTER_COLOR, POME_WORSE_COLOR = "#1a7f37", "#c0161d"   # significance brackets + stars

LABELFONTSIZE, TITLEFONTSIZE, TICKLABELSIZE, XYLABELSIZE = 20, 20, 16, 18
LEGENDFONTSIZE, LEGENDTITLEFONTSIZE = 16, 18


def load_ablation_results(variants, data_dir="data", dim=64):
    """Per-file POME metrics for the given variants (long format, column ``variant``)."""
    frames = []
    for dataset in POME_DATASET_ORDER:
        for variant in variants:
            path = Path(data_dir) / f"{dataset}_imputation_z_bins_15_abl_{variant}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}; score the ablation runs first.")
            df = pd.read_csv(path, index_col=0)
            df = df[(df["tool"] == "POME") & (df["dim"] == dim)]
            frames.append(df.assign(dataset=dataset, variant=variant))
    data = pd.concat(frames, ignore_index=True)
    data["ratio"] = data["na_ratio"].map(lambda r: f"{r:g}")
    return data


def _bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    q = np.empty_like(ranked)
    q[order] = ranked
    return q


class _DirectionalAnnotator(Annotator):
    """Annotator that draws each pair's bracket and stars in its own colour (keyed by variant)."""

    def __init__(self, *args, pair_colors, **kwargs):
        super().__init__(*args, **kwargs)
        self._pair_colors = pair_colors

    def _annotate_pair(self, annotation, ax_to_data, ann_list, orig_value_lim):
        groups = [tuple(st["group"]) for st in annotation.structs]
        color = next((self._pair_colors[g] for g in groups if g in self._pair_colors), None)
        if color is None:
            raise KeyError(f"no colour for pair {groups}")
        self.color = color
        n_before = len(ann_list)
        super()._annotate_pair(annotation, ax_to_data, ann_list, orig_value_lim)
        for ann in ann_list[n_before:]:
            ann.set_color(color)


def paired_tests(subset, metric, reference, variants, ratios):
    """Wilcoxon signed-rank test (variant vs reference, paired by masking run) per ratio, BH-adjusted."""
    rows = []
    for ratio in ratios:
        ref = subset[(subset["ratio"] == ratio) & (subset["variant"] == reference)]
        ref = ref.set_index("run")[metric]
        for variant in variants:
            var = subset[(subset["ratio"] == ratio) & (subset["variant"] == variant)]
            joined = pd.concat([ref.rename("ref"), var.set_index("run")[metric].rename("var")],
                               axis=1, join="inner").dropna()
            diff = (joined["var"] - joined["ref"]).to_numpy()
            p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            rows.append(dict(ratio=ratio, variant=variant, n=len(diff),
                             delta_mean=diff.mean(), p=p))
    out = pd.DataFrame(rows)
    out["q_bh"] = _bh(out["p"])
    return out


def plot_ablation_figure(data, variants, labels, output_path, legend_title,
                         metrics=("bacc_cat", "nmae_cont"), reference="default", figsize=None):
    """Draw one ablation figure; returns the per-panel test table (also written as CSV)."""
    order = [reference] + [v for v in variants if v != reference]
    palette = {reference: POME_COLOR}
    palette.update({v: c for v, c in zip(order[1:], VARIANT_COLORS)})
    ratios = sorted(data["ratio"].unique(), key=float)

    n_rows, n_cols = len(metrics), len(POME_DATASET_ORDER)
    figsize = figsize or (16, 5.2 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, layout="constrained", squeeze=False)

    tests = []
    for r, metric in enumerate(metrics):
        kind, ylabel = METRICS[metric]
        for c, dataset in enumerate(POME_DATASET_ORDER):
            ax = axes[r, c]
            subset = data[(data["dataset"] == dataset) & data["variant"].isin(order)]
            subset = subset[["ratio", "run", "variant", metric]].dropna()
            sns.boxplot(data=subset, x="ratio", y=metric, hue="variant", order=ratios,
                        hue_order=order, palette=palette, ax=ax, linewidth=1, fliersize=2,
                        legend=False)

            res = paired_tests(subset, metric, reference, order[1:], ratios)
            tests.append(res.assign(dataset=dataset, metric=metric))
            pairs = [((row.ratio, reference), (row.ratio, row.variant))
                     for row in res.itertuples()]
            higher_better = metric.startswith("bacc")
            pair_colors = {(row.ratio, row.variant):
                           POME_BETTER_COLOR if (row.delta_mean < 0) == higher_better
                           else POME_WORSE_COLOR for row in res.itertuples()}
            annot = _DirectionalAnnotator(ax, pairs, data=subset, x="ratio", y=metric,
                                          hue="variant", order=ratios, hue_order=order,
                                          verbose=False, pair_colors=pair_colors)
            annot.configure(text_format="star", loc="inside", hide_non_significant=True,
                            fontsize=TICKLABELSIZE - 2, line_height=0.01, line_width=1)
            annot.set_pvalues(res["q_bh"].tolist())
            annot.annotate()

            ax.set_title(f"{kind}\n({POME_DATASET_LABELS[dataset]})", fontsize=TITLEFONTSIZE)
            ax.set_xlabel("Simulated missingness ratio", fontsize=XYLABELSIZE)
            ax.set_ylabel(ylabel if c == 0 else "", fontsize=XYLABELSIZE)
            ax.tick_params(axis="both", labelsize=TICKLABELSIZE)

    _annotate_panel_letters(axes=axes, fig=fig, labelfontsize=LABELFONTSIZE)
    handles = [Patch(facecolor=palette[v], edgecolor="0.25", label=labels[v]) for v in order]
    fig.legend(handles=handles, title=legend_title, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncol=len(order), fontsize=LEGENDFONTSIZE,
               title_fontsize=LEGENDTITLEFONTSIZE, frameon=True, fancybox=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    tests = pd.concat(tests, ignore_index=True)
    tests["label"] = tests["variant"].map(labels)
    tests.to_csv(output_path.with_name(output_path.stem + "_tests.csv"), index=False)
    return tests
