"""Plotting helpers for imputation average-rank figures."""
from __future__ import annotations

from pathlib import Path
import string

import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.lines import Line2D
import seaborn as sns
from statannotations.Annotator import Annotator
from itertools import combinations

from .imputation_analysis import (
    CAT_SCORE,
    CAT_SCORE_LABEL,
    POME_DATASET_LABELS,
    POME_DATASET_ORDER,
    POME_DIM_ORDER,
)

POME_BETTER_COLOR, POME_WORSE_COLOR = "#1a7f37", "#c0161d"   # significance brackets + stars


class DirectionalAnnotator(Annotator):
    """Annotator that draws each pair's bracket and stars in its own colour.

    ``pair_colors`` maps a group (x value, or (x, hue) tuple) of the compared, non-reference box to
    a colour. Pairs whose p-value is above ``alpha`` (shown as "ns") are drawn in ``ns_color``.
    """

    def __init__(self, *args, pair_colors, alpha=0.05, ns_color="black", **kwargs):
        super().__init__(*args, **kwargs)
        self._pair_colors = pair_colors
        self._alpha = alpha
        self._ns_color = ns_color

    def _annotate_pair(self, annotation, ax_to_data, ann_list, orig_value_lim):
        groups = []
        for st in annotation.structs:
            g = tuple(st["group"]) if isinstance(st["group"], (list, tuple)) else (st["group"],)
            groups.append(g[0] if len(g) == 1 else g)
        color = next((self._pair_colors[g] for g in groups if g in self._pair_colors), None)
        if color is None:
            raise KeyError(f"no colour for pair {groups}")
        pvalue = getattr(annotation.data, "pvalue", None)
        if pvalue is not None and pvalue > self._alpha:
            color = self._ns_color
        self.color = color
        n_before = len(ann_list)
        super()._annotate_pair(annotation, ax_to_data, ann_list, orig_value_lim)
        for ann in ann_list[n_before:]:
            ann.set_color(color)


METHOD_ORDER = ["POME", "MissForest", "KNN", "AutoComplete", "HI-VAE", "TabImpute", "TabICL"]


def _plot_rank_panel(ax, ranks_df, title, xylabelsize, ticklabelsize, titlefontsize, palette):
    sns.lineplot(
        data=ranks_df,
        x="na_ratio",
        y="avg_rank",
        hue="method",
        ax=ax,
        legend=False,
        marker="o",
        markersize=9,
        palette=palette
    )
    # Short label: "Simulated missingness ratio" runs into the y-axis label of the panel to the right.
    ax.set_xlabel("Missingness ratio", fontsize=xylabelsize)
    ax.set_ylabel("Average rank ↓", fontsize=xylabelsize)
    ax.tick_params(axis="x", labelsize=ticklabelsize)
    ax.tick_params(axis="y", labelsize=ticklabelsize)
    ax.set_yticks(range(1, len(palette) + 1))
    ax.set_title(title, fontsize=titlefontsize)


def _plot_violin_panel(
    ax,
    subset,
    y,
    ylabel,
    title,
    method_order,
    method_label_map,
    palette,
    xylabelsize,
    ticklabelsize,
    titlefontsize,
    mode,
    panel='b',
    directional_colors=False,
):
    subset_plot = subset.copy()
    subset_plot["method_display"] = subset_plot["method"].map(method_label_map).fillna(subset_plot["method"])
    display_order = [method_label_map.get(method, method) for method in method_order]
    print(subset_plot)
    sns.violinplot(
        data=subset_plot,
        x="method_display",
        y=y,
        order=display_order,
        hue="method",
        hue_order=method_order,
        palette=palette,
        ax=ax,
        cut=0,
        density_norm="width",
        inner="quart",
        linewidth=1,
        legend=False,
    )
    
    #pairs = list(combinations(display_order, 2))
    baseline = display_order[0]
    pairs = [(baseline, m) for m in display_order[1:]]

    if directional_colors:
        # green: POME's median is better than the competitor's; red: worse (only if significant)
        medians = subset_plot.groupby("method_display")[y].median()
        higher_better = mode == 1
        pair_colors = {m: POME_BETTER_COLOR
                       if (medians[baseline] > medians[m]) == higher_better else POME_WORSE_COLOR
                       for m in display_order[1:]}
        annotator = DirectionalAnnotator(ax, pairs, data=subset_plot, x="method_display", y=y,
                                         order=display_order, pair_colors=pair_colors)
    else:
        annotator = Annotator(
            ax,
            pairs,
            data=subset_plot,
            x="method_display",
            y=y,
            order=display_order,
        )

    if mode == 1:
        if panel != "b":
            y_max = subset_plot[y].max()
            ax.set_ylim(top=y_max * 1.01)
        
        
            annotator.configure(
                test="Mann-Whitney",  # or "t-test_ind", etc.
                text_format="star",
                loc="inside",
                hide_non_significant=False,
                #line_offset=(y_max * 0.01),   # ALL brackets start above max violin
                #line_height=(y_max * 0.01),
            )
        else:
            y_max = subset_plot[y].max()
            ax.set_ylim(top=y_max * 1.01)
        
        
            annotator.configure(
                test="Mann-Whitney",  # or "t-test_ind", etc.
                text_format="star",
                loc="inside",
                hide_non_significant=False,
                #line_offset=(y_max * 0.01),   # ALL brackets start above max violin
                #line_height=(y_max * 0.01),
            )
        
    else:
        if panel == 'f':
            y_max = subset_plot[subset_plot["dataset"] == "HANCOCK"][y].max()
            #print(y_max)
            ax.set_ylim(top=y_max * 1.01)
    
            #print(y_max)
            annotator.configure(
                test="Mann-Whitney",  # or "t-test_ind", etc.
                text_format="star",
                loc="inside",
                hide_non_significant=False,
                #line_offset=(y_max*0.5),   # ALL brackets start above max violin
                #line_height=0.02,
            )
        elif panel == "g":
            y_max = subset_plot[y].max()
            ax.set_ylim(top=y_max * 1.01)
    
    
            annotator.configure(
                test="Mann-Whitney",  # or "t-test_ind", etc.
                text_format="star",
                loc="inside",
                hide_non_significant=False,
                #line_offset=(y_max * 0.1 + 1000),   # ALL brackets start above max violin
                #line_height=(y_max * 0.01),
            )
        elif panel == "h":
            y_max = subset_plot[y].max()
            ax.set_ylim(top=y_max * 1.01)
    
    
            annotator.configure(
                test="Mann-Whitney",  # or "t-test_ind", etc.
                text_format="star",
                loc="inside",
                hide_non_significant=False,
                #line_offset=(y_max * 0.01),   # ALL brackets start above max violin
                #line_height=(y_max * 0.01),
            )

    annotator.apply_and_annotate()
    
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=xylabelsize)
    ax.tick_params(axis="x", labelsize=ticklabelsize, rotation=45)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.tick_params(axis="y", labelsize=ticklabelsize)
    print(title)
    if title.endswith("IV)"):
        title = title[:-4] + "-IV)"

    ax.set_title(title, fontsize=titlefontsize)


def plot_imputation_results(
    cont_ranks,
    cat_ranks,
    metric_distributions,
    output_path: str = "imputation_ranks_with_competitors_32.pdf",
    figsize: tuple[float, float] = (16, 10),
):
    """Create an imputation figure with rank panels and dataset-split violin panels."""
    fig, axes = plt.subplot_mosaic(
        [["a", "b", "c", "d"], ["e", "f", "g", "h"]],
        figsize=figsize,
        layout="constrained",
    )

    dataset_order = ["HANCOCK", "MIMIC IV", "TCGA-LUAD"]
    # POME first: it is the reference of every significance bracket. The published
    # methods keep their order (and thus their Set2 colours); added baselines follow.
    present = set(metric_distributions["method"].unique())
    method_order = [m for m in METHOD_ORDER if m in present]
    method_order += sorted(present - set(METHOD_ORDER))
    method_label_map = {"KNN": r"$k$-NN"}
    palette = dict(zip(method_order, sns.color_palette("Set2", n_colors=len(method_order))))

    labelfontsize = 20
    titlefontsize = 20
    ticklabelsize = 16
    xylabelsize = 18
    legendfontsize = 16
    legendtitlefontsize = 18
    offset = transforms.ScaledTranslation(-36 / 72, 27 / 72, fig.dpi_scale_trans)

    _plot_rank_panel(
        ax=axes["a"],
        ranks_df=cat_ranks,
        title="Categorical variables\n(all datasets)",
        xylabelsize=xylabelsize,
        ticklabelsize=ticklabelsize,
        titlefontsize=titlefontsize,
        palette=palette
    )

    b_axes = ["b", "c", "d"]
    d_axes = ["f", "g", "h"]

    for axis_name, dataset in zip(b_axes, dataset_order):
        subset = metric_distributions[metric_distributions["dataset"] == dataset]
        _plot_violin_panel(
            ax=axes[axis_name],
            subset=subset,
            y=CAT_SCORE,
            ylabel=CAT_SCORE_LABEL,
            title=f"Categorical variables\n({dataset})",
            method_order=method_order,
            method_label_map=method_label_map,
            palette=palette,
            xylabelsize=xylabelsize,
            ticklabelsize=ticklabelsize,
            titlefontsize=titlefontsize,
            mode=1,
            panel=axis_name
        )

    _plot_rank_panel(
        ax=axes["e"],
        ranks_df=cont_ranks,
        title="Numeric variables\n(all datasets)",
        xylabelsize=xylabelsize,
        ticklabelsize=ticklabelsize,
        titlefontsize=titlefontsize,
        palette=palette
    )

    for axis_name, dataset in zip(d_axes, dataset_order):
        subset = metric_distributions[metric_distributions["dataset"] == dataset]
        _plot_violin_panel(
            ax=axes[axis_name],
            subset=subset,
            y="nmae_cont",
            ylabel="Norm. MAE (per-variable range)",
            title=f"Numeric variables\n({dataset})",
            method_order=method_order,
            method_label_map=method_label_map,
            palette=palette,
            xylabelsize=xylabelsize,
            ticklabelsize=ticklabelsize,
            titlefontsize=titlefontsize,
            mode=2,
            panel=axis_name
        )

    handles = [
        Line2D([0], [0], color=palette[method], lw=4, label=method)
        for method in method_order
    ]
    labels = [method_label_map.get(method, method) for method in method_order]

    fig.legend(
        handles,
        labels,
        title="Imputation method",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
        ncol=min(len(labels), 8),
        fontsize=legendfontsize,
        title_fontsize=legendtitlefontsize,
        frameon=True,
        fancybox=False,
    )

    axes["a"].text(0.0, 1.0, "a", transform=axes["a"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")
    axes["b"].text(0.0, 1.0, "b", transform=axes["b"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")
    axes["c"].text(0.0, 1.0, "c", transform=axes["c"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")
    axes["d"].text(0.0, 1.0, "d", transform=axes["d"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")
    axes["e"].text(0.0, 1.0, "e", transform=axes["e"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")
    axes["f"].text(0.0, 1.0, "f", transform=axes["f"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")
    axes["g"].text(0.0, 1.0, "g", transform=axes["g"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")
    axes["h"].text(0.0, 1.0, "h", transform=axes["h"].transAxes + offset, fontsize=labelfontsize, fontweight="bold")

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, format="pdf", bbox_inches="tight")
    return fig, axes


def _annotate_panel_letters(axes, fig, labelfontsize: int):
    offset = transforms.ScaledTranslation(-36 / 72, 27 / 72, fig.dpi_scale_trans)
    for idx, ax in enumerate(axes.flat):
        ax.text(
            0.0,
            1.0,
            string.ascii_lowercase[idx],
            transform=ax.transAxes + offset,
            fontsize=labelfontsize,
            fontweight="bold",
        )


def plot_binning_effects_results(
    data,
    output_path: str = "output/imputation_binning_effects_pome.pdf",
    figsize: tuple[float, float] = (16, 12),
):
    """Create a 3x4 box-plot figure for POME binning effects."""
    fig, axes = plt.subplots(3, 4, figsize=figsize, layout="constrained")

    dataset_order = POME_DATASET_ORDER
    dataset_labels = POME_DATASET_LABELS
    nbins_order = [7, 11, 15]
    strategy_labels = {
        "z": r"$z$-score binning",
        "nonlinear": "non-linear binning",
    }
    pome_color = sns.color_palette("tab10", n_colors=10)[3]
    red_shades = sns.light_palette(pome_color, n_colors=3)
    strategy_colors = {
        "z": red_shades[2],
        "nonlinear": red_shades[1],
    }

    labelfontsize = 20
    titlefontsize = 20
    ticklabelsize = 16
    xylabelsize = 18

    col_specs = [
        (CAT_SCORE, CAT_SCORE_LABEL, "z"),
        (CAT_SCORE, CAT_SCORE_LABEL, "nonlinear"),
        ("nmae_cont", "Norm. MAE (per-variable range)", "z"),
        ("nmae_cont", "Norm. MAE (per-variable range)", "nonlinear"),
    ]

    for row, dataset_key in enumerate(dataset_order):
        for col, (metric, ylabel, strategy) in enumerate(col_specs):
            ax = axes[row, col]
            subset = data[
                (data["dataset"] == dataset_key)
                & (data["strategy"] == strategy)
            ][["nbins", metric]].dropna()

            sns.boxplot(
                data=subset,
                x="nbins",
                y=metric,
                order=nbins_order,
                ax=ax,
                linewidth=1,
                color=strategy_colors[strategy],
            )

            ax.set_xlabel("Number of bins", fontsize=xylabelsize)
            ax.set_ylabel(f"{ylabel}\n({dataset_labels[dataset_key]})", fontsize=xylabelsize)
            ax.tick_params(axis="x", labelsize=ticklabelsize)
            ax.tick_params(axis="y", labelsize=ticklabelsize)

            metric_title = "Categorical variables" if metric == CAT_SCORE else "Numeric variables"
            ax.set_title(f"{metric_title}\n({strategy_labels[strategy]})", fontsize=titlefontsize)

    _annotate_panel_letters(axes=axes, fig=fig, labelfontsize=labelfontsize)

    flat_axes = list(axes.flat)
    for idx in range(0, len(flat_axes), 2):
        ax1 = flat_axes[idx]
        ax2 = flat_axes[idx + 1]
        ymin = min(ax1.get_ylim()[0], ax2.get_ylim()[0])
        ymax = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
        ax1.set_ylim(ymin, ymax)
        ax2.set_ylim(ymin, ymax)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, format="pdf", bbox_inches="tight")
    return fig, axes


def _plot_dim_violin_panel(
    ax,
    subset,
    y: str,
    ylabel: str,
    title: str,
    xylabelsize: int,
    ticklabelsize: int,
    titlefontsize: int,
):
    subset_plot = subset.copy()
    subset_plot["dim_display"] = subset_plot["dim"].astype(str)
    pome_color = sns.color_palette("tab10", n_colors=10)[3]

    sns.violinplot(
        data=subset_plot,
        x="dim_display",
        y=y,
        order=[str(dim) for dim in POME_DIM_ORDER],
        ax=ax,
        cut=0,
        density_norm="width",
        inner="quart",
        linewidth=1,
        color=pome_color,
    )
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=xylabelsize)
    ax.tick_params(axis="x", labelsize=ticklabelsize, rotation=45)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.tick_params(axis="y", labelsize=ticklabelsize)
    ax.set_title(title, fontsize=titlefontsize)


def plot_imputation_dim_results(
    metric_distributions,
    output_path: str = "output/imputation_dims_pome_z15.pdf",
    figsize: tuple[float, float] = (12, 8),
):
    """Create a 2x3 violin figure for POME embedding-size effects."""
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout="constrained")

    dataset_order = [POME_DATASET_LABELS[key] for key in POME_DATASET_ORDER]
    labelfontsize = 20
    titlefontsize = 20
    ticklabelsize = 16
    xylabelsize = 18

    for col, dataset in enumerate(dataset_order):
        subset = metric_distributions[metric_distributions["dataset"] == dataset]

        _plot_dim_violin_panel(
            ax=axes[0, col],
            subset=subset,
            y=CAT_SCORE,
            ylabel=CAT_SCORE_LABEL,
            title=f"Categorical variables\n({dataset})",
            xylabelsize=xylabelsize,
            ticklabelsize=ticklabelsize,
            titlefontsize=titlefontsize,
        )

        _plot_dim_violin_panel(
            ax=axes[1, col],
            subset=subset,
            y="mae_cont",
            ylabel="Mean absolute error",
            title=f"Numeric variables\n({dataset})",
            xylabelsize=xylabelsize,
            ticklabelsize=ticklabelsize,
            titlefontsize=titlefontsize,
        )

    _annotate_panel_letters(axes=axes, fig=fig, labelfontsize=labelfontsize)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, format="pdf", bbox_inches="tight")
    return fig, axes


def plot_imputation_violins(
    metric_distributions,
    output_path: str,
    figsize: tuple[float, float] = (12, 10),
):
    """Per-dataset violins of the main imputation figure without its rank panels.

    2 x 3 grid: categorical per-variable balanced accuracy (top) and range-normalized MAE
    (bottom), one column per dataset (HANCOCK, MIMIC-IV, TCGA-LUAD); all missingness ratios
    pooled, Mann-Whitney tests of POME against each competitor -- the same violins, order and
    colours as panels b-d and f-h of ``plot_imputation_results``. Significant brackets and stars
    are green where POME's median is better than the competitor's and red where it is worse;
    "ns" brackets stay black.
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout="constrained")
    dataset_order = ["HANCOCK", "MIMIC IV", "TCGA-LUAD"]
    present = set(metric_distributions["method"].unique())
    method_order = [m for m in METHOD_ORDER if m in present]
    method_order += sorted(present - set(METHOD_ORDER))
    method_label_map = {"KNN": r"$k$-NN"}
    palette = dict(zip(method_order, sns.color_palette("Set2", n_colors=len(method_order))))
    fonts = dict(xylabelsize=18, ticklabelsize=16, titlefontsize=20)

    rows = [
        (CAT_SCORE, CAT_SCORE_LABEL, "Categorical variables", 1, ["b", "c", "d"]),
        ("nmae_cont", "Norm. MAE (per-variable range)", "Numeric variables", 2, ["f", "g", "h"]),
    ]
    for row, (y, ylabel, kind, mode, panels) in enumerate(rows):
        for col, (dataset, panel) in enumerate(zip(dataset_order, panels)):
            subset = metric_distributions[metric_distributions["dataset"] == dataset]
            _plot_violin_panel(
                ax=axes[row, col],
                subset=subset,
                y=y,
                ylabel=ylabel if col == 0 else "",
                title=f"{kind}\n({dataset})",
                method_order=method_order,
                method_label_map=method_label_map,
                palette=palette,
                mode=mode,
                panel=panel,
                directional_colors=True,
                **fonts,
            )

    handles = [Line2D([0], [0], color=palette[m], lw=4) for m in method_order]
    labels = [method_label_map.get(m, m) for m in method_order]
    fig.legend(
        handles,
        labels,
        title="Imputation method",
        loc="outside upper center",
        ncol=min(len(labels), 4),
        fontsize=16,
        title_fontsize=18,
        frameon=True,
        fancybox=False,
    )
    _annotate_panel_letters(axes, fig, labelfontsize=20)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, format="pdf", bbox_inches="tight")
    fig.savefig(output_file.with_suffix(".png"), dpi=200, bbox_inches="tight")
    return fig, axes
