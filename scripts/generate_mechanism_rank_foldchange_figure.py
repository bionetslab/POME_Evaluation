#!/usr/bin/env python
"""Alternative imputation figure: rank panels for MCAR/MAR/MNAR side by side plus worst-case fold changes.

Layout (2 x 4), one embedding size for POME (default d = 64):
  row 1 categorical variables (per-variable balanced accuracy averaged over variables, or with
  --cat-metric acc_cat the pooled multiclass accuracy), row 2 numeric variables (range-normalized MAE);
  columns 1-3: average rank across datasets per missingness ratio (as panels a/e of the main figure)
  for MCAR, MAR and MNAR; column 4: per mechanism and tool, the maximum fold change to the best tool.

Fold change, per (dataset, missingness ratio, run) = one masked file: oriented so that 1 = best and
larger = worse, i.e. best (balanced) accuracy / tool (balanced) accuracy and tool nMAE / best nMAE, where "best" is the
best of the seven tools on that file. The bar is the maximum over all 3 datasets x 5 ratios x 10 runs
(150 files per mechanism).

Input: ``data/imputation_mechanisms_results.csv`` (``scripts/generate_mechanism_imputation_results.py``).
Output: ``output/imputation_mechanisms/imputation_ranks_foldchange_{dim}{_bacc}.pdf`` plus
``..._foldchange_{dim}{_bacc}.csv`` (max, median and argmax file of the fold change per tool/mechanism/type).

    python scripts/generate_mechanism_rank_foldchange_figure.py --dim 64              # -> ..._64_bacc
    python scripts/generate_mechanism_rank_foldchange_figure.py --dim 64 --cat-metric acc_cat
"""
import argparse
import string
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as transforms  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from generate_mechanism_imputation_figure import TOOLS, cohort_frames  # noqa: E402
from pome_evaluation.imputation_analysis import compute_average_ranks_across_cohorts  # noqa: E402
from pome_evaluation.imputation_plotting import METHOD_ORDER, _plot_rank_panel  # noqa: E402

RESULTS = PROJECT_ROOT / "data" / "imputation_mechanisms_results.csv"
OUT_DIR = PROJECT_ROOT / "output" / "imputation_mechanisms"
MECHANISMS = ["mcar", "mar", "mnar"]
MECH_LABELS = {"mcar": "MCAR", "mar": "MAR", "mnar": "MNAR"}
FILE_KEYS = ["dataset", "na_ratio", "run"]
# categorical metric column -> (output-name suffix, y-label of the fold-change panel)
CAT_METRICS = {"acc_cat": ("", "(best acc. / acc.)"),
               "bacc_cat": ("_bacc", "(best bal. acc. / bal. acc.)")}
CONT_YLABEL = "(nMAE / best nMAE)"


def metric_rows(cat_metric: str):
    """(metric column, higher is better, row title) for the two figure rows."""
    return [(cat_metric, True, "Categorical variables"), ("nmae_cont", False, "Numeric variables")]


def fold_changes(frames: dict, mechanism: str, rows) -> pd.DataFrame:
    """Per-file fold change to the best tool (>= 1, 1 = best) for both metrics."""
    df = pd.concat(frames.values(), ignore_index=True)
    out = []
    for metric, higher_better, _ in rows:
        sub = df[FILE_KEYS + ["tool", metric]].copy()
        grp = sub.groupby(FILE_KEYS)[metric]
        if higher_better:
            sub["fold_change"] = grp.transform("max") / sub[metric]
        else:
            sub["fold_change"] = sub[metric] / grp.transform("min")
        sub["metric"] = metric
        sub["mechanism"] = mechanism
        out.append(sub.drop(columns=metric))
    return pd.concat(out, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dim", type=int, default=64, choices=[16, 32, 64])
    p.add_argument("--cat-metric", default="bacc_cat", choices=list(CAT_METRICS),
                   help="Categorical score: per-variable balanced accuracy (default) or pooled accuracy.")
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    res = pd.read_csv(args.results)
    rows = metric_rows(args.cat_metric)
    ranks, fcs = {}, []
    for mech in MECHANISMS:
        frames, missing = cohort_frames(res, args.dim, mech)
        if frames is None:
            sys.exit(f"dim={args.dim} {mech}: incomplete results ({'; '.join(missing)})")
        ranks[mech] = {metric: compute_average_ranks_across_cohorts(frames, metric, higher_better)
                       for metric, higher_better, _ in rows}
        fcs.append(fold_changes(frames, mech, rows))
    fc = pd.concat(fcs, ignore_index=True)

    idx = fc.groupby(["metric", "mechanism", "tool"])["fold_change"].idxmax()
    summary = fc.loc[idx].rename(columns={"fold_change": "max_fold_change",
                                          "dataset": "argmax_dataset", "na_ratio": "argmax_na_ratio",
                                          "run": "argmax_run"})
    summary = summary.merge(
        fc.groupby(["metric", "mechanism", "tool"])["fold_change"].median().rename("median_fold_change"),
        on=["metric", "mechanism", "tool"])
    summary = summary[["metric", "mechanism", "tool", "max_fold_change", "median_fold_change",
                       "argmax_dataset", "argmax_na_ratio", "argmax_run"]]

    method_order = [m for m in METHOD_ORDER if m in TOOLS]
    method_label_map = {"KNN": r"$k$-NN"}
    palette = dict(zip(method_order, sns.color_palette("Set2", n_colors=len(method_order))))

    labelfontsize, titlefontsize, ticklabelsize, xylabelsize = 20, 20, 16, 18
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), layout="constrained")
    for r, (metric, _, row_title) in enumerate(rows):
        for c, mech in enumerate(MECHANISMS):
            _plot_rank_panel(axes[r, c], ranks[mech][metric], f"{row_title}\n({MECH_LABELS[mech]})",
                             xylabelsize, ticklabelsize, titlefontsize, palette)
            if c:
                axes[r, c].set_ylabel("")
        ax = axes[r, 3]
        sub = summary[summary["metric"] == metric].copy()
        sub["mechanism"] = sub["mechanism"].map(MECH_LABELS)
        sns.barplot(data=sub, x="mechanism", y="max_fold_change", hue="tool",
                    order=[MECH_LABELS[m] for m in MECHANISMS], hue_order=method_order,
                    palette=palette, ax=ax, legend=False)
        ax.axhline(1.0, color="black", lw=0.8, ls="--")
        ax.set_ylim(bottom=1.0)  # 1 = best tool on every file; bars show the excess over it
        ax.set_xlabel("Missingness mechanism", fontsize=xylabelsize)
        ylabel = "Max. fold change vs. best\n" + (CAT_METRICS[metric][1] if metric in CAT_METRICS
                                                   else CONT_YLABEL)
        ax.set_ylabel(ylabel, fontsize=xylabelsize)
        ax.set_title(f"{row_title}\n(worst case vs. best tool)", fontsize=titlefontsize)
        ax.tick_params(labelsize=ticklabelsize)

    handles = [Line2D([0], [0], color=palette[m], lw=4) for m in method_order]
    fig.legend(handles, [method_label_map.get(m, m) for m in method_order], title="Imputation method",
               loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=len(method_order), fontsize=16,
               title_fontsize=18, frameon=True, fancybox=False)
    offset = transforms.ScaledTranslation(-36 / 72, 27 / 72, fig.dpi_scale_trans)
    for letter, ax in zip(string.ascii_lowercase, axes.flat):
        ax.text(0.0, 1.0, letter, transform=ax.transAxes + offset, fontsize=labelfontsize,
                fontweight="bold")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"imputation_ranks_foldchange_{args.dim}{CAT_METRICS[args.cat_metric][0]}"
    summary.to_csv(f"{stem}.csv", index=False)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", bbox_inches="tight", dpi=80)
    print(f"[done] {stem}.pdf")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
