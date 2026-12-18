"""Plot the inductive linear probing results (logistic regression) as boxplots.

3x3 mosaic: one aggregated bar panel (a) + eight per-target boxplot panels (b-i), from the
results of ``scripts/linear_probe_inductive_embeddings.py`` (default probe: logistic regression
on z-scored embedding coordinates; embeddings fit on the train split and transformed onto the
held-out test split). Each embedding size draws one box per method (test AP over splits x runs):
POME, UMAP and the tabular competitors HI-VAE, SAINT and TabICL-imputation+AE, with the names and
colours of the clustering figure (``scripts/generate_unsupervised_figure.py``). The TCGA-LUAD
panels show ``luad_noleak`` (LUAD without its outcome/follow-up variables).

* Panels b-i: boxes without outlier points (whiskers 1.5 IQR); dashed lines = positive class ratio (black) and the supervised TabICL reference
  (red; median test AP over splits of TabICL fit/predicted directly on the raw split tables with
  the target labels, ``scripts/tabicl_inductive_reference.py``). The panel's winner, the method and
  embedding size with the strictly best median AP (the win counted in panel a), is drawn with a
  thick outline, whiskers and median (nothing on a tie).
* Panel a: per method, the number of targets on which it has the strictly best median AP (best
  over embedding sizes; ties count for nobody). TabICL takes no part in the count; the wins that
  also beat the TabICL reference are printed.

    container/run.sh scripts/plot_inductive_linear_probing.py [--results CSV] [--output PDF] \
        [--tabicl CSV] [--dims 16 32 64] [--methods POME UMAP]

Inputs: ``output/linear_probing/inductive_logreg_probing_results.csv`` and
``output/linear_probing/inductive_tabicl_reference.csv``.
Output: ``output/linear_probing/inductive_probing_results.pdf``.
"""

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "output", "linear_probing")
LUAD_DATASET = "luad_noleak"

parser = argparse.ArgumentParser(description="Plot the inductive linear probing results.")
parser.add_argument("--results", default=os.path.join(OUT_DIR, "inductive_logreg_probing_results.csv"),
                    help="logistic-regression probing results CSV")
parser.add_argument("--tabicl", default=os.path.join(OUT_DIR, "inductive_tabicl_reference.csv"),
                    help="supervised TabICL reference CSV")
parser.add_argument("--output", default=os.path.join(OUT_DIR, "inductive_probing_results.pdf"))
parser.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64],
                    help="embedding sizes to show (default: 16 32 64, the sizes of all methods; "
                         "UMAP alone also has 128)")
parser.add_argument("--methods", nargs="+", default=None,
                    help="methods to show, by figure name (default: all in the results file)")
args = parser.parse_args()

# results-file method label -> figure name, in the order of the clustering figure
METHOD_NAMES = {"POME": "POME", "UMAP": "UMAP", "HIVAE": "HI-VAE", "SAINT": "SAINT",
                "TABICLAE": "TabICL-imputation+AE"}
# fixed colour per method: Set2 in METHOD_NAMES order, exactly as the clustering figure
# (generate_unsupervised_figure.py), so a subset keeps its colours
palette = dict(zip(METHOD_NAMES.values(), sns.color_palette("Set2")))

df = pd.read_csv(args.results)
if set(df["probe"]) != {"logreg"}:
    raise SystemExit(f"{args.results}: expected probe logreg, found {sorted(set(df['probe']))}")
if "mode" in df.columns:          # numeric_only / cat_only feed the type-combination figure
    df = df[df["mode"] == "combined"]
df = df[df["dataset"].isin(["mimic", "hancock", LUAD_DATASET]) & df["dim"].isin(args.dims)].copy()
df.loc[df["dataset"] == LUAD_DATASET, "dataset"] = "luad"
df["method"] = df["method"].map(METHOD_NAMES).fillna(df["method"])
present = set(df["method"])
methods = args.methods or [m for m in METHOD_NAMES.values() if m in present]
missing = [m for m in methods if m not in present]
if missing:
    raise SystemExit(f"methods not in {args.results}: {missing}")
df = df[df["method"].isin(methods)]

# median AP per (dataset, target, method, dim) over splits x runs
med = df.groupby(["dataset", "target", "method", "dim"])["average_precision"].median()
pos_ratio = df.groupby(["dataset", "target"])["test_pos_ratio"].mean()

# Supervised TabICL reference: median test AP over splits per (dataset, target).
tabicl = pd.read_csv(args.tabicl)
tabicl.loc[tabicl["dataset"] == LUAD_DATASET, "dataset"] = "luad"
tabicl_ref = tabicl.groupby(["dataset", "target"])["average_precision"].median()
missing_ref = set(pos_ratio.index) - set(tabicl_ref.index)
if missing_ref:
    raise SystemExit(f"no TabICL reference in {args.tabicl} for {sorted(missing_ref)}")

# ---------------------------------------------------------------------------
# Panel a: targets on which each method has the strictly best best-across-dim median AP.
# ---------------------------------------------------------------------------
best = med.groupby(["dataset", "target", "method"]).max().unstack("method")[methods]
top = best.max(axis=1)
winners = best.eq(top, axis=0)
unique = winners.sum(axis=1) == 1
above = top > tabicl_ref.reindex(best.index)
wins = {m: int((winners[m] & unique).sum()) for m in methods}
wins_above = {m: int((winners[m] & unique & above).sum()) for m in methods}

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
panels = [  # (dataset, target, panel key, title)
    ("mimic", "Aplasia", "b", "MIMIC-IV: Aplasia"),
    ("mimic", "Neutropenic Fever", "c", "MIMIC-IV: Neutropenic fever"),
    ("hancock", "Recurrence", "d", "HANCOCK: Recurrence"),
    ("hancock", "Survival", "e", "HANCOCK: Survival"),
    ("hancock", "RFS Event", "f", "HANCOCK: Recurrence-free \nsurvival event"),
    ("luad", "Disease Free Status", "g", "TCGA-LUAD: Disease-free status"),
    ("luad", "DSS Status", "h", "TCGA-LUAD: Disease-specific \nsurvival"),
    ("luad", "Progression Free Status", "i", "TCGA-LUAD: Progression-free status"),
]
mosaic = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]
fig, axes = plt.subplot_mosaic(mosaic, figsize=(16, 12), layout="constrained")

offset = transforms.ScaledTranslation(-36 / 72, 27 / 72, fig.dpi_scale_trans)
labelfontsize = 20
titlefontsize = 20
ticklabelsize = 16
legendfontsize = 16


def panel_label(ax, key):
    ax.text(0.0, 1.0, key, transform=ax.transAxes + offset, fontsize=labelfontsize,
            fontweight="bold")


# Panel a: one bar per method.
ax = axes["a"]
x = np.arange(len(methods))
ax.bar(x, [wins[m] for m in methods], width=0.85, color=[palette[m] for m in methods])
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=ticklabelsize - 2, rotation=30, ha="right",
                   rotation_mode="anchor")
ax.set_ylabel("Number of targets with \nbest median score", fontsize=labelfontsize)
ax.tick_params(axis="y", labelsize=ticklabelsize)
ax.yaxis.get_major_locator().set_params(integer=True)
ax.set_title("Results aggregated over \ntargets and embedding sizes", fontsize=titlefontsize)
panel_label(ax, "a")

# Per-target boxplot panels.
WIN_LW = 2.5   # line width of the winning box (outline, whiskers, median)
YLABEL_PANELS = {"b", "d", "g"}   # first target panel of each row
for dataset, target, key, title in panels:
    ax = axes[key]
    sub = df[(df["dataset"] == dataset) & (df["target"] == target)]
    sns.boxplot(data=sub, x="dim", y="average_precision", hue="method", hue_order=methods,
                palette=palette, dodge=True, gap=0.2, legend=False, showfliers=False, ax=ax)
    ax.axhline(pos_ratio[(dataset, target)], color="black", linestyle="--", linewidth=2)
    ax.axhline(tabicl_ref[(dataset, target)], color="firebrick", linestyle="--", linewidth=2)
    if unique[(dataset, target)]:   # thick outline, whiskers and median for the winning box
        win_m = winners.loc[(dataset, target)].idxmax()
        win_d = med[(dataset, target, win_m)].idxmax()
        width = 0.8 / len(methods)   # seaborn's dodge: hue boxes share 0.8 of each x slot
        xpos = sorted(sub["dim"].unique()).index(win_d) - 0.4 + width * (methods.index(win_m) + 0.5)
        x0, x1 = xpos - width / 2, xpos + width / 2
        box = [p for p in ax.patches
               if x0 - 1e-6 <= p.get_path().vertices[:, 0].min() and
               p.get_path().vertices[:, 0].max() <= x1 + 1e-6]
        assert len(box) == 1, (dataset, target, len(box))
        box[0].set_linewidth(WIN_LW)
        box[0].set_zorder(box[0].get_zorder() + 1)
        for ln in ax.lines:   # whiskers, caps, median of that box (axhlines span 0..1)
            xd = np.asarray(ln.get_xdata(), dtype=float)
            if xd.size and x0 - 1e-6 <= xd.min() and xd.max() <= x1 + 1e-6:
                ln.set_linewidth(WIN_LW)
                ln.set_zorder(ln.get_zorder() + 1)
    ax.set_xlabel("Embedding size", fontsize=labelfontsize)
    ax.set_ylabel("Average precision" if key in YLABEL_PANELS else "", fontsize=labelfontsize)
    ax.tick_params(axis="both", labelsize=ticklabelsize)
    ax.set_title(title, fontsize=titlefontsize)
    panel_label(ax, key)

# Shared legend at the top: methods (colour) and the reference lines.
handles = [Patch(facecolor=palette[m], edgecolor="none", label=m) for m in methods]
handles += [
    Line2D([], [], color="black", linestyle="--", linewidth=2, label="Positive class ratio"),
    Line2D([], [], color="firebrick", linestyle="--", linewidth=2,
           label="TabICL (in-context prediction sees labels)"),
    Patch(facecolor="white", edgecolor="black", linewidth=WIN_LW,
          label="Best median score per target"),
]
legend = fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 1.04),
                    ncol=(len(handles) + 1) // 2, fontsize=legendfontsize, frameon=True,
                    fancybox=False)

os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
fig.savefig(args.output, bbox_inches="tight", bbox_extra_artists=[legend])
print(f"Saved figure to {args.output}")
print(pd.DataFrame({"wins": wins, "wins_above_tabicl": wins_above}).to_string())
