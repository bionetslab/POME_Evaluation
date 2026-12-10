#!/usr/bin/env python
"""Inductive-mode ablation: GNN layer type inside POME (GAT = POME vs GCN vs SAGEConv).

Same setting as the inductive probing figure (``scripts/plot_inductive_linear_probing.py``): POME in
inductive mode with its defaults (early stopping on the smoothed held-out link AUC of a 3-fold
sample-holdout CV within the 2000-epoch budget; unseen test samples embedded by ``transform()``
with zero input), fitted on each of the 10 train splits with 5 seeds (runs 0-4) per embedding size
16/32/64; logistic-regression and MLP probes fitted on the train-split embedding and scored on the
test split (``scripts/linear_probe_inductive_embeddings.py``). Only the GNN layer differs.

One figure per probe (logistic regression, MLP), each a 3 x 3 mosaic: panel a (identical in both)
= number of targets (of 8) on which a layer has the strictly best median AP (best over embedding
sizes; filled bar = logistic regression, empty = MLP); panels b-i = one per target, boxes of the
test AP over the 10 splits x 5 runs per embedding size and layer for that figure's probe. Stars:
two-sided Wilcoxon signed-rank tests of each layer vs GAT, paired by (split, run) (n = 50,
BH-corrected per probe over targets x sizes x layers; non-significant not marked); bracket and
stars green where GAT (POME) is better, red where the other layer is better. All tests are in the
_tests.csv.

Inputs:
  GAT       output/linear_probing/inductive_{logreg,mlp}_probing_results.csv (POME rows, runs 0-4;
            embeddings output/inductive_pome)
  GCN/SAGE  output/linear_probing/layer_type/inductive_{probe}_probing_results_{gcn,sage}.csv
            from embeddings output/inductive_pome_{gcn,sage} of
              sbatch --export=PYTHONHASHSEED=0,POME_REPO=$PWD/build/pome_imputation_ablations \\
                container/submit.sh scripts/generate_inductive_embeddings.py --methods pome \\
                --datasets $DS --dims 16 32 64 --runs 5 --layer-type {GCN,SAGE} --log-tag {gcn,sage}_$DS
            (patched POME: container/prepare_pome_patch.sh pome_imputation_ablations), probed by
              for L in gcn sage; do for P in logreg mlp; do
                container/run.sh scripts/linear_probe_inductive_embeddings.py --methods pome \\
                  --emb-root output/inductive_pome_$L --probe $P --jobs 32 \\
                  --output output/linear_probing/layer_type/inductive_${P}_probing_results_$L.csv
              done; done
  TabICL    output/linear_probing/inductive_tabicl_reference.csv
  Epochs    output/inductive_pome{,_gcn,_sage}/pome/tuned_epochs*.csv (epochs chosen by early stopping)

Outputs: output/inductive_ablation_layer_type_{logreg,mlp}.{pdf,png},
         output/inductive_ablation_layer_type_tests.csv,
         output/inductive_ablation_layer_type_summary.csv (median AP per probe/target/size/layer and
         median selected epochs)

Usage:   container/run.sh scripts/plot_ablation_layer_type_inductive.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as transforms  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from pome_evaluation.ablation_plotting import POME_COLOR, VARIANT_COLORS, _bh  # noqa: E402
from pome_evaluation.imputation_plotting import (POME_BETTER_COLOR, POME_WORSE_COLOR,  # noqa: E402
                                                 DirectionalAnnotator)

PROBE_DIR = PROJECT_ROOT / "output" / "linear_probing"
LUAD = "luad_noleak"
PROBES = {"logreg": "Logistic regression", "mlp": "MLP"}
LAYERS = {"GAT": "GAT (POME)", "GCN": "GCN", "SAGE": "SAGEConv"}
COLORS = {"GAT": POME_COLOR, "GCN": VARIANT_COLORS[0], "SAGE": VARIANT_COLORS[1]}
EMB_ROOTS = {"GAT": "inductive_pome", "GCN": "inductive_pome_gcn", "SAGE": "inductive_pome_sage"}
RUNS = range(5)
DIMS = [16, 32, 64]
OUT = PROJECT_ROOT / "output" / "inductive_ablation_layer_type.pdf"
PANELS = [  # (dataset, target, panel key, title) as in plot_inductive_linear_probing.py
    ("mimic", "Aplasia", "b", "MIMIC-IV: Aplasia"),
    ("mimic", "Neutropenic Fever", "c", "MIMIC-IV: Neutropenic fever"),
    ("hancock", "Recurrence", "d", "HANCOCK: Recurrence"),
    ("hancock", "Survival", "e", "HANCOCK: Survival"),
    ("hancock", "RFS Event", "f", "HANCOCK: Recurrence-free \nsurvival event"),
    (LUAD, "Disease Free Status", "g", "TCGA-LUAD: Disease-free status"),
    (LUAD, "DSS Status", "h", "TCGA-LUAD: Disease-specific \nsurvival"),
    (LUAD, "Progression Free Status", "i", "TCGA-LUAD: Progression-free status"),
]
KEYS = ["dataset", "target", "dim", "split", "run"]


def load(probe):
    frames = []
    for layer in LAYERS:
        path = (PROBE_DIR / f"inductive_{probe}_probing_results.csv" if layer == "GAT" else
                PROBE_DIR / "layer_type" / f"inductive_{probe}_probing_results_{layer.lower()}.csv")
        df = pd.read_csv(path)
        df = df[(df["method"] == "POME") & (df["mode"] == "combined") & df["run"].isin(RUNS)
                & df["dim"].isin(DIMS)]
        frames.append(df.assign(layer=layer, probe=probe))
    df = pd.concat(frames, ignore_index=True)
    counts = df.groupby(["layer", "dataset", "target", "dim"]).size()
    if counts.nunique() != 1 or len(counts) != len(LAYERS) * len(PANELS) * len(DIMS):
        raise SystemExit(f"{probe}: incomplete probing results\n{counts.unstack('layer')}")
    return df


def paired_tests(df):
    rows = []
    for probe, sub in df.groupby("probe"):
        ref = sub[sub["layer"] == "GAT"].set_index(KEYS)["average_precision"]
        block = []
        for layer in ("GCN", "SAGE"):
            var = sub[sub["layer"] == layer].set_index(KEYS)["average_precision"]
            joined = pd.concat([ref.rename("ref"), var.rename("var")], axis=1, join="inner")
            for (dataset, target, dim), g in joined.groupby(level=[0, 1, 2]):
                diff = (g["var"] - g["ref"]).to_numpy()
                p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                block.append(dict(probe=probe, dataset=dataset, target=target, dim=dim,
                                  layer=layer, n=len(diff), median_ref=g["ref"].median(),
                                  median=g["var"].median(), delta_mean=diff.mean(), p=p))
        block = pd.DataFrame(block)
        block["q_bh"] = _bh(block["p"])
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def selected_epochs():
    frames = []
    for layer, root in EMB_ROOTS.items():
        for path in sorted((PROJECT_ROOT / "output" / root / "pome").glob("tuned_epochs*.csv")):
            df = pd.read_csv(path)
            df = df[(df.get("mode", "combined") == "combined") & df["run"].isin(RUNS)
                    & df["dim"].isin(DIMS)]
            frames.append(df.assign(layer=layer))
    if not frames:
        return None
    ep = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["layer", "dataset", "split", "dim", "run"], keep="last")
    return ep.groupby(["layer", "dataset", "dim"]).agg(
        n_fits=("run", "size"), median_epochs=("optimal_epochs", "median"),
        median_seconds=("seconds", "median"))


def plot_probe(df, tests, wins, layers, probe):
    """One figure for one probe: panel a (wins, both probes) + one box panel per target."""
    out = OUT.with_name(f"{OUT.stem}_{probe}.pdf")
    mosaic = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]
    fig, axes = plt.subplot_mosaic(mosaic, figsize=(16, 12), layout="constrained")
    offset = transforms.ScaledTranslation(-36 / 72, 27 / 72, fig.dpi_scale_trans)
    label_fs, title_fs, tick_fs, legend_fs = 20, 20, 16, 16

    def panel_label(ax, key):
        ax.text(0.0, 1.0, key, transform=ax.transAxes + offset, fontsize=label_fs,
                fontweight="bold")

    ax = axes["a"]
    x = np.arange(len(layers))
    bw = 0.4
    for i, pr in enumerate(PROBES):
        colors = [COLORS[lay] for lay in layers]
        ax.bar(x + (i - 0.5) * bw, [wins[pr][lay] for lay in layers], width=bw * 0.9,
               color=colors if pr == "logreg" else "white", edgecolor=colors, linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels([LAYERS[lay] for lay in layers], fontsize=tick_fs - 2, rotation=30,
                       ha="right", rotation_mode="anchor")
    ax.set_ylabel("Number of targets with \nbest median score", fontsize=label_fs)
    ax.tick_params(axis="y", labelsize=tick_fs)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_ylim(0, max(max(w.values()) for w in wins.values()) + 2)
    ax.set_title("Results aggregated over \ntargets and embedding sizes", fontsize=title_fs)
    ax.legend(handles=[Patch(facecolor="dimgray", edgecolor="dimgray", label=PROBES["logreg"]),
                       Patch(facecolor="white", edgecolor="dimgray", linewidth=2,
                             label=PROBES["mlp"])],
              loc="upper right", fontsize=tick_fs - 3, frameon=False)
    panel_label(ax, "a")

    sub = df[df["probe"] == probe]
    res_all = tests[tests["probe"] == probe]
    palette = {lay: COLORS[lay] for lay in layers}
    for dataset, target, key, title in PANELS:
        ax = axes[key]
        data = sub[(sub["dataset"] == dataset) & (sub["target"] == target)]
        sns.boxplot(data=data, x="dim", y="average_precision", hue="layer", order=DIMS,
                    hue_order=layers, palette=palette, ax=ax, linewidth=1, fliersize=2,
                    legend=False)
        res = res_all[(res_all["dataset"] == dataset) & (res_all["target"] == target)]
        pairs = [((r.dim, "GAT"), (r.dim, r.layer)) for r in res.itertuples()]
        colors = {(r.dim, r.layer): POME_BETTER_COLOR if r.delta_mean < 0 else POME_WORSE_COLOR
                  for r in res.itertuples()}
        annot = DirectionalAnnotator(ax, pairs, data=data, x="dim", y="average_precision",
                                     hue="layer", order=DIMS, hue_order=layers, verbose=False,
                                     pair_colors=colors)
        annot.configure(text_format="star", loc="inside", hide_non_significant=True,
                        fontsize=tick_fs - 2, line_height=0.01, line_width=1)
        annot.set_pvalues(res["q_bh"].tolist())
        annot.annotate()
        ax.set_xlabel("Embedding size", fontsize=label_fs)
        ax.set_ylabel("Average precision" if key in {"b", "d", "g"} else "",
                      fontsize=label_fs - 2)
        ax.tick_params(axis="both", labelsize=tick_fs)
        ax.set_title(title, fontsize=title_fs)
        panel_label(ax, key)

    handles = [Patch(facecolor=COLORS[lay], edgecolor="0.25", label=LAYERS[lay])
               for lay in layers]
    legend = fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 1.03),
                        ncol=len(handles), fontsize=legend_fs, frameon=True, fancybox=False,
                        title=f"GNN layer in POME (inductive mode), {PROBES[probe]} probe",
                        title_fontsize=legend_fs + 1)
    fig.savefig(out, bbox_inches="tight", bbox_extra_artists=[legend])
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", bbox_extra_artists=[legend], dpi=200)
    plt.close(fig)
    print(f"wrote {out.relative_to(PROJECT_ROOT)} (+ .png)")


def main():
    df = pd.concat([load(p) for p in PROBES], ignore_index=True)
    med = df.groupby(["probe", "dataset", "target", "layer", "dim"])["average_precision"].median()
    layers = list(LAYERS)

    tests = paired_tests(df)
    tests.to_csv(OUT.with_name(OUT.stem + "_tests.csv"), index=False, float_format="%.4g")
    summary = med.unstack("layer")[layers].reset_index()
    summary.to_csv(OUT.with_name(OUT.stem + "_summary.csv"), index=False, float_format="%.4f")
    epochs = selected_epochs()
    if epochs is not None:
        epochs.reset_index().to_csv(OUT.with_name(OUT.stem + "_epochs.csv"), index=False)

    # panel a: targets on which a layer has the strictly best best-over-dims median AP
    wins = {}
    for probe in PROBES:
        best = med[probe].groupby(["dataset", "target", "layer"]).max().unstack("layer")[layers]
        top = best.max(axis=1)
        winners = best.eq(top, axis=0)
        unique = winners.sum(axis=1) == 1
        wins[probe] = {lay: int((winners[lay] & unique).sum()) for lay in layers}

    for probe in PROBES:
        plot_probe(df, tests, wins, layers, probe)

    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(pd.DataFrame(wins).rename_axis("layer").to_string())
        print(summary.to_string(index=False, float_format="%.3f"))
        sig = tests[tests["q_bh"] < 0.05]
        print(f"\nsignificant vs GAT (q < 0.05): {len(sig)} of {len(tests)}")
        print(sig.to_string(index=False, float_format="%.3g"))
        if epochs is not None:
            print(epochs.unstack("layer").to_string())


if __name__ == "__main__":
    main()
