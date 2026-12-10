#!/usr/bin/env python
"""Analyse the POME imputation ablations (scripts/generate_imputation_ablation_runs.py).

Every variant imputes the same 50 masked files per dataset (5 missingness ratios x 10 masking
runs) as the paired reference ``sage`` (POME's imputation default since 2026-12-10, GraphSAGE layers,
re-run in the same pipeline): the layer types GAT (``default``, the former default) and GCN, and the
``sage_*`` variants of the other ablations. For
each dataset and variant the per-file differences variant - default are summarised:

  numeric      normalized MAE (``nmae_cont``; lower is better -> positive delta = worse)
  categorical  per-variable balanced accuracy (``bacc_cat``; higher is better -> negative delta = worse)

with their mean, 95 % t-interval, number of files the variant is better on, and a two-sided
Wilcoxon signed-rank test (Benjamini-Hochberg over the variants within dataset x metric).
MissForest / KNN (same masked files) are listed for orientation.

Inputs:  data/{DATASET}_imputation_z_bins_15_abl_{variant}.csv   (generate_imputation_results.py
         --discretization z --bins 15 --dims 64 --pome-suffix _abl_{variant})
Outputs: output/imputation_ablations/
           summary.csv          one row per dataset x variant x metric (paired stats vs default)
           by_ratio.csv         mean metric per dataset x variant x missingness ratio (+ baselines)
           imputation_ablations.pdf/.png   mean paired difference +- 95 % CI per variant

Usage:  container/run.sh scripts/analyze_imputation_ablations.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from generate_imputation_ablation_runs import VARIANTS, output_suffix  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "output" / "imputation_ablations"
DATASETS = [("HANCOCK", "HANCOCK"), ("TCGA_LUAD", "TCGA-LUAD"), ("MIMIC", "MIMIC-IV")]
METRICS = [("nmae_cont", "numeric nMAE", "lower"), ("bacc_cat", "categorical balanced accuracy", "higher")]
BASELINES = ["MissForest", "KNN"]
REFERENCE = "sage"   # POME's imputation default (GraphSAGE layers)
LABELS = {
    "default": "GAT layers",
    "gcn": "GCN layers",
    "sage_samp_learn_spectral": "sample enc.: learnable, spectral init",
    "sage_samp_learn_spectral_regemb": "   + head on sample embeddings",
    "sage_samp_fixed_random": "sample enc.: fixed, random init",
    "sage_samp_fixed_random_regemb": "   + head on sample embeddings",
    "sage_samp_learn_random": "sample enc.: learnable, random init",
    "sage_samp_learn_random_regemb": "   + head on sample embeddings",
    "sage_unshared_bins": "per-variable numeric bins",
    "sage_reg_embedding": "regression head on sample embeddings",
}
# Plot order (top to bottom) = LABELS order, grouped by ablation; each *_regemb directly below its base.
ORDER = list(LABELS)
ANALYSED = [REFERENCE] + ORDER
INK, INK_2, GRID = "#1f1f1e", "#5f5e5a", "#d9d8d4"
ACCENT = "#2a78d6"


def load():
    frames = []
    for label, _ in DATASETS:
        for variant in ANALYSED:
            path = DATA_ROOT / f"{label}_imputation_z_bins_15{output_suffix(variant)}.csv"
            if not path.exists():
                print(f"[warn] missing {path.relative_to(PROJECT_ROOT)}")
                continue
            df = pd.read_csv(path, index_col=0)
            pome = df[(df["tool"] == "POME") & (df["dim"] == 64)].assign(variant=variant)
            frames.append(pome.assign(dataset=label))
            if variant == REFERENCE:
                frames.append(df[df["tool"].isin(BASELINES)]
                              .assign(variant=lambda d: d["tool"], dataset=label))
    if not frames:
        raise SystemExit("No ablation results found.")
    return pd.concat(frames, ignore_index=True)


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        order = np.argsort(p[ok])
        ranked = p[ok][order] * ok.sum() / (np.arange(ok.sum()) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
        q_ok = np.empty_like(ranked)
        q_ok[order] = ranked
        q[ok] = q_ok
    return q


def paired_summary(df):
    rows = []
    for label, _ in DATASETS:
        ref = df[(df["dataset"] == label) & (df["variant"] == REFERENCE)].set_index(
            ["run", "na_ratio"])
        if ref.empty:
            continue
        for variant in ORDER:
            var = df[(df["dataset"] == label) & (df["variant"] == variant)].set_index(
                ["run", "na_ratio"])
            if var.empty:
                continue
            for metric, _, better in METRICS:
                joined = pd.concat([ref[metric].rename("ref"), var[metric].rename("var")],
                                   axis=1, join="inner").dropna()
                diff = (joined["var"] - joined["ref"]).to_numpy()
                n = len(diff)
                mean = diff.mean() if n else np.nan
                half = (stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
                        if n > 1 else np.nan)
                p = (stats.wilcoxon(diff).pvalue if n > 1 and np.any(diff != 0) else
                     (1.0 if n > 1 else np.nan))
                wins = int(((diff < 0) if better == "lower" else (diff > 0)).sum())
                rows.append(dict(dataset=label, variant=variant, group=VARIANTS[variant][0],
                                 metric=metric, n_files=n, default_mean=joined["ref"].mean(),
                                 variant_mean=joined["var"].mean(), delta_mean=mean,
                                 ci_low=mean - half, ci_high=mean + half,
                                 rel_delta=mean / joined["ref"].mean() if n else np.nan,
                                 variant_better=wins, wilcoxon_p=p))
    out = pd.DataFrame(rows)
    out["q_bh"] = np.nan
    for _, idx in out.groupby(["dataset", "metric"]).groups.items():
        out.loc[idx, "q_bh"] = bh(out.loc[idx, "wilcoxon_p"])
    return out


def plot(summary, path):
    datasets = [d for d in DATASETS if d[0] in set(summary["dataset"])]
    variants = [v for v in ORDER if v in set(summary["variant"])]
    y = np.arange(len(variants))[::-1]
    fig, axes = plt.subplots(len(METRICS), len(datasets), sharey=True, squeeze=False,
                             figsize=(3.4 * len(datasets) + 2.2, 0.32 * len(variants) * 2 + 1.6))
    for r, (metric, name, better) in enumerate(METRICS):
        for c, (label, title) in enumerate(datasets):
            ax = axes[r, c]
            sub = summary[(summary["dataset"] == label) & (summary["metric"] == metric)]
            sub = sub.set_index("variant").reindex(variants)
            ax.axvline(0, color=INK_2, lw=1)
            for yi, (_, row) in zip(y, sub.iterrows()):
                if not np.isfinite(row["delta_mean"]):
                    continue
                sig = row["q_bh"] < 0.05
                ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=ACCENT, lw=2,
                        solid_capstyle="round")
                ax.plot(row["delta_mean"], yi, "o", ms=6, mec=ACCENT, mew=1.5,
                        mfc=ACCENT if sig else "white")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK_2)
            ax.tick_params(colors=INK_2, labelsize=8)
            if r == 0:
                ax.set_title(title, color=INK, fontsize=10)
            worse = "positive = worse" if better == "lower" else "negative = worse"
            ax.set_xlabel(f"Δ {name} vs default\n({worse})", color=INK_2, fontsize=8)
            if c == 0:
                ax.set_yticks(y)
                ax.set_yticklabels([LABELS[v] for v in variants], color=INK, fontsize=8)
    fig.text(0.01, 0.005, "Mean paired difference over the 50 masked files, 95% t-interval; "
             "filled = Wilcoxon BH q < 0.05.", color=INK_2, fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    by_ratio = (df.groupby(["dataset", "variant", "na_ratio"])
                .agg(nmae_mean=("nmae_cont", "mean"), nmae_sd=("nmae_cont", "std"),
                     bacc_mean=("bacc_cat", "mean"), bacc_sd=("bacc_cat", "std"),
                     runs=("run", "nunique")).reset_index())
    by_ratio.to_csv(OUT_DIR / "by_ratio.csv", index=False)
    summary = paired_summary(df)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)
    overall = (df.groupby(["dataset", "variant"])[["nmae_cont", "bacc_cat"]].mean()
               .unstack("dataset"))
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(overall)
        print(summary[["dataset", "variant", "metric", "delta_mean", "ci_low", "ci_high",
                       "variant_better", "q_bh"]].to_string(index=False))
    plot(summary, OUT_DIR / "imputation_ablations")
    print(f"Wrote {OUT_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
