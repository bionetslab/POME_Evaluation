#!/usr/bin/env python
"""Fig. S7: runtime and memory of POME over the number of samples and of variables.

Reads the one-row CSVs of ``scripts/benchmark_pome_resources.py`` (submitted by
``container/submit_resource_benchmark.sh``; POME defaults in embedding mode, i.e.
``enable_imputation=False`` (GAT layer), 2000 epochs, d = 32, 20 % MCAR missingness unless stated)
from ``output/resource_benchmark/runs_emb`` and draws, for both ``efficient`` modes of ``Embedder``
(``"runtime"``: all negative edges precomputed, the default; ``"memory"``: negatives drawn per epoch)

  a, b H200 GPU, efficient="runtime": median embedding time and peak GPU memory per
       samples x variables cell (median over seeds; "OOM" where the GPU ran out of memory)
  c, d the same with efficient="memory"
  e    CPU only (48 cores), efficient="runtime": median embedding time
  f    peak GPU memory vs. number of observed entries (20 % and 50 % missingness), one linear fit
       per mode

a, c and e share one colour scale, as do b and d. Embedding time = ``fit_total_time_s``
(spectral init, graph construction, training, post-training AUC; minus ``regressor_time_s`` for
runs with imputation). Peak host RAM (``maxrss_gb``) is reported in the summary CSV but not
plotted. The simulation of the data is excluded. Peak GPU memory = the largest per-stage peak of
memory *reserved* by the PyTorch allocator, i.e. what the process holds on the device.

Outputs (output/resource_benchmark/): resource_benchmark.pdf/.png, resource_benchmark_runs.csv
(all runs, one row each), resource_benchmark_summary.csv (median per configuration) and
resource_benchmark_fits.csv (coefficients of the memory fits).

    container/run.sh scripts/plot_supplement_resource_benchmark.py
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"axes.labelsize": 16, "axes.titlesize": 17, "xtick.labelsize": 13, "ytick.labelsize": 13})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = PROJECT_ROOT / "output" / "resource_benchmark" / "runs_emb"
MODES = {"runtime": 'efficient="runtime"', "memory": 'efficient="memory"'}
OUT_DIR = PROJECT_ROOT / "output" / "resource_benchmark"


def load_runs(run_dir: Path) -> pd.DataFrame:
    files = sorted(run_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"no benchmark results in {run_dir}")
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    runs = runs[runs["gpu_cap_gb"].isna()]  # capped runs are not part of the figure
    runs["efficient"] = runs["efficient"].fillna("runtime") if "efficient" in runs else "runtime"
    reg = runs["regressor_time_s"].fillna(0.0) if "regressor_time_s" in runs else 0.0
    imp = runs["impute_time_s"].fillna(0.0) if "impute_time_s" in runs else 0.0
    runs["embedding_s"] = runs["fit_total_time_s"] - reg
    runs["imputation_s"] = reg + imp
    gpu_cols = [c for c in runs.columns if c.endswith("_gpu_reserved_gb")]
    runs["peak_gpu_gb"] = runs[gpu_cols].max(axis=1) if gpu_cols else np.nan
    runs["peak_ram_gb"] = runs["maxrss_gb"]
    return runs


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["efficient", "device", "missing", "samples", "variables"]
    ok = runs[runs["status"] == "ok"]
    summ = (ok.groupby(keys)[["observed_entries", "embedding_s", "imputation_s", "peak_gpu_gb", "peak_ram_gb"]]
            .median().reset_index())
    n_ok = ok.groupby(keys).size().rename("n_ok")
    status = runs.groupby(keys)["status"].agg(lambda s: ",".join(sorted(set(s)))).rename("status")
    all_cfg = runs.groupby(keys).size().rename("n_runs")
    summ = (pd.concat([all_cfg, n_ok, status], axis=1).reset_index()
            .merge(summ, on=keys, how="left"))
    summ["n_ok"] = summ["n_ok"].fillna(0).astype(int)
    return summ


def heatmap(ax, summ, value, title, fmt, cmap, device="cuda", efficient="runtime", vlim=None):
    """Log-colour heatmap over samples x variables; ``vlim`` = (min, max) shares the colour scale."""
    gpu = summ[(summ["device"] == device) & (summ["missing"] == 0.2) & (summ["efficient"] == efficient)]
    rows = sorted(gpu["samples"].unique())
    cols = sorted(gpu["variables"].unique())
    grid = gpu.pivot(index="samples", columns="variables", values=value).reindex(index=rows, columns=cols)
    stat = gpu.pivot(index="samples", columns="variables", values="status").reindex(index=rows, columns=cols)
    data = np.log10(grid.astype(float).values)
    lo, hi = np.log10(vlim) if vlim else (np.nanmin(data), np.nanmax(data))
    im = ax.imshow(data, cmap=cmap, aspect="auto", origin="lower", vmin=lo, vmax=hi)
    for i, n in enumerate(rows):
        for j, p in enumerate(cols):
            v = grid.loc[n, p]
            if pd.notna(v):
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=13,
                        color="black" if data[i, j] > (lo + hi) / 2 else "white")
            else:
                s = stat.loc[n, p]
                ax.text(j, i, "OOM" if isinstance(s, str) and "oom" in s else "-",
                        ha="center", va="center", fontsize=13, color="0.3")
    ax.set_xticks(range(len(cols)), [str(c) for c in cols])
    ax.set_yticks(range(len(rows)), [f"{r:,}" for r in rows])
    ax.set_xlabel("Variables")
    ax.set_ylabel("Samples")
    ax.set_title(title)
    return im


def fmt_time(s):
    return f"{s:.0f}s" if s < 60 else (f"{s / 60:.0f}m" if s < 3600 else f"{s / 3600:.1f}h")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    runs = load_runs(args.run_dir)
    summ = summarize(runs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out_dir / "resource_benchmark_runs.csv", index=False)
    summ.to_csv(args.out_dir / "resource_benchmark_summary.csv", index=False)

    fig, axes = plt.subplot_mosaic([["a", "b"], ["c", "d"], ["e", "f"]], figsize=(13, 15),
                                   layout="constrained")
    # a, c, e share one time scale and b, d one memory scale, so modes and devices compare directly
    main = summ[summ["missing"] == 0.2]
    tlim = (main["embedding_s"].min(), main["embedding_s"].max())
    g = main.loc[main["device"] == "cuda", "peak_gpu_gb"]
    mlim = (g.min(), g.max())
    for (kt, km), eff in [(("a", "b"), "runtime"), (("c", "d"), "memory")]:
        heatmap(axes[kt], summ, "embedding_s", f"Embedding time, GPU, {MODES[eff]}", fmt_time,
                "viridis", efficient=eff, vlim=tlim)
        heatmap(axes[km], summ, "peak_gpu_gb", f"Peak GPU memory (GB), {MODES[eff]}",
                lambda v: f"{v:.1f}", "magma", efficient=eff, vlim=mlim)
    heatmap(axes["e"], summ, "embedding_s", f"Embedding time, CPU, {MODES['runtime']}", fmt_time,
            "viridis", device="cpu", vlim=tlim)

    fits = []
    ok = summ[(summ["n_ok"] > 0) & (summ["device"] == "cuda")]
    # f: peak GPU memory vs observed entries, one linear fit per mode
    ax = axes["f"]
    for eff, color in [("runtime", "C0"), ("memory", "C3")]:
        g = ok[ok["efficient"] == eff]
        if g.empty:
            continue
        for miss, marker, fill in [(0.2, "o", color), (0.5, "s", "none")]:
            d = g[g["missing"] == miss]
            ax.scatter(d["observed_entries"] / 1e6, d["peak_gpu_gb"], marker=marker, s=26,
                       facecolors=fill, edgecolors=color,
                       label=f"{MODES[eff]}, {int(miss * 100)} % missing")
        slope, intercept = np.polyfit(g["observed_entries"], g["peak_gpu_gb"], 1)
        fits.append(dict(quantity="peak_gpu_gb", device="cuda", efficient=eff, model="linear",
                         intercept=intercept, slope=slope))
        xs = np.linspace(0, g["observed_entries"].max() * 1.05, 50)  # only over the mode's own data
        ax.plot(xs / 1e6, intercept + slope * xs, color=color, lw=1, ls="--")
        # slope written next to its line instead of in the legend: right of the steep runtime
        # line's end, below the middle of the flatter memory line
        label = f"{slope * 1e6:.1f} KB $\\times$ #observed entries"
        if eff == "runtime":
            ax.text(xs[-1] / 1e6 + 0.4, intercept + slope * xs[-1], label, ha="left", va="center",
                    color=color, fontsize=12)
        else:
            xm = xs[-1] * 0.55
            ax.text(xm / 1e6, intercept + slope * xm - 12, label, ha="left", va="top", color=color,
                    fontsize=12)
    ax.set_xlabel("Observed entries ($\\times 10^6$)"); ax.set_ylabel("Peak GPU memory (GB)")
    ax.set_title("GPU memory vs. observed entries"); ax.legend(fontsize=11, loc="lower right")

    for key, ax in axes.items():
        ax.text(-0.14, 1.04, key, transform=ax.transAxes, fontsize=26, fontweight="bold")
    pd.DataFrame(fits).to_csv(args.out_dir / "resource_benchmark_fits.csv", index=False)
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"resource_benchmark.{ext}", dpi=200)
    print(summ.to_string())
    print(pd.DataFrame(fits).to_string())
    print(f"wrote {args.out_dir}/resource_benchmark.pdf")


if __name__ == "__main__":
    main()
