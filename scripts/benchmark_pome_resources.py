"""Runtime and memory of POME as a function of the number of samples and of variables (Fig. S7).

Simulates a mixed-type table with ``--samples`` samples and ``--variables`` variables (half numeric,
half categorical with 2-5 levels, latent-factor structure, MCAR missingness ``--missing``), fits
POME on it with its defaults (plus the given epochs, embedding size and ``--efficient`` mode) and,
with ``--impute``, imputes all missing entries (without it, POME's embedding mode,
``enable_imputation=False``). Records, per pipeline stage, wall time, peak host RAM (RSS) and peak GPU memory (torch
allocator: allocated and reserved). One configuration per process, so the peaks are not polluted
by earlier runs. Each run writes a one-row CSV into ``--out-dir``.

Stages (timed by wrapping Embedder methods):
  graph      Embedder.data_to_graph        (binning, graph + negative-edge construction)
  train      Embedder.train_gnn            (GNN link-prediction training, incl. tensor prep)
  roc        pome.utils.compute_roc        (post-training AUC/AP on all negatives, CPU)
  regressor  Embedder._fit_value_regressor (numeric regression head, imputation only)
  impute     Embedder.impute_all           (imputation only)
``fit_total`` covers the whole Embedder.fit call (spectral init included).

``--device cpu`` runs on the CPU only (torch uses the job's cores). With ``--gpu-mem-gb X`` the
PyTorch allocator is capped at X GB (torch.cuda.set_per_process_memory_fraction), emulating a
smaller GPU on a large one.

Usage: the whole grid via container/submit_resource_benchmark.sh; one configuration:
    sbatch --export=PYTHONHASHSEED=0 container/submit.sh scripts/benchmark_pome_resources.py \
        --samples 10000 --variables 100 --epochs 2000 --dim 32 --impute

Output: output/resource_benchmark/runs/<config>_<job>.csv (one row per run; status ok / oom /
host_oom / error). GPU peaks of ``fit_total`` only cover its last sub-stage; use the per-stage
maxima for the overall peak. Figure: scripts/plot_supplement_resource_benchmark.py.
"""
import argparse
import os
import resource
import socket
import threading
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pome.gnn_embedding as ge
from pome.gnn_embedding import Embedder, make_deterministic

NA = -99.0
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def simulate(n_samples, n_vars, missing, seed, n_factors=8):
    """Variables x samples frame (+ 'type' column) with latent-factor structure and MCAR NAs."""
    rng = np.random.default_rng(seed)
    n_num = n_vars // 2
    n_cat = n_vars - n_num
    Z = rng.standard_normal((n_samples, n_factors)).astype(np.float32)
    num = Z @ rng.standard_normal((n_factors, n_num)).astype(np.float32)
    num += rng.standard_normal(num.shape).astype(np.float32)
    num = num * rng.uniform(0.5, 50, n_num) + rng.uniform(-10, 100, n_num)
    levels = rng.integers(2, 6, n_cat)  # 2..5 categories
    cat = np.empty((n_samples, n_cat), dtype=np.float64)
    for j in range(n_cat):
        logits = Z @ rng.standard_normal((n_factors, levels[j])) + rng.gumbel(size=(n_samples, levels[j]))
        cat[:, j] = logits.argmax(axis=1)
    X = np.concatenate([num.astype(np.float64), cat], axis=1)
    X[rng.random(X.shape) < missing] = NA
    df = pd.DataFrame(X.T, index=[f"v{j}" for j in range(n_vars)],
                      columns=[f"s{i}" for i in range(n_samples)])
    df["type"] = ["numerical"] * n_num + ["cat"] * n_cat
    return df


class Monitor:
    """Tracks per-stage wall time, peak RSS (sampled) and peak CUDA memory."""

    def __init__(self, cuda):
        self.cuda = cuda
        self.stats = {}
        self._peak_rss = 0
        self._stop = False
        threading.Thread(target=self._sample, daemon=True).start()

    @staticmethod
    def rss():
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        return 0

    def _sample(self):
        while not self._stop:
            self._peak_rss = max(self._peak_rss, self.rss())
            time.sleep(0.05)

    def wrap(self, owner, name, stage):
        fn = getattr(owner, name)
        mon = self

        def wrapped(*a, **k):
            if mon.cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            mon._peak_rss = mon.rss()
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                if mon.cuda:
                    torch.cuda.synchronize()
                s = mon.stats.setdefault(stage, {})
                s["time_s"] = s.get("time_s", 0.0) + time.perf_counter() - t0
                s["rss_gb"] = max(s.get("rss_gb", 0.0), max(mon._peak_rss, mon.rss()) / 1e9)
                if mon.cuda:
                    s["gpu_alloc_gb"] = max(s.get("gpu_alloc_gb", 0.0),
                                            torch.cuda.max_memory_allocated() / 1e9)
                    s["gpu_reserved_gb"] = max(s.get("gpu_reserved_gb", 0.0),
                                               torch.cuda.max_memory_reserved() / 1e9)
                    s["gpu_alloc_end_gb"] = torch.cuda.memory_allocated() / 1e9
        setattr(owner, name, wrapped)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=int, required=True)
    p.add_argument("--variables", type=int, required=True)
    p.add_argument("--missing", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--impute", action="store_true",
                   help="enable_imputation=True and impute all NAs (default: embedding mode only)")
    p.add_argument("--efficient", choices=["runtime", "memory"], default="runtime",
                   help="Embedder(efficient=...): precomputed negatives vs. per-epoch sampling")
    p.add_argument("--gpu-mem-gb", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cuda", "cpu"], default=None,
                   help="default: cuda if available, else cpu")
    p.add_argument("--out-dir", default="output/resource_benchmark/runs")
    args = p.parse_args()

    cuda = torch.cuda.is_available() and args.device != "cpu"
    device = "cuda" if cuda else "cpu"
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9 if cuda else 0.0
    if cuda and args.gpu_mem_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb / gpu_total))

    mon = Monitor(cuda)
    mon.wrap(Embedder, "data_to_graph", "graph")
    mon.wrap(Embedder, "train_gnn", "train")
    mon.wrap(ge, "compute_roc", "roc")
    mon.wrap(Embedder, "_fit_value_regressor", "regressor")
    mon.wrap(Embedder, "impute_all", "impute")
    mon.wrap(Embedder, "fit", "fit_total")

    row = dict(samples=args.samples, variables=args.variables, missing=args.missing,
               epochs=args.epochs, dim=args.dim, impute=args.impute, gpu_cap_gb=args.gpu_mem_gb,
               seed=args.seed, efficient=args.efficient, device=device, threads=torch.get_num_threads(),
               alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), host=socket.gethostname(),
               gpu=torch.cuda.get_device_name(0) if cuda else "", gpu_total_gb=round(gpu_total, 1),
               torch=torch.__version__, slurm_job=os.environ.get("SLURM_JOB_ID", ""))
    t0 = time.perf_counter()
    df = simulate(args.samples, args.variables, args.missing, args.seed)
    row["simulate_s"] = time.perf_counter() - t0
    row["observed_entries"] = int((df.drop(columns="type").values != NA).sum())
    print(f">> simulated {df.shape[0]} vars x {df.shape[1] - 1} samples, "
          f"{row['observed_entries']:,} observed entries", flush=True)

    make_deterministic(args.seed)
    status = "ok"
    try:
        emb = Embedder(epochs=args.epochs, na_encoding=NA, embedding_dimension=args.dim,
                       device=device, enable_imputation=args.impute,
                       efficient=args.efficient)
        row["layer"] = emb._encoder_layer()
        emb.fit(df)
        emb.get_embeddings()
        if args.impute:
            imputed = emb.impute_all(na_value=NA)
            row["imputed_left_na"] = int((imputed.values == NA).sum())
    except torch.OutOfMemoryError as e:
        status = "oom"
        row["error"] = str(e).splitlines()[0][:300]
    except MemoryError as e:
        status = "host_oom"
        row["error"] = repr(e)[:300]
    except Exception as e:  # noqa: BLE001 - record and keep the row
        status = "error"
        row["error"] = repr(e)[:300]
        traceback.print_exc()
    row["status"] = status
    row["total_s"] = time.perf_counter() - t0
    row["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    for stage, s in mon.stats.items():
        for k, v in s.items():
            row[f"{stage}_{k}"] = round(v, 3)
    print(pd.Series(row).to_string(), flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = (f"n{args.samples}_p{args.variables}_m{args.missing}_e{args.epochs}_d{args.dim}"
            f"_{'imp' if args.impute else 'emb'}_{device}"
            f"{'_mem' if args.efficient == 'memory' else ''}"
            f"{'_xseg' if 'expandable' in os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '') else ''}"
            f"_cap{args.gpu_mem_gb}_s{args.seed}_{row['slurm_job'] or os.getpid()}.csv")
    pd.DataFrame([row]).to_csv(out / name, index=False)


if __name__ == "__main__":
    main()
