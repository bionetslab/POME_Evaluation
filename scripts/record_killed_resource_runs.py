#!/usr/bin/env python
"""Record resource-benchmark jobs that Slurm killed for exceeding their host-memory limit (Fig. S7).

A job killed by the cgroup memory limit (state OUT_OF_MEMORY) cannot write its own result row, so
``scripts/benchmark_pome_resources.py`` leaves no CSV for it. This script asks ``sacct`` for all
``rb_<part>_n<samples>_p<variables>_s<seed>`` jobs (named by ``container/submit_resource_benchmark.sh``)
in state OUT_OF_MEMORY and writes one row per job with ``status = host_oom`` into the same run
directory, using the benchmark's file-name scheme, so that the figure can mark these cells as OOM.
Existing rows are left alone; a configuration that later succeeded keeps its ``ok`` row as well.

Run on the login node (needs sacct, not the container; sacct only filters by state with an end time):
    python3 scripts/record_killed_resource_runs.py --since 2026-12-03
"""
import argparse
import csv
import re
import subprocess
from pathlib import Path

PARTS = {"gpu": ("cuda", 0.2), "cpu": ("cpu", 0.2), "missing": ("cuda", 0.5)}
NAME = re.compile(r"^rb_(gpu|cpu|missing)_n(\d+)_p(\d+)_s(\d+)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", required=True, help="sacct start date, e.g. 2026-12-03")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--out-dir", type=Path, default=Path("output/resource_benchmark/runs"))
    args = ap.parse_args()

    out = subprocess.run(["sacct", "-n", "-X", "-P", "-S", args.since, "-E", "now", "-s", "OOM",
                          "-o", "JobID,JobName,State,NodeList,ReqMem,Elapsed"],
                         check=True, capture_output=True, text=True).stdout
    written = 0
    for line in out.splitlines():
        job, name, state, node, reqmem, elapsed = line.split("|")
        m = NAME.match(name)
        if not m or not state.startswith("OUT_OF_MEMORY"):
            continue
        part, n, p, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        device, missing = PARTS[part]
        path = args.out_dir / (f"n{n}_p{p}_m{missing}_e{args.epochs}_d{args.dim}_imp_{device}"
                               f"_capNone_s{seed}_{job}.csv")
        if path.exists():
            continue
        row = dict(samples=n, variables=p, missing=missing, epochs=args.epochs, dim=args.dim,
                   impute=True, gpu_cap_gb="", seed=seed, device=device, host=node, slurm_job=job,
                   status="host_oom",
                   error=f"killed by Slurm: {state}, job memory limit {reqmem}, after {elapsed}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerow(row)
        written += 1
        print(f"{job} {name}: {state} -> {path.name}")
    print(f"wrote {written} host_oom rows")


if __name__ == "__main__":
    main()
