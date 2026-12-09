#!/usr/bin/env python
"""Per-dataset imputation violins, one figure per embedding size and missingness mechanism.

The violin panels of the main imputation figure (``scripts/generate_imputation_figure.py``,
panels b-d and f-h) without the average-rank panels: a 2 x 3 grid with categorical per-variable
balanced accuracy (top) and per-variable range-normalized MAE (bottom), one column per dataset
(HANCOCK, MIMIC-IV, TCGA-LUAD). Each violin pools all missingness ratios (5 ratios x 10 runs);
brackets are Mann-Whitney tests of POME against each competitor. Tools, data selection and
completeness check are those of ``scripts/generate_mechanism_imputation_figure.py`` (no Mean/Mode).

Input: ``data/imputation_mechanisms_results.csv``.
Output: ``output/imputation_mechanisms/imputation_violins_{dim}_{mechanism}.{pdf,png}`` (9 figures)
plus ``..._metric_distributions.csv`` behind each.

    python scripts/generate_mechanism_imputation_violins.py
    python scripts/generate_mechanism_imputation_violins.py --dims 32 --mechanisms mnar
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from generate_mechanism_imputation_figure import OUT_DIR, RESULTS, cohort_frames  # noqa: E402
from pome_evaluation.imputation_analysis import _build_metric_distributions  # noqa: E402
from pome_evaluation.imputation_plotting import plot_imputation_violins  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64], choices=[16, 32, 64])
    p.add_argument("--mechanisms", nargs="+", default=["mcar", "mar", "mnar"],
                   choices=["mcar", "mar", "mnar"])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    res = pd.read_csv(args.results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for dim in args.dims:
        for mech in args.mechanisms:
            frames, missing = cohort_frames(res, dim, mech)
            if frames is None:
                print(f"[skip] dim={dim} {mech}: incomplete results ({'; '.join(missing)})")
                continue
            distributions = _build_metric_distributions(frames)
            stem = args.out_dir / f"imputation_violins_{dim}_{mech}"
            distributions.to_csv(f"{stem}_metric_distributions.csv", index=False)
            fig, _ = plot_imputation_violins(distributions, output_path=f"{stem}.pdf")
            plt.close(fig)
            written += 1
            print(f"[done] {stem}.pdf")
    print(f"{written} figure(s) written to {args.out_dir}")


if __name__ == "__main__":
    main()
