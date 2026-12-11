"""Generate transductive POME embeddings for the HANCOCK, MIMIC and LUAD datasets.

For each dataset the graph-format input (rows = variables, columns = samples plus a
final ``type`` column) is fed to a :class:`pome.gnn_embedding.Embedder`. Every
(dimension, run) combination is trained from scratch with a deterministic seed and
the resulting sample / variable / bin embeddings are written to
``data/embeddings_pome/{DATASET}/embeddings/`` using the ``{LABEL}_{kind}_{dim}_{run}.tsv``
naming convention. POME is used with its own defaults (GraphSAGE layers in this
transductive mode, since 2026-12-11); the published embeddings under ``data/embeddings`` are
not touched.

Run from the project root with the POME-enabled environment (conda env ``torch``):

    python scripts/generate_embeddings.py
    python scripts/generate_embeddings.py --datasets hancock luad --dims 16 32

Layer-type ablation (``--layer-type GCN|GAT``, POME's ``layer_type`` option; outputs default to
``data/embeddings_pome_{gcn,gat}``):

    sbatch --export=PYTHONHASHSEED=0 \
        container/submit.sh scripts/generate_embeddings.py --datasets hancock --dims 16 32 64 \
        --runs 10 --layer-type GAT
"""

import argparse
import os
from pathlib import Path

import pandas as pd

# --- Configuration -----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DATASETS = PROJECT_ROOT / "data" / "input_datasets"
EMBEDDINGS_ROOT = PROJECT_ROOT / "data" / "embeddings_pome"

# POME embedder hyperparameters (mirror the reference transductive pipeline).
NA_ENCODING = -99.0
INFORMATIVE_NAS = []
DEFAULT_EPOCHS = 2000
DEFAULT_DIMS = (16,)
DEFAULT_RUNS = 10

# dataset key -> (input graph file, output label, output directory name)
DATASETS = {
    "hancock": ("hancock_wo_targets_graph.tsv", "HANCOCK", "HANCOCK"),
    "mimic": ("mimic_aggregated_wo_targets.tsv", "MIMIC", "MIMIC"),
    "luad": ("TCGA_LUAD_wo_targets_graph.tsv", "TCGA_LUAD", "TCGA_LUAD"),
}


def resolve_device(requested: str) -> str:
    """Return a usable torch device, falling back to CPU when CUDA is absent."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    print("  [warn] CUDA unavailable, falling back to CPU")
    return "cpu"


def embed_dataset(key: str, dims, n_runs: int, epochs: int, device: str,
                  overwrite: bool, embeddings_root: Path = EMBEDDINGS_ROOT,
                  embedder_kwargs: dict = None) -> None:
    from pome.gnn_embedding import Embedder, make_deterministic

    file_name, label, out_name = DATASETS[key]
    in_path = INPUT_DATASETS / file_name
    out_dir = embeddings_root / out_name / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path, index_col=0, sep="\t")
    print(f"[{label}] loaded {in_path.name}  (variables={df.shape[0]}, "
          f"columns={df.shape[1]})")

    for dim in dims:
        for run in range(n_runs):
            paths = {
                kind: out_dir / f"{label}_{kind}_{dim}_{run}.tsv"
                for kind in ("samples", "variables", "bins")
            }
            if not overwrite and all(p.exists() for p in paths.values()):
                print(f"  [skip] {label} dim {dim} run {run}")
                continue

            print(f"  [run]  {label} dim {dim} run {run}")
            make_deterministic(run)
            embedder = Embedder(
                embedding_dimension=dim,
                epochs=epochs,
                na_encoding=NA_ENCODING,
                informative_nas=INFORMATIVE_NAS,
                device=device,
                **(embedder_kwargs or {}),
            )
            embedder.fit(df.copy())

            sample_df, var_df, bin_df, _ = embedder.get_embeddings()
            sample_df.to_csv(paths["samples"], sep="\t", index=True)
            var_df.to_csv(paths["variables"], sep="\t", index=True)
            bin_df.to_csv(paths["bins"], sep="\t", index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                        default=list(DATASETS))
    parser.add_argument("--dims", nargs="+", type=int, default=list(DEFAULT_DIMS),
                        help=f"embedding dimensions (default: {list(DEFAULT_DIMS)})")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS,
                        help=f"runs per dimension, seeded 0..runs-1 "
                             f"(default: {DEFAULT_RUNS})")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help=f"training epochs (default: {DEFAULT_EPOCHS})")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="compute device (default: cuda, falls back to cpu)")
    parser.add_argument("--embeddings-root", type=Path, default=None,
                        help="output root; files go to <root>/<DATASET>/embeddings/ "
                             "(default: data/embeddings_pome, or data/embeddings_pome_{gcn,gat} "
                             "with --layer-type)")
    parser.add_argument("--layer-type", default=None, choices=["GCN", "GAT"],
                        help="layer-type ablation: replace POME's default layer (GraphSAGE in "
                             "transductive mode) by GCN or GAT (default: POME's own layer)")
    parser.add_argument("--overwrite", action="store_true",
                        help="recompute and overwrite existing embedding files")
    args = parser.parse_args()
    embedder_kwargs = {}
    if args.layer_type is not None:
        if os.environ.get("PYTHONHASHSEED") in (None, "random"):
            raise SystemExit("Set PYTHONHASHSEED=0 (POME fits differ across processes otherwise).")
        embedder_kwargs = {"layer_type": args.layer_type}
    if args.embeddings_root is None:
        args.embeddings_root = (EMBEDDINGS_ROOT if args.layer_type is None else
                                EMBEDDINGS_ROOT.with_name(f"embeddings_pome_{args.layer_type.lower()}"))

    device = resolve_device(args.device)
    print(f"Input datasets: {INPUT_DATASETS}")
    print(f"Embeddings root: {args.embeddings_root}")
    print(f"Datasets: {args.datasets} | dims: {args.dims} | runs: {args.runs} | "
          f"epochs: {args.epochs} | device: {device} | "
          f"layer: {args.layer_type or 'POME default (SAGE)'}")

    for key in args.datasets:
        embed_dataset(key, args.dims, args.runs, args.epochs, device,
                      args.overwrite, args.embeddings_root, embedder_kwargs)


if __name__ == "__main__":
    main()
