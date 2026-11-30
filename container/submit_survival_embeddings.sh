#!/bin/bash
# Submit the inductive POME embeddings of the HANCOCK adjuvant-therapy use case
# (scripts/generate_survival_embeddings.py): one GPU job per embedding size.
#
#   container/submit_survival_embeddings.sh [--dims "16 32 64"] [--time 03:00:00] [--dry-run]
#
# PYTHONHASHSEED=0 is passed with sbatch --export (as in submit_pome_modes.sh),
# so the fits are bit-reproducible across jobs. Afterwards (CPU):
#   container/run.sh scripts/generate_survival_results.py
#   container/run.sh scripts/generate_survival_figure.py
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIMS="16 32 64"; TIME="03:00:00"; DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dims) DIMS="$2"; shift 2 ;;
        --time) TIME="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
for d in $DIMS; do
    cmd=(sbatch --job-name="surv_ind_d$d" --time="$TIME" --export=PYTHONHASHSEED=0
         "$REPO/container/submit.sh" scripts/generate_survival_embeddings.py --dims "$d")
    if [[ $DRY == 1 ]]; then echo "${cmd[@]}"; else "${cmd[@]}"; fi
done
