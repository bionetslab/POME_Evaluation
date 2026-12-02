#!/bin/bash
#
# Build the POME copy used by the imputation ablations (scripts/generate_imputation_ablation_runs.py):
# the POME commit named in patches/pome_imputation_ablations.patch, exported from $POME_REPO
# (default ~/Projects/POME.git; its working tree and branches are not touched), plus that patch,
# which adds the ablation options (layer_type GCN/SAGE, sample_encodings, sample_encoding_init,
# shared_bins, regressor_inputs; defaults = unchanged POME).
#
#   container/prepare_pome_ablation.sh            # -> build/pome_imputation_ablations (gitignored)
#   OUT=/some/dir container/prepare_pome_ablation.sh
#
# Then submit the jobs with POME_REPO pointing to the copy, e.g.
#   sbatch --export=PYTHONHASHSEED=0,POME_REPO=$PWD/build/pome_imputation_ablations \
#       container/submit.sh scripts/generate_imputation_ablation_runs.py --datasets HANCOCK --variants gcn
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH="$REPO/patches/pome_imputation_ablations.patch"
POME_REPO="${POME_REPO:-$HOME/Projects/POME.git}"
OUT="${OUT:-$REPO/build/pome_imputation_ablations}"

BASE=$(sed -n 's/^# Base: POME main \([0-9a-f]\{7,\}\).*/\1/p' "$PATCH")
[[ -n "$BASE" ]] || { echo "no base commit in $PATCH" >&2; exit 1; }
git -C "$POME_REPO" cat-file -e "$BASE^{commit}" || { echo "$BASE not in $POME_REPO" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"
git -C "$POME_REPO" archive "$BASE" | tar -x -C "$OUT"
# $OUT lies inside this repo, where `git apply` would silently skip every path outside the
# current subdirectory; a throwaway repo in $OUT makes it apply relative to $OUT.
git -C "$OUT" init -q
(cd "$OUT" && git apply --whitespace=nowarn "$PATCH")
rm -rf "$OUT/.git"
grep -q "regressor_inputs" "$OUT/src/pome/gnn_embedding.py" || { echo "patch not applied" >&2; exit 1; }
echo "$BASE + $(basename "$PATCH")" > "$OUT/ABLATION_BUILD"
echo ">> POME $BASE + ablation patch -> $OUT"
