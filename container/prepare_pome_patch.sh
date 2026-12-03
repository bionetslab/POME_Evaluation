#!/bin/bash
#
# Build a patched POME copy for an analysis that needs options POME itself does not have:
# the POME commit named in patches/<NAME>.patch ("# Base: POME main <commit>"), exported from
# $POME_REPO (default ~/Projects/POME.git; its working tree and branches are not touched), plus
# that patch.
#
#   container/prepare_pome_patch.sh pome_imputation_ablations   # -> build/pome_imputation_ablations
#   container/prepare_pome_patch.sh pome_inductive_stopping     # -> build/pome_inductive_stopping
#   OUT=/some/dir container/prepare_pome_patch.sh <NAME>
#
#   pome_imputation_ablations  layer type, sample encodings, shared bins, regressor input
#                              (scripts/generate_imputation_ablation_runs.py)
#   pome_inductive_stopping    CV stopping signals for the stopping-criterion analysis, Fig. S5
#                              (generate_inductive_stopping_ablation.py --cv-trace,
#                              inductive_stopping_criteria_ablation.py)
#
# Then run with POME_REPO pointing to the copy, e.g.
#   sbatch --export=PYTHONHASHSEED=0,POME_REPO=$PWD/build/pome_imputation_ablations \
#       container/submit.sh scripts/generate_imputation_ablation_runs.py --datasets HANCOCK --variants gcn
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:?usage: $0 <patch name in patches/, e.g. pome_imputation_ablations>}"
NAME="${NAME%.patch}"
PATCH="$REPO/patches/$NAME.patch"
[[ -f "$PATCH" ]] || { echo "no $PATCH" >&2; exit 1; }
POME_REPO="${POME_REPO:-$HOME/Projects/POME.git}"
OUT="${OUT:-$REPO/build/$NAME}"

BASE=$(sed -n 's/^# Base: POME main \([0-9a-f]\{7,\}\).*/\1/p' "$PATCH")
[[ -n "$BASE" ]] || { echo "no base commit in $PATCH" >&2; exit 1; }
git -C "$POME_REPO" cat-file -e "$BASE^{commit}" || { echo "$BASE not in $POME_REPO" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"
git -C "$POME_REPO" archive "$BASE" | tar -x -C "$OUT"
# $OUT lies inside this repo, where `git apply` would silently skip every path outside the
# current subdirectory; a throwaway repo in $OUT makes it apply relative to $OUT.
# Committing the base snapshot first also lets us verify that the patch changed something.
git -C "$OUT" init -q
git -C "$OUT" add -A
git -C "$OUT" -c user.name=build -c user.email=build@localhost commit -qm base
(cd "$OUT" && git apply --whitespace=nowarn "$PATCH")
if git -C "$OUT" diff --quiet; then echo "patch not applied" >&2; exit 1; fi
rm -rf "$OUT/.git"
echo "$BASE + $(basename "$PATCH")" > "$OUT/PATCH_BUILD"
echo ">> POME $BASE + $NAME.patch -> $OUT"
