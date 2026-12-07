#!/bin/bash -l
#
# Submit the imputation runs of the MCAR/MAR/MNAR benchmark (inputs from
# scripts/generate_simulated_missingness.py) as independent Slurm jobs:
#
#   POME          one GPU job per dataset x mechanism (9), main setting z / 15 bins / d=32
#   baselines     one job: Mean/Mode, KNN, MissForest, AutoComplete (CPU, files in parallel)
#   HI-VAE        one job in hivae.sif (CPU, files in parallel)
#   TabImpute     GPU jobs in tabimpute.sif, one per dataset x mechanism
#   TabICL        GPU jobs in pome_eval.sif: one per dataset, MIMIC one per mechanism
#
# Every script skips files that already exist, so re-submitting only fills gaps.
# Afterwards (CPU, frontend):  container/run.sh scripts/generate_mechanism_imputation_results.py
#
#   container/submit_imputation_mechanisms.sh                   # submit all 25 jobs
#   DRY_RUN=1 container/submit_imputation_mechanisms.sh         # print the sbatch commands
#   PARTS="pome" DATASETS="MIMIC" container/submit_imputation_mechanisms.sh
#
# Env overrides: PARTS (pome baselines hivae tabimpute tabicl), DATASETS, MECHANISMS, DIMS (POME),
# TIME_POME / TIME_CPU / TIME_TABIMPUTE / TIME_TABICL (walltimes), JOBS (parallel files in CPU jobs),
# DRY_RUN (1 = echo only).

set -euo pipefail

SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT="$SETUP_DIR/submit.sh"
WS="${WS:-$(ws_find pome_eval 2>/dev/null || echo /hnvme/workspace/y105dc10-pome_eval)}"

PARTS="${PARTS:-pome baselines hivae tabimpute tabicl}"
DATASETS="${DATASETS:-HANCOCK TCGA_LUAD MIMIC}"
MECHANISMS="${MECHANISMS:-mcar mar mnar}"
DIMS="${DIMS:-32}"
TIME_POME="${TIME_POME:-24:00:00}"
TIME_CPU="${TIME_CPU:-24:00:00}"
TIME_TABIMPUTE="${TIME_TABIMPUTE:-12:00:00}"
TIME_TABICL="${TIME_TABICL:-06:00:00}"
JOBS="${JOBS:-8}"
DRY_RUN="${DRY_RUN:-0}"

# The older per-tool scripts take lower-case dataset keys.
keys=()
for d in $DATASETS; do
    case "$d" in
        HANCOCK) keys+=(hancock) ;; TCGA_LUAD) keys+=(luad) ;; MIMIC) keys+=(mimic) ;;
        *) echo "unknown dataset $d" >&2; exit 1 ;;
    esac
done

n=0
submit() {   # submit <description> <sbatch args...>
    local what="$1"; shift
    n=$((n + 1))
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "sbatch $*"
    else
        echo ">> [$n] $what"
        sbatch "$@"
    fi
}

for part in $PARTS; do
    case "$part" in
    pome)
        # PYTHONHASHSEED: POME fits differ across processes otherwise.
        for d in $DATASETS; do
            for m in $MECHANISMS; do
                submit "POME $d $m" --job-name="mech_pome_${d}_${m}" --time="$TIME_POME" \
                    --export=PYTHONHASHSEED=0 "$SUBMIT" src/pome_evaluation/impute_graph_based.py \
                    --datasets "$d" --mechanisms "$m" --discretizations z --bins 15 --dims $DIMS
            done
        done ;;
    baselines)
        submit "Mean/Mode, KNN, MissForest, AutoComplete" --job-name=mech_baselines \
            --time="$TIME_CPU" "$SUBMIT" scripts/impute_baselines.py \
            --datasets $DATASETS --mechanisms $MECHANISMS --jobs "$JOBS" ;;
    hivae)
        submit "HI-VAE" --job-name=mech_hivae --time="$TIME_CPU" \
            --export=POME_EVAL_SIF="$WS/containers/hivae.sif" "$SUBMIT" scripts/impute_hivae.py \
            --datasets "${keys[@]}" --mechanisms $MECHANISMS --jobs "$JOBS" ;;
    tabimpute)
        # ~3 h (HANCOCK, TCGA-LUAD) to ~5 h (MIMIC) per dataset x mechanism: one job each.
        for k in "${keys[@]}"; do
            for m in $MECHANISMS; do
                submit "TabImpute $k $m" --job-name="mech_tabimpute_${k}_${m}" --time="$TIME_TABIMPUTE" \
                    --export=POME_EVAL_SIF="$WS/containers/tabimpute.sif" "$SUBMIT" \
                    scripts/impute_tabimpute.py --datasets "$k" --mechanisms "$m"
            done
        done ;;
    tabicl)
        # ~2 min per MIMIC file vs <1 min for the others: split MIMIC by mechanism.
        for k in "${keys[@]}"; do
            if [[ "$k" == mimic ]]; then groups=($MECHANISMS); else groups=("$MECHANISMS"); fi
            for g in "${groups[@]}"; do
                submit "TabICL $k $g" --job-name="mech_tabicl_${k}_${g// /_}" --time="$TIME_TABICL" \
                    "$SUBMIT" scripts/impute_tabicl.py --datasets "$k" --mechanisms $g
            done
        done ;;
    *) echo "unknown part $part" >&2; exit 1 ;;
    esac
done

echo ">> ${n} job(s) $([[ "$DRY_RUN" == "1" ]] && echo listed || echo submitted)."
