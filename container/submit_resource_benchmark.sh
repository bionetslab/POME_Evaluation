#!/bin/bash
#
# Submit the POME resource benchmark of Fig. S7 (scripts/benchmark_pome_resources.py): runtime and
# peak memory over a samples x variables grid, POME defaults with 2000 epochs and d = 32, POME's
# embedding mode (enable_imputation=False, i.e. GraphSAGE layers), 20 % MCAR missingness, 3 seeds
# per configuration. One job per configuration and seed.
#
#   container/submit_resource_benchmark.sh                 # all parts
#   PARTS="gpu cpu" container/submit_resource_benchmark.sh # subset of: gpu cpu missing
#   DRY=1 container/submit_resource_benchmark.sh           # print the sbatch commands only
#   IMPUTE=1 container/submit_resource_benchmark.sh        # earlier variant: imputation included
#                                                          # (enable_imputation=True), into runs/
#
# Parts:
#   gpu      samples {1k,2k,5k,10k,20k,50k} x variables {10,25,50,100,200,400} on one H200
#            (32 cores, 192 GB host RAM, 141 GB GPU)
#   cpu      the same samples x variables grid on the CPU partition (48 cores, one NUMA domain -- the
#            smallest single-node CPU job Helma allows -- and 93.6 GB host RAM; Slurm kills jobs
#            that exceed it, see scripts/record_killed_resource_runs.py)
#   missing  10k samples x all variables at 50 % missingness on the H200, to check that the cost
#            follows the number of observed entries rather than the table size
#
# Configurations whose result CSV already exists (same config and seed) are skipped, so results of
# an earlier POME must be removed from the run directory before a rerun.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PARTS="${PARTS:-gpu cpu missing}"
SEEDS="${SEEDS:-0 1 2}"
EPOCHS=2000
DIM=32
if [[ -n "${IMPUTE:-}" ]]; then TASK=imp; IMP=(--impute); OUT=output/resource_benchmark/runs; JOB=rb
else                          TASK=emb; IMP=();         OUT=output/resource_benchmark/runs_emb; JOB=rbe; fi

submit() {  # part device samples variables missing seed
    local part=$1 dev=$2 n=$3 p=$4 m=$5 seed=$6
    if compgen -G "$OUT/n${n}_p${p}_m${m}_e${EPOCHS}_d${DIM}_${TASK}_${dev}_capNone_s${seed}_*.csv" >/dev/null; then
        return 0   # already done for this seed
    fi
    # Wall time from the number of observed entries (training cost is linear in it).
    local entries=$(python3 -c "print(int($n*$p*(1-$m)))")
    local t
    if [[ $dev == cuda ]]; then
        if   (( entries <= 500000 ));  then t=01:00:00
        elif (( entries <= 3000000 )); then t=04:00:00
        else                                t=12:00:00; fi
        res=(--partition=h200 --gres=gpu:h200:1)
    else
        if   (( entries <= 1000000 )); then t=04:00:00
        else                                t=12:00:00; fi
        res=(--partition=cpu --gres=none --cpus-per-task=48)
    fi
    local cmd=(sbatch --parsable --job-name="${JOB}_${part}_n${n}_p${p}_s${seed}" --time=$t "${res[@]}"
               --export=PYTHONHASHSEED=0 container/submit.sh scripts/benchmark_pome_resources.py
               --samples $n --variables $p --missing $m --epochs $EPOCHS --dim $DIM "${IMP[@]}"
               --seed $seed --device $dev --out-dir $OUT)
    if [[ -n "${DRY:-}" ]]; then echo "${cmd[*]}"; else echo "$("${cmd[@]}") $part n=$n p=$p m=$m seed=$seed"; fi
}

for part in $PARTS; do
    for seed in $SEEDS; do
        case $part in
        gpu)     for n in 1000 2000 5000 10000 20000 50000; do for p in 10 25 50 100 200 400; do
                     submit gpu cuda $n $p 0.2 $seed; done; done ;;
        cpu)     for n in 1000 2000 5000 10000 20000 50000; do for p in 10 25 50 100 200 400; do
                     submit cpu cpu $n $p 0.2 $seed; done; done ;;
        missing) for p in 10 25 50 100 200 400; do
                     submit missing cuda 10000 $p 0.5 $seed; done ;;
        *) echo "unknown part $part" >&2; exit 1 ;;
        esac
    done
done
