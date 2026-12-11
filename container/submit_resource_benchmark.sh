#!/bin/bash
#
# Submit the POME resource benchmark of Fig. S7 (scripts/benchmark_pome_resources.py): runtime and
# peak memory over a samples x variables grid, POME defaults with 2000 epochs and d = 32, POME's
# embedding mode (enable_imputation=False), 20 % MCAR missingness, 3 seeds per configuration, for
# both efficient="runtime" and efficient="memory". One job per configuration, mode and seed.
#
#   container/submit_resource_benchmark.sh                 # all parts
#   PARTS="gpu cpu" container/submit_resource_benchmark.sh # subset of: gpu gpu_mem cpu missing missing_mem
#   DRY=1 container/submit_resource_benchmark.sh           # print the sbatch commands only
#   IMPUTE=1 container/submit_resource_benchmark.sh        # earlier variant: imputation included
#                                                          # (enable_imputation=True), into runs/
#
# Parts:
#   gpu      samples {1k,2k,5k,10k,20k,50k} x variables {10,25,50,100,200,400} on one H200
#            (32 cores, 192 GB host RAM, 141 GB GPU), efficient="runtime"
#   gpu_mem  the same grid on the H200 with efficient="memory"
#   cpu      the same samples x variables grid on the CPU partition (48 cores, one NUMA domain -- the
#            smallest single-node CPU job Helma allows -- and 93.6 GB host RAM; tables beyond ~4.5M
#            observed entries exceed that memory)
#   missing  10k samples x all variables at 50 % missingness on the H200, to check that the cost
#            follows the number of observed entries rather than the table size (efficient="runtime")
#   missing_mem  the same with efficient="memory"
#
# Configurations whose result CSV already exists (same config and seed) are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PARTS="${PARTS:-gpu gpu_mem cpu missing missing_mem}"
SEEDS="${SEEDS:-0 1 2}"
EPOCHS=2000
DIM=32
if [[ -n "${IMPUTE:-}" ]]; then TASK=imp; IMP=(--impute); OUT=output/resource_benchmark/runs; JOB=rb
else                          TASK=emb; IMP=();         OUT=output/resource_benchmark/runs_emb; JOB=rbe; fi

submit() {  # part device samples variables missing seed efficient
    local part=$1 dev=$2 n=$3 p=$4 m=$5 seed=$6 eff=${7:-runtime}
    local tag=""; [[ $eff == memory ]] && tag=_mem
    if compgen -G "$OUT/n${n}_p${p}_m${m}_e${EPOCHS}_d${DIM}_${TASK}_${dev}${tag}_capNone_s${seed}_*.csv" >/dev/null; then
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
               --efficient $eff --seed $seed --device $dev --out-dir $OUT)
    if [[ -n "${DRY:-}" ]]; then echo "${cmd[*]}"; else echo "$("${cmd[@]}") $part n=$n p=$p m=$m seed=$seed"; fi
}

for part in $PARTS; do
    for seed in $SEEDS; do
        case $part in
        gpu)     for n in 1000 2000 5000 10000 20000 50000; do for p in 10 25 50 100 200 400; do
                     submit gpu cuda $n $p 0.2 $seed; done; done ;;
        gpu_mem) for n in 1000 2000 5000 10000 20000 50000; do for p in 10 25 50 100 200 400; do
                     submit gpu_mem cuda $n $p 0.2 $seed memory; done; done ;;
        cpu)     for n in 1000 2000 5000 10000 20000 50000; do for p in 10 25 50 100 200 400; do
                     submit cpu cpu $n $p 0.2 $seed; done; done ;;
        missing) for p in 10 25 50 100 200 400; do
                     submit missing cuda 10000 $p 0.5 $seed; done ;;
        missing_mem) for p in 10 25 50 100 200 400; do
                     submit missing_mem cuda 10000 $p 0.5 $seed memory; done ;;
        *) echo "unknown part $part" >&2; exit 1 ;;
        esac
    done
done
