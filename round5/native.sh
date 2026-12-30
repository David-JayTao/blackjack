#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$1
count=$2
shift 2
dir=round5/results/$tag
mkdir -p "$dir"
export dir count
export BJ_NATIVE_SEED=${BJ_NATIVE_SEED:-1330000000}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
seq 0 96 "$((count-1))" | xargs -P "${JOBS:-4}" -I __FIRST__ bash -c '
    set -e
    start=$1
    shift
    n=$((count-start))
    if ((n>96)); then n=96; fi
    if [[ ! -s $dir/$start.csv ]]; then
        python -m round5.check native --seed "$BJ_NATIVE_SEED" --first "$start" --count "$n" --arms "$@" >"$dir/$start.tmp" 2>"$dir/$start.drop"
        mv "$dir/$start.tmp" "$dir/$start.csv"
    fi
' _ __FIRST__ "$@"
cat "$dir"/*.csv >"$dir.csv"
cat "$dir"/*.drop >"$dir.drop"
python -m round5.report native "$dir.csv"

