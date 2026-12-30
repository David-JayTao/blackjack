#!/usr/bin/env bash
set -euo pipefail
name=${1:-Flex}
dir="round4/results/native_$name"
mkdir -p "$dir"
export name dir
export OPENBLAS_NUM_THREADS=1
seq 0 120 839 | xargs -P "${JOBS:-6}" -I @ bash -c '
    set -e
    i=$1
    if [[ ! -f $dir/$i.csv ]]; then
      python -m round4.check native "$name" "$i" 120 >"$dir/$i.tmp" 2>"$dir/$i.drop"
      mv "$dir/$i.tmp" "$dir/$i.csv"
    fi
' _ @
cat "$dir"/*.csv >"$dir.csv"
cat "$dir"/*.drop >"$dir.drop"
python -m round4.report "$dir.csv"

