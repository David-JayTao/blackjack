#!/usr/bin/env bash
# Run from the isolated repo. Resume at complete chunks.
set -euo pipefail
mkdir -p round4/data round4/results
export OPENBLAS_NUM_THREADS=1
chunk() {
    local base=$1 first=$2 count=$3 future=$4 flex=$5
    local stem=round4/data/${base}_${first}_${flex}
    [[ -s $stem.bin ]] && return 0
    /usr/bin/time -f 'seconds=%e cpu=%P max_rss_kib=%M' \
        round4/build/exp train "$base" "$first" "$count" "$future" "$flex" \
        >"$stem.tmp" 2>"$stem.log"
    mv "$stem.tmp" "$stem.bin"
}
export -f chunk
# Same driving behavior and RNG in both continuation arms.
if [[ ${1:-primary} == primary ]]; then
    for start in $(seq 0 2500 57500); do echo "900000000 $start 2500 3 1"; done
    for start in $(seq 10000 2500 12500); do echo "910000000 $start 2500 3 1"; done
else
    for start in $(seq 0 2500 57500); do echo "900000000 $start 2500 3 0"; done
fi | xargs -n5 -P "${JOBS:-6}" bash -c 'chunk "$@"' _

