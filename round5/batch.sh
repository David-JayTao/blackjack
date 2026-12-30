#!/usr/bin/env bash
# One CSV or binary shard per independent seed block. A failed process cannot mark it complete.
set -euo pipefail
cd "$(dirname "$0")/.."
phase=$1 base=$2 total=$3 size=$4 tag=$5
shift 5
dir=round5/results/$tag
ext=csv
if [[ $phase == train ]]; then dir=round5/data/$tag; ext=bin; fi
mkdir -p "$dir"
batch() {
    local first=$1
    shift
    local count=$((total-first))
    if ((count>size)); then count=$size; fi
    if [[ ! -s $dir/$first.$ext ]]; then
        round5/build/sim "$phase" "$base" "$first" "$count" "$@" >"$dir/$first.tmp" 2>"$dir/$first.drop" || return
        mv "$dir/$first.tmp" "$dir/$first.$ext"
    fi
}
export phase base total size dir ext
export -f batch
seq 0 "$size" "$((total-1))" | xargs -P "${JOBS:-6}" -I __FIRST__ bash -c 'batch "$@"' _ __FIRST__ "$@"
if [[ $ext == csv ]]; then cat "$dir"/*.csv >"$dir.csv"; fi
cat "$dir"/*.drop >"$dir.drop"

