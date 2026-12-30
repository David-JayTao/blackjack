#!/usr/bin/env bash
set -euo pipefail
phase=$1 base=$2 total=$3 size=$4 tag=$5
shift 5
dir=round4/results/$tag
mkdir -p "$dir"
job() {
    local first=$1
    shift
    local count=$((total-first))
    (( count>size )) && count=$size
    if [[ ! -s $dir/$first.csv ]]; then
        round4/build/exp "$phase" "$base" "$first" "$count" "$@" \
            > "$dir/$first.tmp" 2>"$dir/$first.drop" || return
        mv "$dir/$first.tmp" "$dir/$first.csv"
    fi
}
export phase base total size dir
export -f job
seq 0 "$size" "$((total-1))" | xargs -P "${JOBS:-6}" -I __FIRST__ bash -c 'job "$@"' _ __FIRST__ "$@"
cat "$dir"/*.csv > "round4/results/$tag.csv"
cat "$dir"/*.drop > "round4/results/$tag.drop"

