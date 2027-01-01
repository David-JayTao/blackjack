#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
python="${BJ6_PYTHON:-python}"
sandbox="${BJ6_RUNTIME:-$HOME/bj6-runtime}"
mkdir -p round6/logs
job(){
    local p=$1
    shift
    echo "$(date -Is) start $p"
    "$python" -u -m round6.run "$p" --sandbox "$sandbox" "$@" 2>&1 | tee -a "round6/logs/$p.log"
    echo "$(date -Is) complete $p"
}
smoke(){
    "$python" -m round6.probe --sandbox "$sandbox" --count 30
    "$python" -m round6.tests --sandbox "$sandbox"
}
benchmark(){
    local arm
    for arm in Flex Quint-HR Cloud; do
        "$python" -m round6.runtime "$arm" --sandbox "$sandbox" --games 30
    done
    "$python" -m round6.coverage --sandbox "$sandbox" --games 24
}
cases(){
    "$python" -m round6.cases --sandbox "$sandbox" --jobs 2
    "$python" -m round6.module_cases --sandbox "$sandbox" --jobs 2
    "$python" -m round6.cases --sandbox "$sandbox" --extend --jobs 2
    "$python" -m round6.cases --sandbox "$sandbox" --final-leaders --jobs 2
    "$python" -m round6.cases --sandbox "$sandbox" --final-trailers --jobs 2
    "$python" -m round6.module_cases --sandbox "$sandbox" --extend --jobs 2
    "$python" -m round6.audit_cases --sandbox "$sandbox" --jobs 2
    "$python" -m round6.audit_modules --sandbox "$sandbox" --jobs 2
}
case "${1:-all}" in
  smoke) smoke ;;
  benchmark) benchmark ;;
  cases) cases ;;
  primary)
    job e3 --count 5000 --chunk 80 --jobs "${BJ6_MAIN_JOBS:-8}"
    job e2 --count 1000 --chunk 40 --jobs "${BJ6_MAIN_JOBS:-8}"
    job e1 --count 5000 --chunk 40 --jobs "${BJ6_MAIN_JOBS:-8}"
    job native --count 120 --chunk 24 --jobs "${BJ6_MAIN_JOBS:-8}"
    ;;
  league)
    job swiss_pair --count 184 --chunk 1 --jobs "${BJ6_LEAGUE_JOBS:-7}"
    job swiss_joint --count 40 --chunk 1 --jobs "${BJ6_LEAGUE_JOBS:-7}"
    job swiss_sens --count 16 --chunk 1 --jobs "${BJ6_LEAGUE_JOBS:-7}"
    ;;
  extensions)
    job abl --count 16 --chunk 4 --jobs "${BJ6_EXT_JOBS:-3}"
    job abl_holdout --count 100 --chunk 5 --jobs "${BJ6_EXT_JOBS:-3}"
    job ood --count 36 --chunk 6 --jobs "${BJ6_EXT_JOBS:-3}"
    ;;
  supplements)
    job abl_combo --count 12 --chunk 4 --jobs "${BJ6_SUP_JOBS:-2}"
    job generalize --count 144 --chunk 16 --jobs "${BJ6_SUP_JOBS:-2}"
    ;;
  report)
    "$python" -m round6.watch --once
    ;;
  all)
    smoke
    benchmark
    job pilot --count 24 --chunk 8 --jobs "${BJ6_MAIN_JOBS:-8}"
    "$python" -m round6.analyze power
    bash round6/run_all.sh primary &
    main=$!
    bash round6/run_all.sh league &
    league=$!
    bash round6/run_all.sh extensions &
    ext=$!
    bash round6/run_all.sh supplements &
    sup=$!
    cases &
    ends=$!
    "$python" -m round6.watch &
    reports=$!
    wait "$main"
    wait "$league"
    wait "$ext"
    wait "$sup"
    wait "$ends"
    wait "$reports"
    ;;
  *) echo "usage: run_all.sh [all|smoke|benchmark|cases|primary|league|extensions|supplements|report]" >&2; exit 2 ;;
esac

