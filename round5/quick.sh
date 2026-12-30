#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-verify}" in
  verify)
    bash round5/build.sh
    round5/build/sim states 1260000000 0 2400 >round5/data/states.csv
    python -m round5.parity
    python -m round5.check replay --arms Flex FlexMLP --count 240
    python -m round5.clean
    ;;
  dev)
    bash round5/build.sh
    bash round5/batch.sh desk 1280000000 24000 1200 desk_dev Flex FlexMLP Lite 111 M4 Seed17 Seed29 Seed43 Ensemble Agree Weighted
    python -m round5.report desk round5/results/desk_dev.csv
    ;;
  final)
    bash round5/build.sh
    sha256sum -c round5/results/final_lock.sha256
    bash round5/batch.sh league 1320000000 1200 12 league_final Flex FlexMLP Blend Ensemble Lite 111 M4
    python -m round5.report league round5/results/league_final.csv
    ;;
  collect)
    bash round5/build.sh
    bash round5/batch.sh train 1240000000 40000 2000 retrain 3
    bash round5/batch.sh train 1250000000 6000 1000 validate 3
    ;;
  *) echo "usage: bash round5/quick.sh [verify|dev|final|collect]" >&2; exit 2 ;;
esac

