#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
printf '%s\n' 'mc 17' 'dd 17' 'tab 17' 'mc 29' 'dd 29' 'mc 43' 'dd 43' | xargs -P "${JOBS:-6}" -n2 bash -c 'python -u round3/train.py "$1" "$2" > "round3/results/$1$2.log"' _
