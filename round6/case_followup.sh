#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python="${BJ6_PYTHON:-python}"
sandbox="${BJ6_RUNTIME:-$HOME/bj6-runtime}"
"$python" -m round6.cases --sandbox "$sandbox" --final-leaders --jobs 2
"$python" -m round6.cases --sandbox "$sandbox" --final-trailers --jobs 2
"$python" -m round6.audit_cases --sandbox "$sandbox" --jobs 2
