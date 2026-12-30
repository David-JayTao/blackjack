set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
python -u round3/fit_targets.py wide 8 110 15 >round3/results/wide.log &
first=$!
python -u round3/fit_targets.py endbet 1 90 15 >round3/results/endbet.log &
second=$!
wait "$first"
wait "$second"
