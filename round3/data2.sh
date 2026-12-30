set -eu -o pipefail
g++ -O3 -std=c++17 -ffp-contract=off -march=native round3/gen_targets.cpp -o round3/build/gen_targets
seq 0 15 | xargs -P "${JOBS:-7}" -I @ bash -c 'round3/build/gen_targets $((@*10000)) 10000 > round3/data/target_@.raw 2>round3/data/target_@.log'
cat round3/data/target_*.log
