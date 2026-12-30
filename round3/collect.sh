#!/usr/bin/env bash
set -eu -o pipefail
python round3/prepare.py
sha256sum -c lock.sha256
g++ -O3 -std=c++17 -ffp-contract=off round3/collect.cpp -o round3/build/collect
seq 0 15 | xargs -P "${JOBS:-7}" -I @ bash -c 'round3/build/collect $((@*5000)) 5000 > round3/data/part_@.raw 2>round3/data/part_@.log'
cat round3/data/part_*.log
