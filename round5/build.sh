#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p round5/{build,results,data}
python round3/prepare.py
g++ -std=c++17 -O3 -march=native -ffp-contract=off round5/sim.cpp -o round5/build/sim.tmp
mv round5/build/sim.tmp round5/build/sim
g++ -std=c++17 -O3 -march=native -ffp-contract=off -DR3_TRACE round5/sim.cpp -o round5/build/trace.tmp
mv round5/build/trace.tmp round5/build/trace

