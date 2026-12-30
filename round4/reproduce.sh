#!/usr/bin/env bash
# From the checkout root. New workspace, original exports and results retained.
set -euo pipefail
phase=${1:-verify}
export JOBS=${JOBS:-6}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "Workspace retained at $work"
git archive ad56c39 | tar -x -C "$work"
mkdir -p "$work"/round4/{build,results}
cp -a round3 "$work/"
cp round4/*.{cpp,py,sh,sha256,txt} "$work/round4/"
cp -a round4/models round4/agent "$work/round4/"
cd "$work"
sha256sum -c round3/base.sha256
python round3/prepare.py
g++ -O3 -std=c++17 -march=native -ffp-contract=off round4/experiment.cpp -o round4/build/exp
g++ -O3 -std=c++17 -march=native -ffp-contract=off -DR3_TRACE round4/experiment.cpp -o round4/build/trace
(cd round4/agent && sha256sum -c ../tree.sha256)
case $phase in
    verify)
        python -m round4.check trace tree
        python -m round4.clean
        ;;
    final)
        bash round4/evaluate.sh league 1000000000 600 12 league_final Flex lite U tree
        python -m round4.report round4/results/league_final.csv
        bash round4/native.sh tree
        ;;
    collect)
        bash round4/collect.sh
        bash round4/collect.sh control
        python -m round4.data_audit
        ;;
    *)
        echo "Usage: bash round4/reproduce.sh [verify|final|collect]" >&2
        exit 2
        ;;
esac

