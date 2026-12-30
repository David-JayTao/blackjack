#!/usr/bin/env bash
# Example from repo root: bash round3/reproduce.sh verify
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JOBS="${JOBS:-6}"
action="${1:-verify}"
here=$(cd "$(dirname "$0")" && pwd)
root="$(dirname "$here")"
cd "$root"
case "$action" in
    audit) python -m round3.audit; exit 0 ;;
    verify|replay|train) ;;
    *) echo 'Usage: bash round3/reproduce.sh [audit|verify|replay|train]'; exit 2 ;;
esac
sha256sum -c round3/base.sha256
sha256sum -c round3/pinned.sha256
work=$(mktemp -d "${TMPDIR:-/tmp}"/blackjack-repro-XXXXXXXX)
echo "Isolated working directory retained for inspection: $work"
while read -r digest name; do
    mkdir -p "$work/$(dirname "$name")"
    cp "$name" "$work/$name"
done <round3/base.sha256
mkdir -p "$work/round3/results"
cp -a round3/*.{py,sh,cpp,hpp,inc,sha256} "$work/round3/"
cp -a round3/models round3/agents "$work/round3/"
cd "$work"
sha256sum -c lock.sha256
python round3/prepare.py
python round3/net.py
if [[ "$action" == "train" ]]; then
    bash round3/collect.sh
    bash round3/learn.sh
    g++ -O3 -std=c++17 -ffp-contract=off -fPIC -shared round3/online.cpp -o round3/build/online.so
    printf '%s\n' 17 29 43 | xargs -P 3 -I @ bash -c 'python -u round3/ppo.py @ > round3/results/pp@.log'
    bash round3/dev.sh
    bash round3/data2.sh
    bash round3/fit2.sh
    python -u round3/fit_targets.py distill >round3/results/distill.log
    bash round3/dev2.sh
    g++ -O3 -std=c++17 -march=native -ffp-contract=off round3/league.cpp -o round3/build/league
    python round3/tour.py league_dev 480000000 3 48 U mc combo student end wt_99
    python -u round3/compress.py >round3/results/compress.log
    bash round3/dev3.sh
    bash round3/more.sh
    python round3/export.py
    python -c 'from round3.flex import emit; emit()'
    for tag in lite flex; do (cd round3/agents/"$tag" && sha256sum player.py requirements.txt rank.json > "../../$tag.sha256"); done
    if ! sha256sum -c round3/pinned.sha256; then
        echo 'Retrained weights differ. This run is a separate replication. The archived lock and results are unchanged.'
        cp round3/pinned.sha256 round3/archived.sha256
        cut -c 67- round3/archived.sha256 | xargs sha256sum >round3/pinned.sha256
    fi
fi
if [[ "$action" == "train" ]]; then cp round3/data/endbet_check.npz round3/results/; else cp "$root/round3/results/endbet_check.npz" round3/results/; fi
python -m round3.export_test
python -m round3.clean | tee round3/results/clean.log
python -m round3.parity | tee round3/results/parity.log
python -m round3.check_flex trace
if [[ "$action" == "verify" ]]; then
    g++ -O3 -std=c++17 -march=native -ffp-contract=off round3/league.cpp -o round3/build/league
    round3/build/league 520000000 0 0 1 U lite >first_pair.csv
    head -2 "$root/round3/results/league_test/part_0_0.csv" | diff - first_pair.csv
    echo 'Verified the first paired full tournament.'
    exit 0
fi
for src in league evaluate; do
    g++ -O3 -std=c++17 -march=native -ffp-contract=off round3/$src.cpp -o round3/build/$src
done
bash round3/final.sh
python -m round3.official_test
python -m round3.examples
python -m round3.native22
python -m round3.stress
python -m round3.flex
python -m round3.check_flex native
python -m round3.special
python -m round3.audit | tee round3/results/audit.log
