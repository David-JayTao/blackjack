#!/usr/bin/env bash
# 在新目录重建，不覆盖原有结果
set -euo pipefail
if [[ ${1:-} != --inside ]]; then
  dest=$(mktemp -d)
  echo "复现目录 $dest"
  git archive HEAD | tar -x -C "$dest"
  cd "$dest"
  exec bash run.sh --inside
fi
python -c 'import sys,numpy;print(sys.version,numpy.__version__)'
mkdir -p regression train dev blind official
cp pilot/*.py pilot/pilot.cpp regression/
(
 cd regression
 g++ -O3 -std=c++17 pilot.cpp -o pilot
 python test_basics.py
 python replay.py
 ./pilot 2000 10000 >screen.csv 2>drop.txt
 python check_official.py 100
 python stats.py >stats.log
)
python audit.py | tee regression/audit.log
g++ -O3 -std=c++17 research.cpp -o sim
g++ -O3 -std=c++17 extra.cpp -o extra
./sim train 5000 2>train/drop
for stage in U L C; do
 case "$stage" in
 U) arms=(011 111);;
 L) arms=(111 101 121);;
 C) arms=(111 110 112);;
 esac
 ./sim dev 2000 "${arms[@]}" 2>"dev/$stage.drop" | gzip >"dev/$stage.csv.gz"
 python summary.py "dev/$stage.csv.gz"
done
python export.py
black candidate/player.py
sha256sum -c lock.sha256
python verify.py | tee official/replay.log
./sim blind 2000 011 111 M0 one TA 2>blind/test.drop | gzip >blind/test.csv.gz
python summary.py blind/test.csv.gz
./extra >blind/swiss.csv 2>blind/swiss.drop
bash validate.sh
python results.py
python package.py | tee official/clean.log
python package.py --fallback | tee -a official/clean.log

