set -euo pipefail
for src in evaluate league;do
   g++ -O3 -std=c++17 -march=native -ffp-contract=off round3/$src.cpp -o round3/build/$src
done
python round3/evaluate.py study 460000000 18 1600 U mc comboP lite big smart blend shield end wt_99
python round3/tour.py qualifier 490000000 3 80 U comboP lite big shield
