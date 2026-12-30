set -euo pipefail
for src in evaluate league;do
   g++ -O3 -std=c++17 -march=native -ffp-contract=off round3/$src.cpp -o round3/build/$src
done
python round3/evaluate.py guards 500000000 18 2000 U lite steady calm shield
python round3/tour.py guardswiss 505000000 3 64 U lite calm
