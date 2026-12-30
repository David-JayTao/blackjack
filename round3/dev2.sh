set -euo pipefail
g++ -O3 -std=c++17 -march=native -ffp-contract=off round3/evaluate.cpp -o round3/build/evaluate
python round3/evaluate.py dev2 450000000 18 1200 U M4 mc mc_100 mc_99 end wt wt_99 wt_98 wt_93 signal2 combo combo_99 student student_99 gate smc sdd spp
