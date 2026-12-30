set -euo pipefail
g++ -O3 -std=c++17 -march=native -ffp-contract=off round3/evaluate.cpp -o round3/build/evaluate
python round3/evaluate.py dev 430000000 18 800 U M4 tabmc tabq mc17 mc29 mc43 mc dd17 dd29 dd43 dd pp17 pp29 pp43 pp mc_100 mc_99 mc_m10 dd_100 pp_100 Sym_100 Sym_99 Wait Signal U_safe U_dense U_plain U_noinfo
