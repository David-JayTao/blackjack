set -eu -o pipefail
sha256sum -c round3/pinned.sha256
python round3/tour.py league_test 520000000 4 180 U lite
python round3/evaluate.py tables_test 530000000 22 3000 U lite
