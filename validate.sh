set -euo pipefail
mkdir -p official
pids=()
for k in mix clone peers self; do
 python official.py "$k" 300 > "official/$k.log" & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done

