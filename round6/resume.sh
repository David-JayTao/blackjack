#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-all}"
case "$stage" in
    all) groups=(primary league extensions supplements cases cases_extended module_cases module_cases_extended case_followup audit_cases watcher) ;;
    cases) groups=(cases cases_extended module_cases module_cases_extended case_followup audit_cases) ;;
    report) groups=(watcher) ;;
    *) groups=("$stage") ;;
esac
for group in "${groups[@]}"; do
    file="round6/logs/$group.pid"
    if [[ -s "$file" ]]; then
        read -r pid <"$file"
        if [[ -r "/proc/$pid/stat" ]] &&
           [[ "$(awk '{print $3}' "/proc/$pid/stat")" != Z ]] &&
           tr '\0' ' ' <"/proc/$pid/cmdline" | grep -qF round6; then
            echo "$group is already active (PID $pid). See round6/status.sh." >&2
            exit 1
        fi
    fi
done
exec bash round6/run_all.sh "$stage"

