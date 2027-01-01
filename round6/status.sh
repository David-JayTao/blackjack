#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${BJ6_PYTHON:-python}" -m round6.status

