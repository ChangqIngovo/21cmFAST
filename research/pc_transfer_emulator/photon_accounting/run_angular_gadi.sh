#!/usr/bin/env bash
set -euo pipefail
action=${1:-submit}
if [[ $# -gt 2 || ( $# -eq 2 && $action != status ) || ( $action != submit && $action != status ) ]]; then
    echo "Usage: bash run_angular_gadi.sh submit | status [existing-run-directory]" >&2
    exit 2
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_path_scan_gadi.sh" --angular "$@"
