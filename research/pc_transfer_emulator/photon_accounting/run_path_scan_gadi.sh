#!/usr/bin/env bash
set -euo pipefail
action=${1:-submit}
if [[ $# -gt 1 || ( "$action" != submit && "$action" != status && "$action" != plot ) ]]; then
    echo "Usage: bash run_path_scan_gadi.sh [submit|status|plot]" >&2
    exit 2
fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
export PC_PATH_BASE=${PC_PATH_BASE:-/g/data/qp00/$USER/21cmfast_runs/pc_final_teacher_checks_L256_v1/66d64f04140e27af5df86b3fb7f37f3ccf2b6fe4}
parent=$(python3 - "$PC_PATH_BASE/campaign.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
if not manifest.is_file():
    raise SystemExit(f"Missing {manifest}. Set PC_PATH_BASE to the completed teacher-check directory.")
print(json.loads(manifest.read_text())["parent"])
PY
)
PC_MODULES=()
source "$parent/runtime.env"
module --force purge
module load "${PC_MODULES[@]}"
runtime_python=$(<"$parent/python_path.txt")
unset PYTHONHOME
export PYTHONPATH="$repo:$(<"$parent/native_source_path.txt")"
exec "$runtime_python" -m research.pc_transfer_emulator.photon_accounting.path_scan_gadi "$action"
