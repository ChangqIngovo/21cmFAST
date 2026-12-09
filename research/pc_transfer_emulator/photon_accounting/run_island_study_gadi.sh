#!/usr/bin/env bash
set -euo pipefail
action=${1:-submit}
if [[ $# -gt 2 || ( $# -eq 2 && $action != status ) || ( $action != submit && $action != status && $action != watch ) ]]; then
    echo "Usage: bash run_island_study_gadi.sh {submit|watch} | status [existing-study-directory]" >&2
    exit 2
fi
archive=${PC_ISLAND_ANGULAR:-/g/data/qp00/$USER/21cmfast_runs/pc_angular_checks_L256_v1/c11b5bfc4d17b0123763996bdc88bfeb7cf508af}
args=("$action")
if [[ $# -eq 2 ]]; then
    archive=$(cd -- "$2" && pwd -P)
    args+=(--work "$archive")
fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
parent=$(python3 - "$archive/campaign.json" <<'PY'
import json
import sys
from pathlib import Path
manifest = Path(sys.argv[1])
if not manifest.is_file():
    raise SystemExit(f"Missing campaign manifest {manifest}")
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
exec "$runtime_python" -m research.pc_transfer_emulator.photon_accounting.island_study_gadi "${args[@]}"
