#!/usr/bin/env bash
set -euo pipefail
driver=path_scan_gadi
report_action=plot
archive=${PC_PATH_BASE:-/g/data/qp00/$USER/21cmfast_runs/pc_final_teacher_checks_L256_v1/66d64f04140e27af5df86b3fb7f37f3ccf2b6fe4}
if [[ ${1:-} == --angular ]]; then
    shift
    driver=angular_gadi
    report_action=morphology
    archive=${PC_ANGULAR_SCAN:-/g/data/qp00/$USER/21cmfast_runs/pc_path_scan_L256_v1/f0d7b7c60f105f5b69eff3837e5d809e14dba3cf}
fi
action=${1:-submit}
if [[ $# -gt 2 || ( $# -eq 2 && "$action" == submit ) || ( "$action" != submit && "$action" != status && "$action" != "$report_action" ) ]]; then
    echo "Usage: bash run_${driver}.sh submit | {status|$report_action} [existing-run-directory]" >&2
    exit 2
fi
args=("$action")
if [[ $# -eq 2 ]]; then
    run_dir=$(cd -- "$2" && pwd -P)
    args+=(--work "$run_dir")
fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
manifest_dir=${run_dir:-$archive}
parent=$(python3 - "$manifest_dir/campaign.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
if not manifest.is_file():
    raise SystemExit(f"Missing {manifest}. Check the selected run directory.")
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
exec "$runtime_python" -m "research.pc_transfer_emulator.photon_accounting.$driver" "${args[@]}"
