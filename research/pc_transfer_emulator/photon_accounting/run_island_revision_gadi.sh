#!/usr/bin/env bash
set -euo pipefail
action=${1:-start}
case "$action" in
    start|submit|status) ;;
    *) echo "Usage: bash run_island_revision_gadi.sh {start|submit|status} [original-study-dir]" >&2; exit 2 ;;
esac
if (( $# > 2 )); then echo "Expected at most one original-study directory." >&2; exit 2; fi
runs=/g/data/qp00/$USER/21cmfast_runs
study=${2:-${PC_ISLAND_STUDY:-${PC_ISLAND_ROOT:-$runs/pc_island_study_L256_v1}/d0d7e7e20048d930fa3f62317985039fce2821d8}}
archive=$study
if [[ ! -f $archive/campaign.json ]]; then
    archive=${PC_ISLAND_ANGULAR:-$runs/pc_angular_checks_L256_v1/c11b5bfc4d17b0123763996bdc88bfeb7cf508af}
fi
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
parent=$(python3 - "$archive/campaign.json" <<'PY'
import json, sys
from pathlib import Path
manifest = Path(sys.argv[1])
if not manifest.is_file():
    raise SystemExit(f"Missing existing Gadi input manifest {manifest}")
print(json.loads(manifest.read_text())["parent"])
PY
)
PC_MODULES=()
source "$parent/runtime.env"
module --force purge
module load "${PC_MODULES[@]}"
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
runtime_python=$(<"$parent/python_path.txt")
unset PYTHONHOME
export PYTHONPATH="$repo:$(<"$parent/native_source_path.txt")"
exec "$runtime_python" -m research.pc_transfer_emulator.photon_accounting.island_revision_gadi "$action" --study "$study"
