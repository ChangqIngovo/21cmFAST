#!/usr/bin/env bash
set -euo pipefail
action=${1:-status}
case "$action" in submit|watch|status) ;; *) echo 'Usage: run_island_successor_gadi.sh submit|watch|status' >&2; exit 2 ;; esac
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
revision=$(git -C "$repo" rev-parse HEAD)
runs=/g/data/qp00/$USER/21cmfast_runs
study=${PC_ISLAND_STUDY:-${PC_ISLAND_ROOT:-$runs/pc_island_study_L256_v1}/d0d7e7e20048d930fa3f62317985039fce2821d8}
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
runtime=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["parent"])' "$study/campaign.json")
PC_MODULES=()
source "$runtime/runtime.env"
module --force purge
module load "${PC_MODULES[@]}"
unset PYTHONHOME
export PYTHONPATH="$repo:$(<"$runtime/native_source_path.txt")"
opts=(--study "$study" --work-root "${PC_ISLAND_V3_ROOT:-$runs/pc_island_v3_L256}" --output-root "${PC_ISLAND_SUCCESSOR_ROOT:-$runs/pc_island_front_L256}" --path-root "${PC_SUCCESSOR_PATH_ROOT:-$runs/pc_teacher_path_audit_L256}" --revision "$revision")
if [[ -n ${PC_ISLAND_SUCCESSOR_WORK:-} ]]; then opts+=(--work "$PC_ISLAND_SUCCESSOR_WORK"); fi
if [[ -n ${PC_SUCCESSOR_FINE_PATH:-} ]]; then opts+=(--fine "$PC_SUCCESSOR_FINE_PATH"); fi
exec "$(<"$runtime/python_path.txt")" -m research.pc_transfer_emulator.photon_accounting.island_successor_gadi "$action" "${opts[@]}"
