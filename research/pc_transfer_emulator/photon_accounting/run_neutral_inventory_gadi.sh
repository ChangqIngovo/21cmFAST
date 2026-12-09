#!/usr/bin/env bash
set -euo pipefail
action=${1:-list}
if (( $# )); then shift; fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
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
opts=(--study "$study" --work-root "${PC_ISLAND_V3_ROOT:-$runs/pc_island_v3_L256}" --audit-root "${PC_INVENTORY_ROOT:-$runs/pc_neutral_inventory_audit_L256}")
if [[ -n ${PC_INVENTORY_WORK:-} ]]; then opts+=(--work "$PC_INVENTORY_WORK"); fi
exec "$(<"$runtime/python_path.txt")" -m research.pc_transfer_emulator.photon_accounting.neutral_inventory_submit \
    "$action" "$@" "${opts[@]}"
