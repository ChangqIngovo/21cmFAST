#!/usr/bin/env bash
# Rebuild the original scoring environment, adding only the independent audit.
set -euo pipefail
repo=${1:?repository}
parent=${2:?original production commit}
revision=${3:?independent audit commit}
dest=${4:?empty destination}
[[ $parent =~ ^[a-f0-9]{40}$ && $revision =~ ^[a-f0-9]{40}$ ]] || { echo 'Expected two immutable Git commit IDs' >&2; exit 2; }
base=research/pc_transfer_emulator/photon_accounting
git -C "$repo" archive "$parent" research tools/validate_lagrangian_slope.py | tar -x -C "$dest"
git -C "$repo" archive "$revision" "$base/neutral_inventory_audit.py" "$base/neutral_inventory_gadi.py" "$base/neutral_inventory_submit.py" | tar -x -C "$dest"
