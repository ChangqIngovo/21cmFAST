#!/usr/bin/env bash
# Standard-library controller only. No model, array or solver on a login node.
set -euo pipefail
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
unset PYTHONHOME
export PYTHONPATH="$repo"
if (( $# == 0 )); then set -- run; fi
exec python3 -S -u -m research.pc_transfer_emulator.photon_accounting.island_validation_gadi "$@"
