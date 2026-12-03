#!/usr/bin/env bash
# Submit a new geometry-specific model comparison and the winner's held-out evaluation.
set -euo pipefail
export PC_LATE_CODE PC_LATE_ROOT PC_LATE_PARENT PC_LATE_SERIES PC_LATE_V2 PC_LATE_REGRESSION PC_LATE_FIELD_CACHE
PC_LATE_CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
gdata=/g/data/qp00/sz4640
PC_LATE_ROOT=$(realpath -m -- "${PC_LATE_ROOT:-$gdata/21cmfast_runs/emulator_search_L256_N128_v1}")
PC_LATE_PARENT=$(realpath -e -- "${PC_LATE_PARENT:-$gdata/21cmfast_runs/pc32_L256_64seeds_portable_v1}")
PC_LATE_SERIES=$(realpath -e -- "${PC_LATE_SERIES:-$gdata/Gadi_PC_L256_z20_to_3}")
PC_LATE_V2=$(realpath -e -- "${PC_LATE_V2:-$gdata/Gadi_PC_L256_Emulator_v2}")
PC_LATE_REGRESSION=$(realpath -e -- "${PC_LATE_REGRESSION:-$gdata/21cmfast_runs/pc_L256_N128_seed95417_z20to3_dz0.5}")
PC_LATE_FIELD_CACHE=$(realpath -m -- "${PC_LATE_FIELD_CACHE:-$gdata/21cmfast_runs/late_emulator_N128_v1}")
[[ -f $PC_LATE_PARENT/PREPARED && -f $PC_LATE_REGRESSION/epoch_index.json && -f $PC_LATE_REGRESSION/completed.json ]]
PC_MODULES=()
source "$PC_LATE_PARENT/runtime.env"
if ! type module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
fi
module load "${PC_MODULES[@]}"
pc_python=$(<"$PC_LATE_PARENT/python_path.txt")
exec "$pc_python" -I -S "$PC_LATE_CODE/search_runtime/workflow.py" submit
