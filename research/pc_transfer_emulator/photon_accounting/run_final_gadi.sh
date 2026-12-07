#!/usr/bin/env bash
# Run the archive audit and launch or inspect the late teacher comparisons.
set -euo pipefail
action=${1:-submit}
if [[ $# -gt 1 || ( "$action" != submit && "$action" != status ) ]]; then
    echo "Usage: bash run_final_gadi.sh [submit|status]" >&2
    exit 2
fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
experiment=research.pc_transfer_emulator.photon_accounting
if [[ "$action" == submit ]]; then
    python3 -m "$experiment.pretraining_audit"
fi

# Use the archived campaign's Python and numerical libraries on the login node
# as well as in PBS. The initial archive audit only uses the standard library.
parent=$(python3 - <<'PY'
import getpass
import json
import os
from pathlib import Path

from research.pc_transfer_emulator.photon_accounting.submit import MATCHED_COMMIT

runs = Path("/g/data/qp00") / (os.getenv("USER") or getpass.getuser()) / "21cmfast_runs"
matched = Path(os.getenv("PC_ACCOUNTING_MATCHED", runs / "pc_budget_match_L256_v1" / MATCHED_COMMIT))
campaign = matched.resolve().parent / "campaign.json"
if not campaign.is_file():
    raise SystemExit(f"Missing {campaign}. Set PC_ACCOUNTING_MATCHED to the archived matched run directory.")
print(json.loads(campaign.read_text())["parent"])
PY
)
PC_MODULES=()
source "$parent/runtime.env"
module --force purge
module load "${PC_MODULES[@]}"
runtime_python=$(<"$parent/python_path.txt")
unset PYTHONHOME
export PYTHONPATH="$repo:$(<"$parent/native_source_path.txt")"
exec "$runtime_python" -m "$experiment.final_teacher_check" "$action"
