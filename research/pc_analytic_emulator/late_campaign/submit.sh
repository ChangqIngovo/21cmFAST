#!/usr/bin/env bash
# Queue one PBS job per independent seed and score a single frozen candidate.
set -euo pipefail
export PC_LATE_CODE PC_LATE_ROOT PC_LATE_PARENT PC_LATE_SERIES PC_LATE_V2 PC_LATE_REGRESSION
PC_LATE_CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
gdata=/g/data/qp00/sz4640
PC_LATE_ROOT=$(realpath -m -- "${PC_LATE_ROOT:-$gdata/21cmfast_runs/late_emulator_N128_v1}")
PC_LATE_PARENT=$(realpath -e -- "${PC_LATE_PARENT:-$gdata/21cmfast_runs/pc32_L256_64seeds_portable_v1}")
PC_LATE_SERIES=$(realpath -e -- "${PC_LATE_SERIES:-$gdata/Gadi_PC_L256_z20_to_3}")
PC_LATE_V2=$(realpath -e -- "${PC_LATE_V2:-$gdata/Gadi_PC_L256_Emulator_v2}")
PC_LATE_REGRESSION=$(realpath -e -- "${PC_LATE_REGRESSION:-$gdata/21cmfast_runs/pc_L256_N128_seed95417_z20to3_dz0.5}")
[[ -f $PC_LATE_PARENT/PREPARED && -f $PC_LATE_REGRESSION/epoch_index.json && -f $PC_LATE_REGRESSION/completed.json ]]
PC_MODULES=()
source "$PC_LATE_PARENT/runtime.env"
if ! type module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
fi
module load "${PC_MODULES[@]}"
pc_python=$(<"$PC_LATE_PARENT/python_path.txt")
# The login-node catalog planner uses only the Python standard library.
"$pc_python" -I -S "$PC_LATE_CODE/campaign.py" plan --output "$PC_LATE_ROOT" --parent "$PC_LATE_PARENT" \
    --v2 "$PC_LATE_V2" --series "$PC_LATE_SERIES" --regression "$PC_LATE_REGRESSION"
mkdir -p "$PC_LATE_ROOT/logs" "$PC_LATE_ROOT/reports" "$PC_LATE_ROOT/jobs"
exec 9>"$PC_LATE_ROOT/submit.lock"
flock -n 9 || { echo 'Submission is already in progress' >&2; exit 2; }
export PC_LATE_STAGE PC_LATE_SEED
variables=PC_LATE_CODE,PC_LATE_ROOT,PC_LATE_PARENT,PC_LATE_SERIES,PC_LATE_V2,PC_LATE_REGRESSION,PC_LATE_STAGE,PC_LATE_SEED
stamp=$(date -u +%Y%m%dT%H%M%S)_$$
submit_job() {
    local label=$1
    shift
    local journal="$PC_LATE_ROOT/jobs/$label.id" id status
    if [[ -f $journal ]]; then
        id=$(<"$journal")
        if status=$(qstat -f "$id" 2>&1); then
            if [[ $status =~ job_state[[:space:]]*=[[:space:]]*[QHRWSTBE] ]]; then
                echo "$id"
                return
            fi
        elif [[ $status != *"Unknown Job Id"* && $status != *"Unknown Job ID"* ]]; then
            echo "$status" >&2
            return 1
        fi
    fi
    id=$(qsub -o "$PC_LATE_ROOT/logs/${label}_${stamp}.out" -e "$PC_LATE_ROOT/logs/${label}_${stamp}.err" \
        -v "$variables" "$@" "$PC_LATE_CODE/job.pbs")
    printf '%s\n' "$id" > "$journal.tmp"
    mv -- "$journal.tmp" "$journal"
    echo "$id"
}
jobs=()
# Read the frozen plan so submission and data validation use identical seed sets.
seeds=$("$pc_python" -I -S -c 'import json,sys; s=json.load(open(sys.argv[1]))["splits"]; print(*[n for stage in ("train","validation","blind") for n in s[stage]])' "$PC_LATE_ROOT/protocol.json")
for PC_LATE_SEED in $seeds; do
    [[ ! -f "$PC_LATE_ROOT/seed$PC_LATE_SEED/completed.json" ]] || continue
    PC_LATE_STAGE=generate
    id=$(submit_job "seed$PC_LATE_SEED")
    jobs+=("$id")
    echo "Fields for seed $PC_LATE_SEED: $id"
done
depends=()
if (( ${#jobs[@]} )); then
    ids=$(IFS=:; echo "${jobs[*]}")
    depends=(-W "depend=afterok:$ids")
fi
PC_LATE_STAGE=fit PC_LATE_SEED=0
fit=$(submit_job fit "${depends[@]}")
echo "Fit: $fit"
# Blind and regression snapshots are scored only after publication of the same fitted model.
scores=()
for PC_LATE_STAGE in validation regression blind; do
    score=$(submit_job "$PC_LATE_STAGE" -W "depend=afterok:$fit")
    scores+=("$score")
    echo "$PC_LATE_STAGE: $score"
done
ids=$(IFS=:; echo "${scores[*]}")
PC_LATE_STAGE=report
decision=$(submit_job report -W "depend=afterany:$ids")
echo "Overall decision: $decision ($PC_LATE_ROOT/reports/decision.json)"
