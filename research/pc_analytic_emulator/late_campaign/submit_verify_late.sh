#!/usr/bin/env bash
# Queue a paired late-time comparison on the existing Gadi L256 installation.
set -euo pipefail
fail() { echo "$*" >&2; exit 1; }
require_file() { [[ -f $1 && -r $1 ]] || fail "Missing required file: $1"; }

entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$entry" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse --verify HEAD)
package=research/pc_analytic_emulator
campaign="$package/late_campaign"
gdata=/g/data/qp00/sz4640
export PC_LATE_ROOT PC_LATE_CODE PC_LATE_PARENT PC_LATE_SERIES PC_LATE_V2 PC_LATE_REGRESSION
PC_LATE_ROOT=$(realpath -m -- "${PC_LATE_ROOT:-$gdata/21cmfast_runs/verify_late_L256_N128_v1}")
PC_LATE_PARENT=$(realpath -m -- "${PC_LATE_PARENT:-$gdata/21cmfast_runs/pc32_L256_64seeds_portable_v1}")
PC_LATE_SERIES=$(realpath -m -- "${PC_LATE_SERIES:-$gdata/Gadi_PC_L256_z20_to_3}")
PC_LATE_V2=$(realpath -m -- "${PC_LATE_V2:-$gdata/Gadi_PC_L256_Emulator_v2}")
PC_LATE_REGRESSION=$(realpath -m -- "${PC_LATE_REGRESSION:-$gdata/21cmfast_runs/pc_L256_N128_seed95417_z20to3_dz0.5}")

for name in PREPARED runtime.env python_path.txt compiler_path.txt native_source_path.txt \
            prepared.sha256 source.sha256 bundle.sha256 native_source.sha256 native_binary.sha256 \
            python.sha256 compiler.sha256; do
    require_file "$PC_LATE_PARENT/$name"
done
require_file "$PC_LATE_SERIES/SHA256SUMS"
require_file "$PC_LATE_V2/SHA256SUMS"
require_file "$PC_LATE_REGRESSION/completed.json"
require_file "$PC_LATE_REGRESSION/epoch_index.json"
for program in qsub qstat flock sha256sum; do
    command -v "$program" >/dev/null || fail "Missing $program. Run this launcher on a Gadi login node."
done
root=$PC_LATE_ROOT
mkdir -p -- "$root/logs" "$root/jobs"
exec 9>"$root/jobs/submit.lock"
flock -n 9 || fail "Another verification submission is in progress for $root"

# Preserve exactly the checkout that was submitted even if git pull runs while a
# PBS job is queued. Research outputs do not participate in the executable digest.
PC_LATE_CODE="$root/code/$campaign"
candidate=$(mktemp -d "$root/.code.XXXXXXXX")
trap 'rm -rf -- "$candidate"' EXIT
git -C "$repo" archive --format=tar "$commit" "$package" | tar -x -C "$candidate"
for file in submit_verify_late.sh verify_runtime/{prepare.py,score.py,worker.pbs}; do
    require_file "$candidate/$campaign/$file"
done
(cd "$candidate" && find "$package" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.pbs' -o -name '*.cpp' -o -name '*.h' \) \
    -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > sources.sha256)
printf '%s\n' "$PC_LATE_PARENT" "$PC_LATE_SERIES" "$PC_LATE_V2" "$PC_LATE_REGRESSION" > "$candidate/inputs.txt"
printf '%s\n' "$commit" > "$candidate/commit.txt"
if [[ -d $root/code ]]; then
    cmp -s "$candidate/sources.sha256" "$root/code/sources.sha256" && \
        cmp -s "$candidate/inputs.txt" "$root/code/inputs.txt" || \
        fail "Verification inputs or code changed. Choose a new PC_LATE_ROOT to keep the two experiments separate."
else
    mv -- "$candidate" "$root/code"
fi
echo "Verification checkout $(<"$root/code/commit.txt")"
echo "Run directory $root"

export PC_LATE_STAGE PC_LATE_SEED
variables=PC_LATE_ROOT,PC_LATE_CODE,PC_LATE_PARENT,PC_LATE_SERIES,PC_LATE_V2,PC_LATE_REGRESSION,PC_LATE_STAGE,PC_LATE_SEED
stamp=$(date -u +%Y%m%dT%H%M%S)_$$
# Print the id on stdout for the caller, diagnostics on stderr. A completed
# artifact is consumed and revalidated by dependent compute jobs.
queue() {
    local stage=$1 seed=$2 id status label="$1_$2" artifact=$3
    shift 3
    if [[ -s $artifact && -s $root/jobs/$label.ok && ( $stage != score || -s ${artifact%.json}.csv ) ]]; then
        echo "Reuse $label ($artifact)" >&2
        return
    fi
    if [[ -s $root/jobs/$label.id ]]; then
        id=$(<"$root/jobs/$label.id")
        if status=$(qstat -f "$id" 2>&1); then
            if [[ $status =~ job_state[[:space:]]*=[[:space:]]*[QHRWSTBE] ]]; then
                echo "Reuse active $label ($id)" >&2; echo "$id"; return
            fi
        elif [[ ${status,,} != *"unknown job id"* ]]; then
            fail "Could not check existing PBS job $id: $status"
        fi
    fi
    local dependencies=() dep
    for dep in "$@"; do [[ -z $dep ]] || dependencies+=("$dep"); done
    local options=()
    if (( ${#dependencies[@]} )); then
        # The worker verifies prerequisites. afterany also lets a failed branch
        # finish cleanly and be resubmitted without permanently held PBS jobs.
        options=(-W "depend=afterany:$(IFS=:; echo "${dependencies[*]}")")
    fi
    PC_LATE_STAGE=$stage PC_LATE_SEED=$seed
    id=$(qsub -N "pcv_${stage:0:1}${seed}" -v "$variables" -o "$root/logs/${label}_${stamp}.out" \
        -e "$root/logs/${label}_${stamp}.err" "${options[@]}" "$PC_LATE_CODE/verify_runtime/worker.pbs")
    [[ $id =~ ^[0-9]+([.][[:alnum:]._-]+)?$ ]] || fail "Unexpected qsub output for $label: $id"
    printf '%s\n' "$id" > "$root/jobs/$label.id.tmp"
    mv -- "$root/jobs/$label.id.tmp" "$root/jobs/$label.id"
    echo "$label $id" >&2; echo "$id"
}

training=()
for seed in 77011 77012 77013; do
    id=$(queue generate "$seed" "$root/seed$seed/completed.json")
    training+=("$id")
done
val=$(queue generate 77021 "$root/seed77021/completed.json")
fit=$(queue fit 0 "$root/models/freeze.json" "${training[@]}")
queue score 95417 "$root/reports/seed95417.json" "$fit" >/dev/null
queue score 77021 "$root/reports/seed77021.json" "$fit" "$val" >/dev/null
echo "Reports: $root/reports/seed95417.json and $root/reports/seed77021.json"
echo "Per-snapshot CSVs share the same names with a .csv extension."
