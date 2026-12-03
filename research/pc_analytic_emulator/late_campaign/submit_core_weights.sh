#!/usr/bin/env bash
# Resume the N128 field archives, then submit three history extensions and the paired ablation.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$entry" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse HEAD)
package=research/pc_analytic_emulator
campaign=$package/late_campaign
gdata=/g/data/qp00/sz4640
export PC_CORE_ROOT PC_ISLAND_ROOT PC_ISLAND_CACHE PC_LATE_PARENT PC_LATE_SERIES PC_LATE_V2 PC_LATE_REGRESSION
PC_CORE_ROOT=$(realpath -m -- "${PC_CORE_ROOT:-$gdata/21cmfast_runs/core_weights_L256_N128_v1}")
PC_ISLAND_ROOT=$(realpath -m -- "${PC_ISLAND_ROOT:-$gdata/21cmfast_runs/islands_L256_N128_v1}")
PC_ISLAND_CACHE=$(realpath -m -- "${PC_ISLAND_CACHE:-$gdata/21cmfast_runs/verify_late_L256_N128_v1}")
PC_LATE_PARENT=$(realpath -m -- "${PC_LATE_PARENT:-$gdata/21cmfast_runs/pc32_L256_64seeds_portable_v1}")
PC_LATE_SERIES=$(realpath -m -- "${PC_LATE_SERIES:-$gdata/Gadi_PC_L256_z20_to_3}")
PC_LATE_V2=$(realpath -m -- "${PC_LATE_V2:-$gdata/Gadi_PC_L256_Emulator_v2}")
PC_LATE_REGRESSION=$(realpath -m -- "${PC_LATE_REGRESSION:-$gdata/21cmfast_runs/pc_L256_N128_seed95417_z20to3_dz0.5}")
root=$PC_CORE_ROOT
for ref in "$PC_ISLAND_ROOT" "$PC_ISLAND_CACHE" "$PC_LATE_PARENT" "$PC_LATE_SERIES" "$PC_LATE_V2" "$PC_LATE_REGRESSION" "$repo"; do
    [[ $root != "$ref" && $root != "$ref/"* && $ref != "$root/"* ]] || die "Separate output from input: $ref"
done
for program in qsub qstat flock sha256sum; do command -v "$program" >/dev/null || die "Missing $program"; done
mkdir -p "$root/logs" "$root/jobs"
exec 9>"$root/jobs/submit.lock"
flock -n 9 || die "Submission already in progress"
temp=$(mktemp -d "$root/.submit.XXXXXXXX")
worktree=""
cleanup() {
    if [[ -n $worktree && -e $worktree/.git ]]; then git -C "$repo" worktree remove -- "$worktree"; fi
    rm -rf -- "$temp"
}
trap cleanup EXIT
mkdir "$temp/code"
git -C "$repo" archive "$commit" "$package" | tar -x -C "$temp/code"
for f in history_training core_model core_ablation; do [[ -s $temp/code/$campaign/island_runtime/$f.py ]]; done
(cd "$temp/code" && find "$package" -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.cpp' \) \
    -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > sources.sha256)
printf '%s\n' "$commit" > "$temp/code/commit.txt"
printf '%s\n' "$PC_ISLAND_ROOT" "$PC_ISLAND_CACHE" "$PC_LATE_PARENT" "$PC_LATE_SERIES" \
    "$PC_LATE_V2" "$PC_LATE_REGRESSION" > "$temp/code/input_paths.txt"
if [[ -d $root/code ]]; then
    cmp -s "$temp/code/sources.sha256" "$root/code/sources.sha256" && \
        cmp -s "$temp/code/input_paths.txt" "$root/code/input_paths.txt" || \
        die "Different code or input paths. Set PC_CORE_ROOT to a separate experiment directory."
else
    mv -- "$temp/code" "$root/code"
fi

# Existing field archives carry receipts from this older release. Use its
# submitter to finish any missing stages without changing the source manifest.
base=84967a28c956b6e9ef2889edf77b487cc1467c74
parent_ready() {
    [[ -s $PC_ISLAND_ROOT/models/freeze.json ]] || return 1
    local s
    for s in 77011 77012 77013 88231 88232; do
        [[ -s $PC_ISLAND_ROOT/seed$s/completed.json ]] || return 1
    done
}
parent_dep=""
if ! parent_ready; then
    if [[ ! -s $PC_ISLAND_CACHE/models/freeze.json ]]; then
        die "Missing original verified late fields in $PC_ISLAND_CACHE. Run submit_verify_late.sh first."
    fi
    worktree=$temp/island-checkout
    git -C "$repo" worktree add --detach "$worktree" "$base" >&2
    bash "$worktree/$campaign/submit_islands.sh"
    if ! parent_ready; then
        [[ -s $PC_ISLAND_ROOT/jobs/summary_0.id ]] || die "Missing original campaign job ID"
        parent_dep=$(<"$PC_ISLAND_ROOT/jobs/summary_0.id")
    fi
fi

export PC_CORE_CODE="$root/code/$campaign"
export PC_CORE_STAGE PC_CORE_SEED
variables=PC_CORE_ROOT,PC_ISLAND_ROOT,PC_ISLAND_CACHE,PC_LATE_PARENT,PC_LATE_SERIES,PC_LATE_V2,PC_LATE_REGRESSION,PC_CORE_CODE,PC_CORE_STAGE,PC_CORE_SEED
queue() {
    local kind=$1 seed=$2 final=$3 key="$1_$2" job state dep
    shift 3
    local deps=() options=()
    for dep in "$@"; do [[ -z $dep ]] || deps+=("$dep"); done
    if (( ${#deps[@]} == 0 )) && [[ -s $final && -s $root/jobs/$key.sha256 ]] &&
            (cd "$root" && sha256sum --check --status "jobs/$key.sha256"); then
        echo "Completed $key" >&2
        return
    fi
    if [[ -s $root/jobs/$key.id ]]; then
        job=$(<"$root/jobs/$key.id")
        if state=$(qstat -f "$job" 2>&1); then
            if [[ $state =~ job_state[[:space:]]*=[[:space:]]*[QHRWSTBE] ]]; then
                echo "Using active $key $job" >&2; echo "$job"; return
            fi
        elif [[ ${state,,} != *"unknown job id"* ]]; then die "qstat failed: $state"; fi
    fi
    if (( ${#deps[@]} )); then options=(-W "depend=afterany:$(IFS=:; echo "${deps[*]}")"); fi
    PC_CORE_STAGE=$kind PC_CORE_SEED=$seed
    job=$(qsub -N "cw_${kind:0:1}$seed" -v "$variables" -o "$root/logs/${key}_${stamp}.out" \
        -e "$root/logs/${key}_${stamp}.err" "${options[@]}" "$PC_CORE_CODE/island_runtime/core_worker.pbs")
    [[ $job =~ ^[0-9]+([.][[:alnum:]._-]+)?$ ]] || die "Unexpected PBS job ID: $job"
    printf '%s\n' "$job" > "$root/jobs/$key.id.tmp"
    mv -- "$root/jobs/$key.id.tmp" "$root/jobs/$key.id"
    echo "$key $job" >&2; echo "$job"
}
stamp=$(date -u +%Y%m%dT%H%M%S)_$$
training=()
for seed in 77011 77012 77013; do
    id=$(queue history "$seed" "$root/train_history/seed$seed/full_history.json" "$parent_dep")
    training+=("$id")
done
queue analysis 0 "$root/reports/summary.json" "$parent_dep" "${training[@]}" >/dev/null
echo "Full-history result: $root/reports/summary.json"
echo "Epoch measurements: $root/reports/seed{77021,95417,88231,88232}.csv"
