#!/usr/bin/env bash
# Queue paired full histories, then train and evaluate the signed field correction.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
base=/g/data/qp00/sz4640
entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
output=${PC_CORRECTION_ROOT:-$base/21cmfast_runs/pc_correction_L256_N128_v1}
if [[ ${1:-} == --rescore ]]; then
    [[ $# == 1 ]] || die "Usage: bash submit_correction.sh [--rescore]"
    [[ -s $output/reports/rows.csv ]] || die "The campaign has not published $output/reports/rows.csv yet."
    exec python3 "$entry/island_runtime/correction_power.py" "$output/reports"
fi
[[ $# == 0 ]] || die "Usage: bash submit_correction.sh [--rescore]"
repo=$(git -C "$entry" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse HEAD)
package=research/pc_analytic_emulator
campaign=$package/late_campaign
export PC_LATE_PARENT PC_LATE_SERIES PC_LATE_V2 PC_CORE_ROOT PC_ISLAND_CACHE PC_ISLAND_ROOT PC_CORRECTION_ROOT
PC_LATE_PARENT=$(realpath -m -- "${PC_LATE_PARENT:-$base/21cmfast_runs/pc32_L256_64seeds_portable_v1}")
PC_LATE_SERIES=$(realpath -m -- "${PC_LATE_SERIES:-$base/Gadi_PC_L256_z20_to_3}")
PC_LATE_V2=$(realpath -m -- "${PC_LATE_V2:-$base/Gadi_PC_L256_Emulator_v2}")
PC_ISLAND_CACHE=$(realpath -m -- "${PC_ISLAND_CACHE:-$base/21cmfast_runs/verify_late_L256_N128_v1}")
PC_ISLAND_ROOT=$(realpath -m -- "${PC_ISLAND_ROOT:-$base/21cmfast_runs/islands_L256_N128_v1}")
PC_CORE_ROOT=$(realpath -m -- "${PC_CORE_ROOT:-$base/21cmfast_runs/core_weights_L256_N128_v1}")
PC_CORRECTION_ROOT=$(realpath -m -- "${PC_CORRECTION_ROOT:-$base/21cmfast_runs/pc_correction_L256_N128_v1}")
root=$PC_CORRECTION_ROOT
original=f1eb4b0c96e09d311a0adbd77da05de9a8db2898
# A completed run from the original correction release has all shell maxima.
if [[ -s $root/reports/outputs.json && -s $root/code/commit.txt &&
      $(<"$root/code/commit.txt") == "$original" ]]; then
    exec python3 "$entry/island_runtime/correction_power.py" "$root/reports"
fi
inputs=("$PC_LATE_PARENT" "$PC_LATE_SERIES" "$PC_LATE_V2" "$PC_ISLAND_CACHE" "$PC_ISLAND_ROOT" "$PC_CORE_ROOT")
for source in "${inputs[@]}" "$repo"; do
    [[ $root != "$source" && $root != "$source/"* && $source != "$root/"* ]] || die "Choose separate output: $source"
done
for path in "$PC_LATE_PARENT"/{runtime.env,python_path.txt,compiler_path.txt,native_source_path.txt,prepared.sha256,source.sha256,bundle.sha256,native_source.sha256,native_binary.sha256,python.sha256,compiler.sha256} "$PC_LATE_SERIES/SHA256SUMS" "$PC_LATE_V2/SHA256SUMS"; do
    [[ -s $path ]] || die "Missing prepared physics runtime: $path"
done
for prog in qsub qstat flock sha256sum; do command -v "$prog" >/dev/null || die "Missing $prog"; done
mkdir -p "$root/jobs" "$root/logs"
exec 9>"$root/jobs/submit.lock"
flock -n 9 || die "Another correction submission is in progress"
temp=$(mktemp -d "$root/.checkout.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
git -C "$repo" archive "$commit" "$package" | tar -x -C "$temp"
(cd "$temp" && find "$package" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.pbs' -o -name '*.cpp' -o -name '*.h' \) \
    -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > sources.sha256)
printf '%s\n' "${inputs[@]}" > "$temp/inputs.txt"
sha256sum "$PC_LATE_SERIES/SHA256SUMS" "$PC_LATE_V2/SHA256SUMS" "$PC_LATE_PARENT"/{prepared,source,bundle,native_source,native_binary,python,compiler}.sha256 >> "$temp/inputs.txt"
printf '%s\n' "$commit" > "$temp/commit.txt"
if [[ -d $root/code ]]; then
    cmp -s "$temp/inputs.txt" "$root/code/inputs.txt" || die "Physics inputs changed. Choose a new PC_CORRECTION_ROOT."
    if ! cmp -s "$temp/sources.sha256" "$root/code/sources.sha256"; then
        # Resume original workers only for the reporting-only upgrade. Their
        # original signed source snapshot is still verified by every worker.
        upgrade=$(git -C "$repo" log -1 --diff-filter=A --format=%H "$commit" -- "$campaign/island_runtime/correction_power.py")
        [[ $(<"$root/code/commit.txt") == "$original" && -n $upgrade ]] && \
            [[ $(git -C "$repo" rev-parse "$upgrade^") == "$original" ]] && \
            git -C "$repo" diff --quiet "$upgrade" "$commit" -- "$package" || \
            die "Program changed. Choose a new PC_CORRECTION_ROOT."
        echo "Resuming the original campaign. After it finishes, run this launcher with --rescore." >&2
    fi
else
    mv -- "$temp" "$root/code"
fi
export PC_CORRECTION_STAGE PC_CORRECTION_SEED
vars=PC_CORRECTION_ROOT,PC_CORE_ROOT,PC_ISLAND_CACHE,PC_ISLAND_ROOT,PC_LATE_PARENT,PC_LATE_SERIES,PC_LATE_V2,PC_CORRECTION_STAGE,PC_CORRECTION_SEED
worker="$root/code/$campaign/island_runtime/correction_worker.pbs"
stamp=$(date -u +%Y%m%dT%H%M%S)_$$
seeds=(77011 77012 77013 77021 88231 88241)
declare -A active=()
barrier=()
# A previous submission can stop before its analysis job, or one seed can fail
# while later jobs are running. Place new work after every outstanding old job.
for key in "${seeds[@]/#/prepare_}" evaluate_0; do
    [[ -s $root/jobs/$key.id ]] || continue
    id=$(<"$root/jobs/$key.id")
    if status=$(qstat -f "$id" 2>&1); then
        if [[ $status =~ job_state[[:space:]]*=[[:space:]]*[QHRWSTBE] ]]; then
            active[$key]=$id
            barrier+=("$id")
        fi
    elif [[ ${status,,} != *"unknown job id"* ]]; then die "qstat for $id failed: $status"; fi
done

complete() {
    [[ -s $root/jobs/$1.sha256 ]] && (cd "$root" && sha256sum -c --status "jobs/$1.sha256")
}

queue() {
    local stage=$1 seed=$2 key="$1_$2" id
    shift 2
    local deps=()
    if (( $# )); then deps=(-W "depend=afterany:$(IFS=:; echo "$*")"); fi
    PC_CORRECTION_STAGE=$stage PC_CORRECTION_SEED=$seed
    id=$(qsub -N "pc_${stage:0:1}$seed" -v "$vars" -o "$root/logs/${key}_$stamp.out" \
        -e "$root/logs/${key}_$stamp.err" "${deps[@]}" "$worker")
    [[ $id =~ ^[0-9]+([.][[:alnum:]._-]+)?$ ]] || die "Unexpected qsub response: $id"
    if [[ $stage == evaluate ]]; then printf '%s\n' "$@" > "$root/jobs/evaluate_$id.dependencies"; fi
    printf '%s\n' "$id" > "$root/jobs/$key.id.tmp"
    mv -- "$root/jobs/$key.id.tmp" "$root/jobs/$key.id"
    echo "$key $id" >&2; echo "$id"
}

histories=()
for seed in "${seeds[@]}"; do
    key=prepare_$seed
    if complete "$key"; then
        echo "Reuse completed $key" >&2
        continue
    fi
    id=${active[$key]:-}
    if [[ -z $id ]]; then
        id=$(queue prepare "$seed" "${barrier[@]}")
        barrier=("$id")
    else
        echo "Reuse active $key ($id)" >&2
    fi
    histories+=("$id")
done

old_analysis=${active[evaluate_0]:-}
if (( ${#histories[@]} == 0 )) && complete evaluate_0; then
    echo "Reuse completed analysis" >&2
else
    covered=false
    if [[ -n $old_analysis && -f $root/jobs/evaluate_$old_analysis.dependencies ]]; then
        covered=true
        for id in "${histories[@]}"; do
            if ! grep -Fxq -- "$id" "$root/jobs/evaluate_$old_analysis.dependencies"; then covered=false; break; fi
        done
    fi
    if [[ $covered == true ]]; then
        echo "Reuse active analysis ($old_analysis)" >&2
    else
        if [[ -n $old_analysis ]]; then histories+=("$old_analysis"); fi
        queue evaluate 0 "${histories[@]}" >/dev/null
    fi
fi
echo "Correction estimates and per-epoch comparisons: $root/reports/"
