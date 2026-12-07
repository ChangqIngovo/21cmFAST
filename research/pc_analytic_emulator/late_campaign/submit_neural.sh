#!/usr/bin/env bash
# Queue native/PC history preparation and train a standalone neural emulator.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
base=/g/data/qp00/sz4640
entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
[[ $# == 0 ]] || die "Usage: bash submit_neural.sh"
repo=$(git -C "$entry" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse HEAD)
package=research/pc_analytic_emulator
campaign=$package/late_campaign
export PC_LATE_PARENT PC_LATE_SERIES PC_CORE_ROOT PC_ISLAND_CACHE PC_ISLAND_ROOT PC_CORRECTION_ROOT PC_NEURAL_ROOT
PC_LATE_PARENT=$(realpath -m -- "${PC_LATE_PARENT:-$base/21cmfast_runs/pc32_L256_64seeds_portable_v1}")
PC_LATE_SERIES=$(realpath -m -- "${PC_LATE_SERIES:-$base/Gadi_PC_L256_z20_to_3}")
PC_ISLAND_CACHE=$(realpath -m -- "${PC_ISLAND_CACHE:-$base/21cmfast_runs/verify_late_L256_N128_v1}")
PC_ISLAND_ROOT=$(realpath -m -- "${PC_ISLAND_ROOT:-$base/21cmfast_runs/islands_L256_N128_v1}")
PC_CORE_ROOT=$(realpath -m -- "${PC_CORE_ROOT:-$base/21cmfast_runs/core_weights_L256_N128_v1}")
PC_CORRECTION_ROOT=$(realpath -m -- "${PC_CORRECTION_ROOT:-$base/21cmfast_runs/pc_correction_L256_N128_v1}")
PC_NEURAL_ROOT=$(realpath -m -- "${PC_NEURAL_ROOT:-$base/21cmfast_runs/pc_neural_L256_N128_v1}")
root=$PC_NEURAL_ROOT
inputs=("$PC_LATE_PARENT" "$PC_LATE_SERIES" "$PC_ISLAND_CACHE" "$PC_ISLAND_ROOT" "$PC_CORE_ROOT" "$PC_CORRECTION_ROOT")
for source in "${inputs[@]}" "$repo"; do
    [[ $root != "$source" && $root != "$source/"* && $source != "$root/"* ]] || die "Choose separate output: $source"
done
for path in "$PC_LATE_PARENT"/{runtime.env,python_path.txt,compiler_path.txt,native_source_path.txt,prepared.sha256,source.sha256,bundle.sha256,native_source.sha256,native_binary.sha256,python.sha256,compiler.sha256} "$PC_LATE_SERIES/SHA256SUMS" "$PC_LATE_PARENT/evaluation/protocol.json"; do
    [[ -s $path ]] || die "Missing prepared physics runtime: $path"
done
for prog in qsub qstat flock sha256sum; do command -v "$prog" >/dev/null || die "Missing $prog"; done
mkdir -p "$root/jobs" "$root/logs"
exec 9>"$root/jobs/submit.lock"
flock -n 9 || die "Another neural submission is in progress"
temp=$(mktemp -d "$root/.checkout.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
# The independent sampling experiment has its own frozen release and workers.
git -C "$repo" archive "$commit" "$package" \
    ":(exclude)$campaign/submit_sampling.sh" \
    ":(exclude,glob)$campaign/neural_runtime/sampling_*" \
    ":(exclude,glob)$campaign/neural_runtime/test_sampling_*" | tar -x -C "$temp"
(cd "$temp" && find "$package" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.pbs' -o -name '*.cpp' -o -name '*.h' \) \
    -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > sources.sha256)
printf '%s\n' "${inputs[@]}" > "$temp/inputs.txt"
sha256sum "$PC_LATE_PARENT/evaluation/protocol.json" > "$temp/teacher_protocol.sha256"
sha256sum "$PC_LATE_PARENT/evaluation/protocol.json" "$PC_LATE_SERIES/SHA256SUMS" "$PC_LATE_PARENT"/{prepared,source,bundle,native_source,native_binary,python,compiler}.sha256 >> "$temp/inputs.txt"
printf '%s\n' "$commit" > "$temp/commit.txt"
# Submission runs from Git. Queued workers run only from the frozen release.
worker_sources() {
    awk -v launcher="$campaign/submit_neural.sh" -v test="$campaign/neural_runtime/test_submit_neural.py" \
        '$2 != launcher && $2 != test' "$1"
}
same_worker_sources() {
    [[ -s $1 && -s $2 ]] && cmp -s <(worker_sources "$1") <(worker_sources "$2")
}
# Keep the failed campaign's immutable checkout and its native/PC checkpoints.
# Pending jobs launched by the old script continue to use the original code.
PC_NEURAL_CODE="$root/code"
if [[ -d $PC_NEURAL_CODE ]]; then
    cmp -s "$temp/inputs.txt" "$PC_NEURAL_CODE/inputs.txt" || die "Frozen physics inputs differ from this run."
    if ! same_worker_sources "$temp/sources.sha256" "$PC_NEURAL_CODE/sources.sha256"; then
        legacy=74f53e3c6f2017d2ddeb80d6959fbd474659e820
        [[ $(<"$PC_NEURAL_CODE/commit.txt") == "$legacy" ]] || die "Incompatible frozen code. Choose a new PC_NEURAL_ROOT."
        (cd "$PC_NEURAL_CODE" && sha256sum -c --quiet sources.sha256 teacher_protocol.sha256)
        # This repair only changes teacher auditing and job orchestration. Require
        # byte-identical sources for the emulator, solver and remaining pipeline.
        unchanged() {
            awk -v pkg="$package/" -v campaign="$campaign/" '
                $2 == pkg "data.py" || $2 == campaign "submit_neural.sh" {next}
                index($2, campaign "neural_runtime/") == 1 {
                    name=substr($2,length(campaign "neural_runtime/")+1)
                    if (name ~ /^(gadi[.]py|teacher_audit[.]py|worker[.]pbs|test_[^/]+[.]py)$/) next
                }
                {print}
            ' "$1"
        }
        cmp -s <(unchanged "$temp/sources.sha256") <(unchanged "$PC_NEURAL_CODE/sources.sha256") ||
            die "Model or solver code differs from the repair baseline. Choose a new PC_NEURAL_ROOT."
        PC_NEURAL_CODE="$root/code-audit-repair"
    fi
fi
if [[ -d $PC_NEURAL_CODE ]]; then
    same_worker_sources "$temp/sources.sha256" "$PC_NEURAL_CODE/sources.sha256" &&
        cmp -s "$temp/inputs.txt" "$PC_NEURAL_CODE/inputs.txt" ||
        die "Frozen repair code or inputs differ. Choose a new PC_NEURAL_ROOT."
    (cd "$PC_NEURAL_CODE" && sha256sum -c --quiet sources.sha256 teacher_protocol.sha256)
else
    mv -- "$temp" "$PC_NEURAL_CODE"
fi
export PC_NEURAL_CODE PC_NEURAL_STAGE PC_NEURAL_SEED
vars=PC_NEURAL_ROOT,PC_NEURAL_CODE,PC_CORRECTION_ROOT,PC_CORE_ROOT,PC_ISLAND_CACHE,PC_ISLAND_ROOT,PC_LATE_PARENT,PC_LATE_SERIES,PC_NEURAL_STAGE,PC_NEURAL_SEED
worker="$PC_NEURAL_CODE/$campaign/neural_runtime/worker.pbs"
stamp=$(date -u +%Y%m%dT%H%M%S)_$$
seeds=(77011 77012 77013 77021 88231 88241)
complete() {
    [[ -s $root/jobs/$1.sha256 ]] && (cd "$root" && sha256sum -c --status "jobs/$1.sha256")
}

declare -A active=()
prior_eval=
# An old submission stores no code marker and uses root/code.
barrier=()
# A previous submission can stop before its analysis job, or one seed can fail
# while later jobs are running. Place new work after every outstanding old job.
for key in "${seeds[@]/#/prepare_}" evaluate_0; do
    [[ -s $root/jobs/$key.id ]] || continue
    id=$(<"$root/jobs/$key.id")
    if status=$(qstat -f "$id" 2>&1); then
        if [[ $status =~ job_state[[:space:]]*=[[:space:]]*[QHRWSTBE] ]]; then
            release=code
            [[ ! -f $root/jobs/$id.release ]] || release=$(<"$root/jobs/$id.release")
            if [[ $key == evaluate_0 ]]; then
                # PBS can retain a held afterok job whose preparation has failed.
                # It can never release a repair queued behind it.
                if [[ -f $root/jobs/$id.release && $status =~ job_state[[:space:]]*=[[:space:]]*[QHW] ]]; then
                    stale=false
                    for seed in "${seeds[@]}"; do
                        prep=prepare_$seed
                        if [[ -z ${active[$prep]:-} && -s $root/jobs/$prep.id && -f $root/jobs/evaluate_$id.dependencies ]] &&
                            grep -Fxq -- "$(<"$root/jobs/$prep.id")" "$root/jobs/evaluate_$id.dependencies" &&
                            ! complete "$prep"; then stale=true; break; fi
                    done
                    if [[ $stale == true ]]; then continue; fi
                fi
                prior_eval=$id
            fi
            if [[ $release == "${PC_NEURAL_CODE##*/}" ]]; then active[$key]=$id; fi
            barrier+=("$id")
        fi
    else
        case ${status,,} in
            *"unknown job id"*|*"job has finished"*) continue ;;
            *) die "qstat for $id failed: $status" ;;
        esac
    fi
done

queue() {
    local stage=$1 seed=$2 key="$1_$2" id
    shift 2
    local deps=() conditions=() condition=afterany
    if [[ $stage == evaluate ]]; then condition=afterok; fi
    if (( $# )); then conditions+=("$condition:$(IFS=:; echo "$*")"); fi
    if [[ $stage == evaluate && -n $prior_eval ]]; then conditions+=("afterany:$prior_eval"); fi
    if (( ${#conditions[@]} )); then deps=(-W "depend=$(IFS=,; echo "${conditions[*]}")"); fi
    PC_NEURAL_STAGE=$stage PC_NEURAL_SEED=$seed
    id=$(qsub -N "nn_${stage:0:1}$seed" -v "$vars" -o "$root/logs/${key}_$stamp.out" \
        -e "$root/logs/${key}_$stamp.err" "${deps[@]}" "$worker")
    [[ $id =~ ^[0-9]+([.][[:alnum:]._-]+)?$ ]] || die "Unexpected qsub response: $id"
    if [[ $stage == evaluate ]]; then printf '%s\n' "$@" > "$root/jobs/evaluate_$id.dependencies"; fi
    printf '%s\n' "${PC_NEURAL_CODE##*/}" > "$root/jobs/$id.release"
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
        queue evaluate 0 "${histories[@]}" >/dev/null
    fi
fi
echo "Neural model and per-epoch comparisons: $root/reports/"
