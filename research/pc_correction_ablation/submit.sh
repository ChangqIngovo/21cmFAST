#!/usr/bin/env bash
# Submit the frozen-fit correction ablation after the teacher-mass diagnostic.
set -euo pipefail
[[ $# == 0 ]] || { echo "Usage: bash submit.sh" >&2; exit 2; }
repo=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
package=research/pc_correction_ablation
diagnostic=research/pc_mass_diagnostic
root=$(realpath -e -- "${PC_SAMPLING_ROOT:-/g/data/qp00/sz4640/21cmfast_runs/pc_neural_L256_N128_sampling_v1}")
baseline=$(<"$root/code/baseline.txt")
(cd "$root" && sha256sum -c --quiet jobs/fit_12.sha256 diagnostics/jobs/teacher_mass_n12.sha256)
(cd "$baseline" && sha256sum -c --quiet "$root/code/baseline.sha256")

jobs="$root/diagnostics/jobs"
key=correction_ablation_n12
mkdir -p "$jobs"
exec 9>"$jobs/$key.submit.lock"
flock -n 9 || { echo "Another ablation submission is in progress" >&2; exit 1; }
if [[ -e $jobs/$key.sha256 ]]; then
    (cd "$root" && sha256sum -c --quiet "$jobs/$key.sha256")
    echo "Completed ablation: $root/diagnostics/$key/summary.json"
    exit 0
fi

if [[ -s $jobs/$key.id ]]; then
    id=$(<"$jobs/$key.id")
    if status=$(qstat -f "$id" 2>&1); then
        [[ $status =~ job_state[[:space:]]*=[[:space:]]*([A-Z]) ]] || { echo "$status" >&2; exit 1; }
        case ${BASH_REMATCH[1]} in
            Q|H|R|W|S|T|B|E) echo "Active ablation: $id"; exit 0 ;;
            F|C|X) ;;
            *) echo "Unknown PBS state for $id: $status" >&2; exit 1 ;;
        esac
    else
        case ${status,,} in
            *"unknown job id"*|*"job has finished"*) ;;
            *) echo "qstat for $id failed: $status" >&2; exit 1 ;;
        esac
    fi
fi

commit=$(git -C "$repo" rev-parse HEAD)
candidate_tree=$(git -C "$repo" rev-parse "$commit:$package")
diagnostic_tree=$(git -C "$repo" rev-parse "$commit:$diagnostic")
releases="$root/diagnostics/code"
release="$releases/ablation-$candidate_tree-$diagnostic_tree"
mkdir -p "$releases"
if [[ ! -d $release ]]; then
    tmp=$(mktemp -d "$releases/.archive.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    git -C "$repo" archive "$commit" "$package" "$diagnostic" | tar -x -C "$tmp"
    (cd "$tmp" && find "$package" "$diagnostic" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > sources.sha256)
    mv -- "$tmp" "$release"
fi
(cd "$release" && sha256sum -c --quiet sources.sha256)
export PC_SAMPLING_ROOT="$root" PC_ABLATION_CODE="$release"
stamp=$(date -u +%Y%m%dT%H%M%S)_$$
id=$(qsub -N pc_ablate_n12 -v PC_SAMPLING_ROOT,PC_ABLATION_CODE \
    -o "$jobs/${key}_$stamp.out" -e "$jobs/${key}_$stamp.err" "$release/$package/worker.pbs")
[[ $id =~ ^[0-9]+([.][[:alnum:]._-]+)?$ ]] || { echo "Unexpected qsub response: $id" >&2; exit 1; }
printf '%s\n' "$id" > "$jobs/$key.id.tmp"
mv -- "$jobs/$key.id.tmp" "$jobs/$key.id"
echo "Ablation job $id"
echo "Progress: $jobs/${key}_$stamp.out"
echo "Errors: $jobs/${key}_$stamp.err"
echo "Result: $root/diagnostics/$key/summary.json"
