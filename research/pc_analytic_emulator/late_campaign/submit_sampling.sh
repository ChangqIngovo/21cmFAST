#!/usr/bin/env bash
# Submit a serialized 32-core learning curve against the original development seed.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
[[ $# == 0 ]] || die "Usage: bash submit_sampling.sh"
runs=/g/data/qp00/sz4640/21cmfast_runs
repo=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
commit=$(git -C "$repo" rev-parse HEAD)
package=research/pc_analytic_emulator
campaign=$package/late_campaign
export PC_NEURAL_ROOT PC_SAMPLING_ROOT PC_SAMPLING_CODE
PC_NEURAL_ROOT=$(realpath -e -- "${PC_NEURAL_ROOT:-$runs/pc_neural_L256_N128_v1}")
PC_SAMPLING_ROOT=$(realpath -m -- "${PC_SAMPLING_ROOT:-$runs/pc_neural_L256_N128_sampling_v1}")
root=$PC_SAMPLING_ROOT
PC_SAMPLING_CODE=$root/code

# The recorded paths and manifest hashes are shared by code and code-audit-repair.
inputs=$PC_NEURAL_ROOT/code/inputs.txt
[[ -s $inputs ]] || die "Missing original neural campaign inputs: $inputs"
mapfile -t -n 6 paths < "$inputs"
[[ ${#paths[@]} == 6 ]] || die "Incomplete paths in $inputs"
export PC_LATE_PARENT PC_LATE_SERIES PC_ISLAND_CACHE PC_ISLAND_ROOT PC_CORE_ROOT PC_CORRECTION_ROOT
PC_LATE_PARENT=${paths[0]}
PC_LATE_SERIES=${paths[1]}
PC_ISLAND_CACHE=${paths[2]}
PC_ISLAND_ROOT=${paths[3]}
PC_CORE_ROOT=${paths[4]}
PC_CORRECTION_ROOT=${paths[5]}
for path in "$repo" "$PC_NEURAL_ROOT" "${paths[@]}"; do
    [[ $root != "$path" && $root != "$path/"* && $path != "$root/"* ]] || die "Choose separate sampling output: $path"
done
for cmd in qsub qstat flock sha256sum; do command -v "$cmd" >/dev/null || die "Missing $cmd"; done
tail -n +7 "$inputs" | sha256sum -c --quiet -
original=(jobs/prepare_77011.sha256 jobs/prepare_77012.sha256 jobs/prepare_77013.sha256
          jobs/prepare_88231.sha256 jobs/evaluate_0.sha256)
(cd "$PC_NEURAL_ROOT" && sha256sum -c --quiet "${original[@]}")

mkdir -p "$root/jobs" "$root/logs"
exec 9>"$root/jobs/submit.lock"
flock -n 9 || die "Another sampling submission is in progress"
tmp=$(mktemp -d "$root/.checkout.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
git -C "$repo" archive "$commit" "$package" | tar -x -C "$tmp"
(cd "$tmp" && find "$package" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > sources.sha256)
printf '%s\n' "$commit" > "$tmp/commit.txt"
printf '%s\n' "$PC_NEURAL_ROOT" > "$tmp/baseline.txt"
(cd "$PC_NEURAL_ROOT" && sha256sum code/inputs.txt "${original[@]}") > "$tmp/baseline.sha256"
if [[ -d $PC_SAMPLING_CODE ]]; then
    for file in sources.sha256 baseline.txt baseline.sha256; do
        cmp -s "$tmp/$file" "$PC_SAMPLING_CODE/$file" || die "Frozen $file changed. Use a separate PC_SAMPLING_ROOT."
    done
    (cd "$PC_SAMPLING_CODE" && sha256sum -c --quiet sources.sha256)
else
    mv -- "$tmp" "$PC_SAMPLING_CODE"
fi

# The encoder verifies the input identity and checksum before mapping these
# arrays read-only. New cache entries and lock files stay in the sampling run.
if [[ ! -d $root/native_exposures ]]; then
    mkdir -p "$tmp/cache"
    for cached in "$PC_NEURAL_ROOT"/native_exposures/*; do
        name=${cached##*/}
        [[ $name =~ ^[[:xdigit:]]{64}$ && -f $cached/fields.npy && -f $cached/receipt.json ]] || continue
        ln -s -- "$cached" "$tmp/cache/$name"
    done
    mv -- "$tmp/cache" "$root/native_exposures"
fi

first=(prepare_77014 prepare_77015 prepare_77016)
extra=(prepare_77017 prepare_77018 prepare_77019 prepare_77020 prepare_77022 prepare_77023)
steps=(fit_3 "${first[@]}" fit_6 "${extra[@]}" fit_12 compare)
declare -A active=() completed=()
barrier=()
for key in "${steps[@]}"; do
    if [[ -e $root/jobs/$key.sha256 ]]; then
        (cd "$root" && sha256sum -c --quiet "jobs/$key.sha256") || die "Invalid completed stage: $key"
        completed[$key]=1
        continue
    fi
    [[ -s $root/jobs/$key.id ]] || continue
    id=$(<"$root/jobs/$key.id")
    if status=$(qstat -f "$id" 2>&1); then
        [[ $status =~ job_state[[:space:]]*=[[:space:]]*([A-Z]) ]] || die "Unknown qstat response for $id: $status"
        case ${BASH_REMATCH[1]} in
            Q|H|R|W|S|T|B|E) active[$key]=$id; barrier+=("$id") ;;
            F|X|C) ;;
            *) die "Unrecognized state for $id: $status" ;;
        esac
    else
        case ${status,,} in
            *"unknown job id"*|*"job has finished"*) ;;
            *) die "qstat for $id failed: $status" ;;
        esac
    fi
done

# Run stages serially using afterany. Workers verify scientific prerequisites
# before computing, so a failed stage does not leave indefinitely held jobs.
export PC_SAMPLING_STEP
vars=PC_SAMPLING_STEP,PC_SAMPLING_ROOT,PC_SAMPLING_CODE,PC_NEURAL_ROOT,PC_LATE_PARENT,PC_LATE_SERIES,PC_ISLAND_CACHE,PC_ISLAND_ROOT,PC_CORE_ROOT,PC_CORRECTION_ROOT
stamp=$(date -u +%Y%m%dT%H%M%S)_$$
worker=$PC_SAMPLING_CODE/$campaign/neural_runtime/sampling_worker.pbs
for key in "${steps[@]}"; do
    if [[ -v completed[$key] ]]; then echo "Reuse completed $key"; continue; fi
    needs=()
    case $key in
        fit_6) needs=("${first[@]}") ;;
        fit_12) needs=("${first[@]}" "${extra[@]}") ;;
        compare) needs=(fit_3 fit_6 fit_12) ;;
    esac
    id=${active[$key]:-}
    pending=()
    reuse=true
    for pre in "${needs[@]}"; do
        [[ ! -v completed[$pre] ]] || continue
        dep=${active[$pre]:?Missing prerequisite job $pre}
        pending+=("$dep")
        if [[ -z $id || ! -f $root/jobs/$id.needs ]] || ! grep -Fxq -- "$dep" "$root/jobs/$id.needs"; then
            reuse=false
        fi
    done
    if [[ -n $id && $reuse == true ]]; then echo "Reuse active $key ($id)"; continue; fi

    opts=()
    if (( ${#barrier[@]} )); then opts+=(-W "depend=afterany:$(IFS=:; echo "${barrier[*]}")"); fi
    case $key in
        fit_6) opts+=(-q hugemem -l mem=256GB) ;;
        fit_12) opts+=(-q hugemem -l mem=384GB) ;;
    esac
    PC_SAMPLING_STEP=$key
    id=$(qsub -N "lc_${key/prepare_/p}" -v "$vars" "${opts[@]}" -o "$root/logs/${key}_$stamp.out" \
        -e "$root/logs/${key}_$stamp.err" "$worker")
    [[ $id =~ ^[0-9]+([.][[:alnum:]._-]+)?$ ]] || die "Unexpected qsub response: $id"
    printf '%s\n' "${pending[@]}" > "$root/jobs/$id.needs"
    printf '%s\n' "$id" > "$root/jobs/$key.id.tmp"
    mv -- "$root/jobs/$key.id.tmp" "$root/jobs/$key.id"
    active[$key]=$id
    barrier=("$id")
    echo "$key $id"
done
echo "Sampling comparison: $root/reports/"
