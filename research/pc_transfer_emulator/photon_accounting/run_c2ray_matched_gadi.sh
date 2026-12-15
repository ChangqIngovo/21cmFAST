#!/usr/bin/env bash
# One offline pilot. No renewals, dependencies, numerical work or network access.
set -euo pipefail
if ! [[ ( $# == 1 && ${1:-} == submit ) || ( ${1:-} == original && $# -le 2 ) ||
        ( $# == 2 && ${1:-} == catalog ) ]]; then
    echo 'Usage: bash run_c2ray_matched_gadi.sh submit | original [PILOT_RESULTS] | catalog PILOT_RESULTS' >&2
    exit 2
fi
mode=$1
pilot=
if [[ $# == 2 ]]; then
    [[ -n $2 && -d $2 ]] || { echo "Missing pilot results directory: $2" >&2; exit 2; }
    pilot=$(realpath "$2")
fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
revision=$(git rev-parse HEAD)
if [[ $(git branch --show-current) != research/pc-photon-accounting ]] ||
   ! git diff --quiet "$revision" -- research src/py21cmfast/src/Constants.c; then
    echo 'Use a clean research/pc-photon-accounting checkout.' >&2
    exit 2
fi
module_path=research/pc_transfer_emulator/photon_accounting
git cat-file -e "$revision:$module_path/c2ray_matched.py"
git cat-file -e "$revision:src/py21cmfast/src/Constants.c"
base=/g/data/qp00/${USER:?}
runs=$base/21cmfast_runs
root=${C2_RUN_ROOT:-$runs/pc_c2ray_matched}
name_args=()
if [[ $mode == original ]]; then
    git cat-file -e "$revision:$module_path/c2ray_original.py"
    if [[ -z $pilot ]]; then
        # Include queued jobs with no results directory yet.
        shopt -s nullglob
        prior=("$root"/fbe1124c57_*/)
        if [[ ${revision:0:10} != fbe1124c57 ]]; then
            prior+=("$root"/"${revision:0:10}"_*/)
        fi
        shopt -u nullglob
        if (( ${#prior[@]} > 1 )); then
            echo 'Multiple pilots. Use original PILOT_RESULTS with one completed results directory.' >&2
            printf '  %sresults\n' "${prior[@]}" >&2
            exit 2
        elif (( ${#prior[@]} == 1 )); then
            pilot=${prior[0]}results
        fi
    fi
    root=${C2_ORIGINAL_ROOT:-$runs/pc_c2ray_original}
    name_args=(-N c2orig16)
    if [[ -z $pilot ]]; then
        mode=both
        echo 'No prior pilot found. Running both builds in one job.'
    fi
elif [[ $mode == catalog ]]; then
    git cat-file -e "$revision:$module_path/c2ray_catalog_control.py"
    git cat-file -e "$revision:$module_path/c2ray_catalog.py"
    git cat-file -e "$revision:research/c2ray_teacher/catalog_driver.F90"
    root=${C2_CATALOG_ROOT:-$runs/pc_c2ray_catalog}
    name_args=(-N c2cat16)
fi
if [[ $mode == original || $mode == catalog ]]; then
    # The aggregate summary is published atomically after both arms finish.
    if [[ ! -r $pilot/summary.json ]] || ! python3 -I -S -c \
        'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("complete") is not True)' "$pilot/summary.json"; then
        echo "Pilot incomplete: $pilot. No job submitted." >&2
        exit 2
    fi
    for path in "$pilot"/{pair.json,build/build_manifest.json} \
                "$pilot"/inputs/{falling,rising}/{input.bin,source.npz,input_manifest.json} \
                "$pilot"/{falling,rising}/{summary.json,native_output.bin,xHI.npz}; do
        [[ -r $path ]] || { echo "Missing pilot file: $path" >&2; exit 2; }
    done
    echo "Reusing completed pilot: $pilot"
    input=$pilot
else
    input=${PC_ACCOUNTING_MATCHED:-$runs/pc_budget_match_L256_v1/b70792acd5ead0abdaa6f5755f3a38a511cac677}
    for arm in falling rising; do
        for file in match.json native.npz stock_receipt.json; do
            path=$input/native/fid_$arm/seed107031/z20/$file
            [[ -r $path ]] || { echo "Missing input: $path" >&2; exit 2; }
        done
    done
fi
pin=a363656ff1c3b4b4c7334f398578d8c469154515
upstream=${C2_UPSTREAM_REPO:-${C2_CACHE_ROOT:-$base/c2ray_cache}/C2-Ray3Dm1D_Helium.git}
if git -C "$upstream" cat-file -e "$pin^{commit}" 2>/dev/null; then
    kind=git
else
    kind=tree
    if [[ -z ${C2_UPSTREAM_REPO:-} ]]; then
        upstream=$runs/c2ray_teacher_3b07aff671_20261026T082902_ApQo/upstream
    fi
    if [[ ! -d $upstream/code || ! -d $upstream/tables ]]; then
        echo "Missing C²-Ray $pin. Set C2_UPSTREAM_REPO to its local git cache or extracted tree." >&2
        exit 2
    fi
fi
mkdir -p "$root"
export PC_C2RAY_RUN
PC_C2RAY_RUN=$(mktemp -d "$(realpath "$root")/${revision:0:10}_XXXXXX")
[[ $PC_C2RAY_RUN =~ ^/[A-Za-z0-9_./-]+$ ]] || { echo 'Use a simple PBS output path.' >&2; exit 2; }
printf '%s\n' "$revision" "$repo" "$(realpath "$input")" "$kind" "$pin" "$(realpath "$upstream")" "$mode" > "$PC_C2RAY_RUN/inputs.txt"
git show "$revision:$module_path/c2ray_matched_gadi.pbs" > "$PC_C2RAY_RUN/job.pbs"
echo "$mode results: $PC_C2RAY_RUN/results"
echo "Worker log: $PC_C2RAY_RUN/worker.log"
qsub -m n -v PC_C2RAY_RUN "${name_args[@]}" -o "$PC_C2RAY_RUN/pbs.log" "$PC_C2RAY_RUN/job.pbs" |
    tee "$PC_C2RAY_RUN/job_id.txt"
