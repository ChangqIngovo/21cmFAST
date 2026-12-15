#!/usr/bin/env bash
# Single explicit submission. No calculations, build or PBS dependencies here.
set -euo pipefail
if [[ ${1:-} == submit && $# -le 2 && ${2:-24} =~ ^(16|24|32)$ ]]; then
    mode=submit
    n=${2:-24}
elif [[ ${1:-} == plot && $# == 2 ]]; then
    mode=plot
    n=-
else
    echo "Usage: bash run_c2ray_equal_gadi.sh submit [16|24|32] | plot EXISTING_RUN_DIR" >&2
    exit 2
fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
revision=$(git rev-parse HEAD)
if [[ $(git branch --show-current) != research/pc-photon-accounting ]] ||
   ! git diff --quiet "$revision" -- research src/py21cmfast/src/Constants.c; then
    echo 'Use a clean research/pc-photon-accounting checkout.' >&2
    exit 2
fi
package=research/pc_transfer_emulator/photon_accounting
for file in "$package"/{c2ray_equal.py,c2ray_equal_es.py,c2ray_equal_gadi.pbs} src/py21cmfast/src/Constants.c; do
    git cat-file -e "$revision:$file"
done
base=/g/data/qp00/${USER:?}
runs=$base/21cmfast_runs
root=${C2_EQUAL_ROOT:-$runs/pc_c2ray_equal_L256}
pin=a363656ff1c3b4b4c7334f398578d8c469154515
source_run=-
parent=-
kind=-
upstream=-
options=()
if [[ $mode == submit ]]; then
    # Use only the existing Python/extension runtime. Both simulations are fresh.
    parent=${PC_LATE_PARENT:-}
    if [[ -z $parent ]]; then
        prior=${PC_ACCOUNTING_MATCHED:-$runs/pc_budget_match_L256_v1/b70792acd5ead0abdaa6f5755f3a38a511cac677}
        cfg=$(dirname "$prior")/campaign.json
        if [[ -f $cfg ]]; then
            parent=$(python3 -I -S -c 'import json,sys;print(json.load(open(sys.argv[1])).get("parent",""))' "$cfg")
        fi
    fi
    parent=${parent:-$runs/pc32_L256_64seeds_portable_v1}
    for name in runtime.env python_path.txt compiler_path.txt native_source_path.txt; do
        [[ -r $parent/$name ]] || { echo "Missing $parent/$name. Set PC_LATE_PARENT." >&2; exit 2; }
    done
    parent=$(realpath "$parent")
    upstream=${C2_UPSTREAM_REPO:-${C2_CACHE_ROOT:-$base/c2ray_cache}/C2-Ray3Dm1D_Helium.git}
    if git -C "$upstream" cat-file -e "$pin^{commit}" 2>/dev/null; then
        kind=git
    else
        kind=tree
        if [[ -z ${C2_UPSTREAM_REPO:-} ]]; then
            upstream=$runs/c2ray_teacher_3b07aff671_20261026T082902_ApQo/upstream
        fi
        [[ -d $upstream/code && -d $upstream/tables ]] || {
            echo "Missing pinned C²-Ray. Set C2_UPSTREAM_REPO to a local git mirror or source tree." >&2
            exit 2
        }
    fi
    upstream=$(realpath "$upstream")
    options=(-N "c2eq$n")
else
    source_run=$(realpath -e "$2")
    for file in es/manifest.json rt/summary.json rt/{falling,rising}/native_output.bin; do
        [[ -r $source_run/$file ]] || { echo "Missing $source_run/$file" >&2; exit 2; }
    done
    options=(-N c2eqplot -l ncpus=4,mem=16GB,jobfs=4GB,walltime=01:00:00)
fi
mkdir -p "$root"
root=$(realpath "$root")
[[ $root =~ ^/[A-Za-z0-9_./-]+$ && $repo$upstream$parent$source_run != *$'\n'* ]] || exit 2
export PC_C2_EQUAL_RUN
PC_C2_EQUAL_RUN=$(mktemp -d "$root/${revision:0:10}_${mode}_XXXXXX")
run=$PC_C2_EQUAL_RUN
printf '%s\n' "$revision" "$repo" "$mode" "$n" "$parent" "$kind" "$pin" "$upstream" "$source_run" > "$run/inputs.txt"
git show "$revision:$package/c2ray_equal_gadi.pbs" > "$run/job.pbs"
if [[ $mode == submit ]]; then
    echo "21cmFAST + native C²-Ray, both N=$n, L=256 cMpc, seed 107031, falling + rising, 48 endpoints"
fi
echo "D=$run"
echo "Comparison: $run/results/comparison.pdf"
echo "Progress: tail -f $run/worker.log"
qsub -m n -v PC_C2_EQUAL_RUN "${options[@]}" -o "$run/pbs.log" "$run/job.pbs" | tee "$run/job_id.txt"
