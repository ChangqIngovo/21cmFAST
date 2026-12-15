#!/usr/bin/env bash
# One offline pilot. No renewals, dependencies, numerical work or network access.
set -euo pipefail
if [[ $# != 1 || $1 != submit ]]; then
    echo 'Usage: bash run_c2ray_matched_gadi.sh submit' >&2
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
module_path=research/pc_transfer_emulator/photon_accounting
git cat-file -e "$revision:$module_path/c2ray_matched.py"
git cat-file -e "$revision:src/py21cmfast/src/Constants.c"
base=/g/data/qp00/${USER:?}
runs=$base/21cmfast_runs
matched=${PC_ACCOUNTING_MATCHED:-$runs/pc_budget_match_L256_v1/b70792acd5ead0abdaa6f5755f3a38a511cac677}
for arm in falling rising; do
    for file in match.json native.npz stock_receipt.json; do
        path=$matched/native/fid_$arm/seed107031/z20/$file
        [[ -r $path ]] || { echo "Missing input: $path" >&2; exit 2; }
    done
done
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
root=${C2_RUN_ROOT:-$runs/pc_c2ray_matched}
mkdir -p "$root"
export PC_C2RAY_RUN
PC_C2RAY_RUN=$(mktemp -d "$(realpath "$root")/${revision:0:10}_XXXXXX")
[[ $PC_C2RAY_RUN =~ ^/[A-Za-z0-9_./-]+$ ]] || { echo 'Use a simple PBS output path.' >&2; exit 2; }
printf '%s\n' "$revision" "$repo" "$(realpath "$matched")" "$kind" "$pin" "$(realpath "$upstream")" > "$PC_C2RAY_RUN/inputs.txt"
git show "$revision:$module_path/c2ray_matched_gadi.pbs" > "$PC_C2RAY_RUN/job.pbs"
echo "Pilot results: $PC_C2RAY_RUN/results"
echo "Worker log: $PC_C2RAY_RUN/worker.log"
qsub -m n -v PC_C2RAY_RUN -o "$PC_C2RAY_RUN/pbs.log" "$PC_C2RAY_RUN/job.pbs" |
    tee "$PC_C2RAY_RUN/job_id.txt"
