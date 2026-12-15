#!/usr/bin/env bash
# One offline job per explicit submission. This launcher reads only metadata.
set -euo pipefail
if ! [[ ( $# == 2 && ${1:-} == submit ) || ( $# == 3 && ${1:-} == plot ) ]]; then
    echo 'Usage: bash run_c2ray_es_gadi.sh submit PILOT_RESULTS | plot PILOT_RESULTS ES_DIR' >&2
    exit 2
fi
mode=$1
pilot=$(realpath -e "$2")
es=-
if [[ $mode == plot ]]; then es=$(realpath -e "$3"); fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
revision=$(git rev-parse HEAD)
if [[ $(git branch --show-current) != research/pc-photon-accounting ]] ||
   ! git diff --quiet "$revision" -- research src/py21cmfast/src/Constants.c; then
    echo 'Use a clean research/pc-photon-accounting checkout.' >&2
    exit 2
fi
code=research/pc_transfer_emulator/photon_accounting
for file in "$code"/{c2ray_es_replay.py,c2ray_es_compare.py,c2ray_es_gadi.pbs} src/py21cmfast/src/Constants.c; do
    git cat-file -e "$revision:$file"
done
runs=/g/data/qp00/${USER:?}/21cmfast_runs
spec=$(python3 -I -S - "$pilot" "$es" "$runs" <<'PY'
import json
import os
import sys
from pathlib import Path

def require(path):
    if not (path.is_file() and os.access(path, os.R_OK)):
        sys.exit(f"Missing required file {path}")

def read(path):
    require(path)
    return json.loads(path.read_text())

pilot, es, runs = map(Path, sys.argv[1:])
summary, pair = read(pilot / "summary.json"), read(pilot / "pair.json")
if (summary.get("complete") is not True or summary.get("epochs") != 48
        or pair.get("seed") != 107031 or pair.get("mode") != "matched"
        or pair.get("rt_dimension") != 16 or pair.get("source_dimension") != 128
        or pair.get("box_len") != 256):
    sys.exit("Expected the completed L256 seed 107031 matched C2-Ray pilot")
for arm in ("falling", "rising"):
    for name in ("input.bin", "input_manifest.json", "source.npz"):
        require(pilot / "inputs" / arm / name)
    for name in ("summary.json", "native_output.bin", "xHI.npz", "transport.json"):
        require(pilot / arm / name)

if es != Path("-"):
    if read(es / "manifest.json").get("complete") is not True:
        sys.exit("ES replay is incomplete")
    print("-\n-")
else:
    matched = Path(pair["matched"])
    if not matched.is_absolute():
        sys.exit("Expected an absolute matched archive path")
    for arm in ("falling", "rising"):
        for z in ("z20", "z3"):
            for name in ("match.json", "native.npz", "stock_receipt.json"):
                require(matched / "native" / f"fid_{arm}" / "seed107031" / z / name)
    campaign = matched.parent / "campaign.json"
    config = read(campaign) if campaign.is_file() else {}
    default = config.get("parent", runs / "pc32_L256_64seeds_portable_v1")
    parent = Path(os.environ.get("PC_LATE_PARENT", default)).resolve()
    for name in ("runtime.env", "python_path.txt", "native_source_path.txt", "compiler_path.txt"):
        require(parent / name)
    print(matched)
    print(parent)
PY
)
mapfile -t paths <<< "$spec"
[[ ${#paths[@]} == 2 && $repo$pilot$es != *$'\n'* ]]
root=${C2_ES_ROOT:-$runs/pc_c2ray_es}
mkdir -p "$root"
root=$(realpath "$root")
[[ $root =~ ^/[A-Za-z0-9_./-]+$ ]] || { echo 'Use a simple PBS output path.' >&2; exit 2; }
export PC_C2_ES_RUN
PC_C2_ES_RUN=$(mktemp -d "$root/${revision:0:10}_XXXXXX")
run=$PC_C2_ES_RUN
options=()
if [[ $mode == submit ]]; then
    es=$run/es
else
    options=(-N c2esplot -l ncpus=4,mem=16GB,jobfs=4GB,walltime=01:00:00)
fi
printf '%s\n' "$revision" "$repo" "$mode" "$pilot" "$es" "${paths[@]}" > "$run/inputs.txt"
git show "$revision:$code/c2ray_es_gadi.pbs" > "$run/job.pbs"
echo "C2-Ray pilot: $pilot"
echo "21cmFAST fields: $es"
echo "Comparison: $run/results/comparison.pdf"
echo "Worker log: $run/worker.log"
qsub -m n -v PC_C2_ES_RUN "${options[@]}" -o "$run/pbs.log" "$run/job.pbs" | tee "$run/job_id.txt"
