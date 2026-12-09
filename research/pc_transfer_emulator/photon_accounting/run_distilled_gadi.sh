#!/usr/bin/env bash
# Fit the native-input emulator and compare it to the previous front on shared labels.
set -euo pipefail
action=${1:-run}
spatial=()
if [[ $action == train-spatial ]]; then action=spatial-train; fi
if [[ $action == spatial || $action == spatial-* ]]; then
    spatial=(--spatial)
    if [[ $action == spatial ]]; then action=run; else action=${action#spatial-}; fi
fi
case "$action" in train|train-status|predict|run|quick|quick-status|submit|watch|status) ;; *) echo 'Usage: run_distilled_gadi.sh train-spatial|spatial|spatial-status|spatial-predict|train|train-status|predict|run|quick|quick-status|submit|watch|status' >&2; exit 2 ;; esac
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
revision=$(git -C "$repo" rev-parse HEAD)
runs=/g/data/qp00/${USER:-$(id -un)}/21cmfast_runs
cache=${PC_ISLAND_CHECKOUT_ROOT:-$runs/pc_island_checkouts}
reference=b18004fcb766cd8507c2e463616b3c2ba0333f3f
parent=7b3a1233e1df070a58307b20e15219085f856b4d
previous=${PC_ISLAND_SUCCESSOR_ROOT:-$runs/pc_island_front_L256}/$parent/$reference
output=${PC_DISTILLED_ROOT:-$runs/pc_distilled_emulator_L256}/$revision
base_revision=531281dd2b043bef5914fde22978616e0194de69
reusable=${PC_DISTILLED_ROOT:-$runs/pc_distilled_emulator_L256}/$base_revision
extra=()
if (( ${#spatial[@]} )); then
    output=$output/spatial
    extra=("${spatial[@]}" --trained "$output/train")
fi
if [[ $action == quick || $action == quick-status ]]; then
    output=$output/late-only
    extra+=(--late-only)
    if [[ $action == quick ]]; then action=run; else action=status; fi
fi
pkg=research/pc_transfer_emulator/photon_accounting
if (( ${#spatial[@]} )) && [[ $action == run || $action == submit ]]; then
    # The full comparison must score exactly the checkpoint served by spatial-predict.
    bash "$repo/$pkg/run_distilled_gadi.sh" train-spatial
fi
if [[ $action == train-status && ! -s $output/train/campaign.json ]]; then
    echo "Training has not started. Model directory: $output/train/"
    exit
fi
if [[ $action == status && ! -f $previous/campaign.json ]]; then
    echo "Awaiting input campaign at $previous. Campaign output directory: $output"
    exit
fi
mkdir -p "$cache"
(
    flock -x 9
    checkout=("$revision")
    case "$action" in train|train-status|predict) ;; *) checkout+=("$reference");; esac
    for sha in "${checkout[@]}"; do
        if [[ ! -e $cache/$sha ]]; then
            git -C "$repo" worktree add --detach "$cache/$sha" "$sha"
        fi
        if [[ $(git -C "$cache/$sha" rev-parse HEAD) != "$sha" ]] ||
            ! git -C "$cache/$sha" diff --quiet HEAD -- research tools; then
            echo "Unexpected source revision or local edits in $cache/$sha" >&2
            exit 1
        fi
    done
) 9>"$cache/worktrees.lock"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load python3/3.12.1
if [[ $action == train || $action == train-status || $action == predict ]]; then
    study=${PC_ISLAND_STUDY:-${PC_ISLAND_ROOT:-$runs/pc_island_study_L256_v1}/d0d7e7e20048d930fa3f62317985039fce2821d8}
    angular=${PC_ISLAND_ANGULAR:-$runs/pc_angular_checks_L256_v1/c11b5bfc4d17b0123763996bdc88bfeb7cf508af}
    runtime=${PC_DISTILLED_RUNTIME:-}
    if [[ -z $runtime ]]; then
        runtime=$(python3 - "$output/train/campaign.json" "$study/campaign.json" "$angular/campaign.json" <<'PYR'
import json, sys
from pathlib import Path
for item in map(Path, sys.argv[1:]):
    if item.is_file():
        cfg = json.loads(item.read_text())
        path = cfg.get("runtime") or cfg.get("parent")
        if path:
            print(path)
            break
else:
    raise SystemExit("Set PC_DISTILLED_RUNTIME to the native Gadi runtime directory containing runtime.env and python_path.txt.")
PYR
)
    fi
    PC_MODULES=()
    source "$runtime/runtime.env"
    module --force purge
    module load "${PC_MODULES[@]}"
    unset PYTHONHOME
    export PYTHONPATH="$cache/$revision:$(<"$runtime/native_source_path.txt")"
    python_bin=$(<"$runtime/python_path.txt")
    output=$output/train
    if [[ $action == predict ]]; then
        shift
        if [[ $# -lt 3 || $# -gt 5 ]]; then
            echo 'Usage: bash run_distilled_gadi.sh predict INPUT.npz OUTPUT.npz REDSHIFT [BOX_CMPC] [PERIODS]' >&2
            exit 2
        fi
        entry=island_distilled_emulator
        weights=$output/emulator.json
        if (( ${#spatial[@]} )); then entry=island_spatial_gadi; weights=$output/trajectory.json; fi
        exec "$python_bin" -m "research.pc_transfer_emulator.photon_accounting.$entry" --model "${PC_DISTILLED_MODEL:-$weights}" --input "$1" --output "$2" --redshift "$3" --box-len "${4:-256}" --periods "${5:-8}"
    fi
    archive=${PC_ISLAND_V3_ROOT:-$runs/pc_island_v3_L256}/$parent
    exec "$python_bin" -m research.pc_transfer_emulator.photon_accounting.island_distilled_gadi_train "$action" "${spatial[@]}" --reuse-train "$reusable/train" --output "$output" --study "$study" --archive "$archive" --runtime "$runtime" --revision "$revision"
fi
references_ready() {
    [[ -s $previous/summary.json && -s $previous/front.json ]] &&
    python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["full_reference_coverage"])' "$previous/summary.json"
}
if [[ $action == run && $output == */late-only && ! -s $previous/front.json ]]; then
    echo "The quick comparison needs the previous front checkpoint at $previous/front.json. Use run to prepare it." >&2
    exit 1
fi
if [[ $action == run && $output != */late-only ]] && ! references_ready; then
    # Prior submissions use the same pinned paths and reconnect to their existing PBS allocations.
    bash "$cache/$reference/$pkg/run_island_research_gadi.sh" run
    flock -s "$cache/research-$reference.lock" true
    if ! references_ready; then
        echo "Reference archive incomplete at $previous. Check the pinned reference campaign status and rerun." >&2
        exit 1
    fi
fi
if [[ ! -s $previous/campaign.json ]]; then
    echo "Missing input archive at $previous. Use the run action to prepare it." >&2
    exit 1
fi
runtime=$(python3 - "$previous/campaign.json" <<'PY'
import json,sys
from pathlib import Path
folder = Path(json.loads(Path(sys.argv[1]).read_text())["study"])
print(json.loads((folder/"campaign.json").read_text())["parent"])
PY
)
PC_MODULES=()
source "$runtime/runtime.env"
module --force purge
module load "${PC_MODULES[@]}"
unset PYTHONHOME
export PYTHONPATH="$cache/$revision:$(<"$runtime/native_source_path.txt")"
entry=("$(<"$runtime/python_path.txt")" -m research.pc_transfer_emulator.photon_accounting.island_distilled_gadi)
args=("${extra[@]}" --previous "$previous" --revision "$revision" --output "$output")
if [[ $action == run ]]; then
    "${entry[@]}" submit "${args[@]}"
    exec "${entry[@]}" watch "${args[@]}"
fi
exec "${entry[@]}" "$action" "${args[@]}"
