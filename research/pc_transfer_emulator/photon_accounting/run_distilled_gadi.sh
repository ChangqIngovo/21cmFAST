#!/usr/bin/env bash
# Fit the native-input emulator and compare it to the previous front on shared labels.
set -euo pipefail
action=${1:-run}
if [[ $action == spatial-watch ]]; then action=spatial-status; fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
revision=$(git -C "$repo" rev-parse HEAD)
runs=/g/data/qp00/${USER:-$(id -un)}/21cmfast_runs
cache=${PC_ISLAND_CHECKOUT_ROOT:-$runs/pc_island_checkouts}
reference=b18004fcb766cd8507c2e463616b3c2ba0333f3f
parent=7b3a1233e1df070a58307b20e15219085f856b4d
previous=${PC_ISLAND_SUCCESSOR_ROOT:-$runs/pc_island_front_L256}/$parent/$reference
output=${PC_DISTILLED_ROOT:-$runs/pc_distilled_emulator_L256}/$revision
pkg=research/pc_transfer_emulator/photon_accounting
case "$action" in
    competition-search|competition-search-status|competition-search-retry|competition-candidate|competition-retry|competition-status|response-candidate|response-retry|response-status|geometry-candidate|geometry-retry|geometry-status|spatial|spatial-run|spatial-submit|spatial-candidate|spatial-candidate-status|spatial-reset|spatial-recover|spatial-quick|spatial-quick-submit|spatial-status|spatial-quick-status|spatial-train|train-spatial|spatial-train-status|train|train-status|predict|spatial-predict)
        shift
        # Read metadata and submit the PBS dependency graph. All field work runs in workers.
        args=(--repo "$repo" --revision "$revision" --root "${PC_DISTILLED_ROOT:-$runs/pc_distilled_emulator_L256}")
        if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
        module load python3/3.12.1
        if [[ $action == *status ]]; then
            PYTHONPATH="$repo" exec python3 -m research.pc_transfer_emulator.photon_accounting.island_pbs_submit "${args[@]}" "$action" "$@"
        fi
        study=${PC_ISLAND_STUDY:-${PC_ISLAND_ROOT:-$runs/pc_island_study_L256_v1}/d0d7e7e20048d930fa3f62317985039fce2821d8}
        angular=${PC_ISLAND_ANGULAR:-$runs/pc_angular_checks_L256_v1/c11b5bfc4d17b0123763996bdc88bfeb7cf508af}
        work=${PC_ISLAND_SUCCESSOR_WORK:-${PC_ISLAND_V3_ROOT:-$runs/pc_island_v3_L256}/$parent}
        runtime=${PC_DISTILLED_RUNTIME:-}
        if [[ -z $runtime ]]; then
            runtime=$(PYTHONPATH="$repo" python3 -m research.pc_transfer_emulator.photon_accounting.island_pbs_submit \
                "${args[@]}" --study "$study" --angular "$angular" --resolve-runtime "$action" "$@")
        fi
        if [[ $action == competition-search* ]]; then
            for input in runtime.env python_path.txt native_source_path.txt compiler_path.txt; do
                if [[ ! -s "$runtime/$input" ]]; then
                    echo "Missing $runtime/$input. Set PC_DISTILLED_RUNTIME to the original native runtime directory and repeat $action." >&2
                    exit 1
                fi
            done
        fi
        PC_MODULES=()
        source "$runtime/runtime.env"
        module --force purge
        module load "${PC_MODULES[@]}"
        unset PYTHONHOME
        export PYTHONPATH="$repo:$(<"$runtime/native_source_path.txt")"
        exec "$(<"$runtime/python_path.txt")" -m research.pc_transfer_emulator.photon_accounting.island_pbs_submit \
            "${args[@]}" --runtime "$runtime" --study "$study" --work "$work" --angular "$angular" \
            --previous "$previous" --path-root "${PC_SUCCESSOR_PATH_ROOT:-$runs/pc_teacher_path_audit_L256}" "$action" "$@"
        ;;
    run|quick|submit|watch|status|quick-status) ;;
    *) echo 'Usage: run_distilled_gadi.sh competition-search|competition-search-status|competition-search-retry|competition-candidate|competition-retry|competition-status|response-candidate|response-retry|response-status|geometry-candidate|geometry-retry|geometry-status|spatial-candidate|spatial-candidate-status|spatial-submit|spatial-reset|spatial-recover|train-spatial|spatial-predict|spatial-status|spatial-quick|run|quick|submit|watch|status' >&2; exit 2 ;;
esac
extra=()
if [[ $action == quick || $action == quick-status ]]; then
    output=$output/late-only
    extra=(--late-only)
    if [[ $action == quick ]]; then action=run; else action=status; fi
fi
if [[ $action == status && ! -f $previous/campaign.json ]]; then
    echo "Awaiting input campaign at $previous. Campaign output directory: $output"
    exit
fi
mkdir -p "$cache"
(
    flock -x 9
    checkout=("$revision" "$reference")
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
