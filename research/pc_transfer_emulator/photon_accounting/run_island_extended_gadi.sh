#!/usr/bin/env bash
# Attach the two historical pulse diagnostics to the established full-history campaign.
set -euo pipefail
action=${1:-run}
case "$action" in run|status) ;; *) echo 'Usage: run_island_extended_gadi.sh run|status' >&2; exit 2 ;; esac
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
runs=/g/data/qp00/$USER/21cmfast_runs
cache=${PC_ISLAND_CHECKOUT_ROOT:-$runs/pc_island_checkouts}
core=b18004fcb766cd8507c2e463616b3c2ba0333f3f
revision=$(git -C "$repo" rev-parse HEAD)
pkg=research/pc_transfer_emulator/photon_accounting
mkdir -p "$cache"
(
    flock -x 9
    for sha in "$core" "$revision"; do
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
core_scripts=$cache/$core/$pkg
current_scripts=$cache/$revision/$pkg
if [[ $action == status ]]; then
    bash "$core_scripts/run_island_research_gadi.sh" status
    if [[ -d ${PC_FIXED_FLUENCE_ROOT:-$runs/pc_fixed_fluence_focal_L256}/$revision ]]; then
        bash "$current_scripts/run_island_fixed_fluence_gadi.sh" status
    fi
    if [[ -d ${PC_DOSE_ROOT:-$runs/pc_teacher_dose_convergence_L256}/$revision ]]; then
        bash "$current_scripts/run_dose_convergence_gadi.sh" status
    fi
    exit
fi
exec 8>"$cache/extended-$revision.lock"
if ! flock -n -x 8; then
    echo "An extended validation driver is active. Inspect it with the status command."
    exit 0
fi
bash "$core_scripts/run_island_research_gadi.sh" all
# An earlier invocation can already be driving the same pinned full-history campaign.
flock -s "$cache/research-$core.lock" true
parent=$(basename "${PC_ISLAND_SUCCESSOR_WORK:-7b3a1233e1df070a58307b20e15219085f856b4d}")
front_summary=${PC_ISLAND_SUCCESSOR_ROOT:-$runs/pc_island_front_L256}/$parent/$core/summary.json
sparse_summary=${PC_SPARSE_ROOT:-$runs/pc_sparse_focal_L256}/$core/summary.json
if [[ ! -s $front_summary || ! -s $sparse_summary ]]; then
    # The concurrent run may have covered only the fast model or exited before its report.
    bash "$core_scripts/run_island_research_gadi.sh" all
fi
bash "$current_scripts/run_island_fixed_fluence_gadi.sh" submit
bash "$current_scripts/run_dose_convergence_gadi.sh" submit256
bash "$current_scripts/run_island_fixed_fluence_gadi.sh" watch
bash "$current_scripts/run_dose_convergence_gadi.sh" watch
