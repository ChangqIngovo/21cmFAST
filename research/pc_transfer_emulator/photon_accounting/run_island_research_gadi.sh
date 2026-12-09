#!/usr/bin/env bash
# Complete the two-seed reference history, then compare native forecasts on the same fields.
set -euo pipefail
action=${1:-run}
case "$action" in all|run|status) ;; *) echo 'Usage: run_island_research_gadi.sh all|run|status' >&2; exit 2 ;; esac
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
revision=$(git -C "$repo" rev-parse HEAD)
parent=7b3a1233e1df070a58307b20e15219085f856b4d
runs=/g/data/qp00/$USER/21cmfast_runs
cache=${PC_ISLAND_CHECKOUT_ROOT:-$runs/pc_island_checkouts}
work=${PC_ISLAND_V3_ROOT:-$runs/pc_island_v3_L256}/$parent
pkg=research/pc_transfer_emulator/photon_accounting
mkdir -p "$cache"
(
    flock -x 9
    for sha in "$parent" "$revision"; do
        if [[ ! -e $cache/$sha ]]; then
            git -C "$repo" worktree add --detach "$cache/$sha" "$sha"
        elif [[ $(git -C "$cache/$sha" rev-parse HEAD) != "$sha" ]]; then
            echo "Checkout does not match pinned commit at $cache/$sha" >&2
            exit 1
        fi
        if ! git -C "$cache/$sha" diff --quiet HEAD -- research tools; then
            echo "Changed research files in the pinned worktree $cache/$sha" >&2
            exit 1
        fi
    done
) 9>"$cache/worktrees.lock"
if [[ $action == status ]]; then
    bash "$cache/$parent/$pkg/run_island_v3_gadi.sh" status --mode history --seeds 2
    if [[ -s $work/selection.json ]]; then
        bash "$cache/$revision/$pkg/run_island_successor_gadi.sh" status
    fi
    if [[ -d ${PC_SPARSE_ROOT:-$runs/pc_sparse_focal_L256}/$revision ]]; then
        bash "$cache/$revision/$pkg/run_island_sparse_gadi.sh" status
    fi
    exit
fi
exec 8>"$cache/research-$revision.lock"
if ! flock -n -x 8; then
    echo "This version already has an active driver. Use the status command to inspect its progress."
    exit 0
fi
# Reuse the original watcher if it is already dispatching PBS reference jobs.
if [[ -e $work/watch.lock ]]; then flock -s "$work/watch.lock" true; fi
bash "$cache/$parent/$pkg/run_island_v3_gadi.sh" history --seeds 2
bash "$cache/$revision/$pkg/run_island_successor_gadi.sh" submit
if [[ $action == all ]]; then
    bash "$cache/$revision/$pkg/run_island_sparse_gadi.sh" submit
fi
bash "$cache/$revision/$pkg/run_island_successor_gadi.sh" watch
if [[ $action == all ]]; then
    bash "$cache/$revision/$pkg/run_island_sparse_gadi.sh" watch
fi
