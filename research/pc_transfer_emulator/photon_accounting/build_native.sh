#!/usr/bin/env bash
# Build the native CFFI extension in an isolated, revision-pinned campaign directory.
set -euo pipefail
repo=$(realpath "${1:?supply the Git checkout}")
revision=${2:?supply the campaign commit}
directory=$(realpath -m "${3:?supply the build directory}")
python=${4:?supply the original Python executable}
commit=$(git -C "$repo" rev-parse --verify "${revision}^{commit}")
mkdir -p "$directory"
exec 9>"$directory/build.lock"
flock -x 9
if [[ -f "$directory/revision.txt" ]]; then
    [[ $(<"$directory/revision.txt") == "$commit" ]] || { echo "Native build revision mismatch" >&2; exit 1; }
else
    printf '%s\n' "$commit" > "$directory/revision.txt.tmp"
    mv "$directory/revision.txt.tmp" "$directory/revision.txt"
fi
if [[ ! -d "$directory/source" ]]; then
    stage=$(mktemp -d "$directory/.source.XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git -C "$repo" archive "$commit" -- build_cffi.py src/py21cmfast research/pc_matched/{native_build,prepare_run,runtime_select}.py |
        tar -x -C "$stage"
    mv "$stage" "$directory/source"
    trap - EXIT
fi
export PYTHONDONTWRITEBYTECODE=1
export CC=${CC:-gcc}
"$python" "$directory/source/research/pc_matched/native_build.py" --run "$directory"
