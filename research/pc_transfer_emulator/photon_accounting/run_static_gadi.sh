#!/usr/bin/env bash
#PBS -q normal
#PBS -l ncpus=32,mem=64GB,jobfs=8GB
#PBS -j oe
#PBS -m n
set -euo pipefail
driver=research.pc_transfer_emulator.photon_accounting.island_static_gadi
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
if [[ -n ${PC_STATIC_WORK:-} && -n ${PBS_JOBID:-} ]]; then
    work=$PC_STATIC_WORK
    parent=${PC_STATIC_PARENT:?}
    repo=${PBS_O_WORKDIR:?}
    PC_MODULES=()
    source "$parent/runtime.env"
    module --force purge
    module load "${PC_MODULES[@]}"
    runtime_python=$(<"$parent/python_path.txt")
    export CXX
    CXX=$(<"$parent/compiler_path.txt")
    src=$(mktemp -d "${PBS_JOBFS:?}/pc-static.XXXXXXXX")
    git -C "$repo" archive "$(basename "$work")" research tools/validate_lagrangian_slope.py | tar -x -C "$src"
    cd "$src"
    unset PYTHONHOME GOMP_CPU_AFFINITY OMP_PLACES
    export PYTHONPATH="$src:$(<"$parent/native_source_path.txt")"
    export OMP_NUM_THREADS="${PBS_NCPUS:?}" OMP_THREAD_LIMIT="$PBS_NCPUS" OMP_DYNAMIC=FALSE
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    exec "$runtime_python" -u -m "$driver" worker --work "$work"
fi

if (( $# != 1 )) || [[ ! $1 =~ ^(submit|status|plan)(-8l|-cached|-ordered|-refine|-topology|-priority)?$ ]]; then
    echo 'Usage: bash run_static_gadi.sh {plan|submit|status}[-8l|-cached|-ordered|-refine|-topology|-priority]' >&2
    exit 2
fi
module load python3/3.12.1
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
export PYTHONPATH="$repo"
exec python3 -m "$driver" "$1"
