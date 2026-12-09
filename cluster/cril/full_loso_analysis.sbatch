#!/bin/bash
#SBATCH --job-name=arr-full-loso-stats
#SBATCH --partition=core_C
#SBATCH --account=cril
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --export=NIL

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/cluster/cril/common.sh"
ROOT="${1:?campaign directory}"
MODE="${2:?cell or aggregate}"
cd "$ROOT/runtime"
export PYTHONPATH="$PWD:$PYTHONPATH"
ARGS=(--root "$ROOT" --original "$ARR_PROJECT_ROOT/runs/r4_exposure/loso" --data "$ARR_PROJECT_ROOT/data/arr/r4_exposure")
if [[ "$MODE" == cell ]]; then
    arr_run -m scripts.analyze_full_loso cell "${ARGS[@]}" --task "${SLURM_ARRAY_TASK_ID:?}"
elif [[ "$MODE" == aggregate ]]; then
    arr_run -m scripts.analyze_full_loso aggregate "${ARGS[@]}"
else
    exit 2
fi
