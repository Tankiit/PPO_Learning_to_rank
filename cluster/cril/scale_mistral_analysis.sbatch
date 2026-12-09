#!/bin/bash
#SBATCH --job-name=arr-mistral-stats
#SBATCH --partition=core_C
#SBATCH --account=cril
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --export=NIL

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/cluster/cril/common.sh"
ROOT="${1:?campaign directory}"
cd "$ROOT/runtime"
export PYTHONPATH="$PWD:$PYTHONPATH"
arr_run -m scripts.analyze_scale_mistral analyze --root "$ROOT" \
    --input "$ARR_PROJECT_ROOT/data/arr/ds_critique_qidsplit_dev.jsonl"
