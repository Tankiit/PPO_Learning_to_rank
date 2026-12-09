#!/bin/bash
#SBATCH --job-name=arr-completion
#SBATCH --account=cril
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --export=NIL
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/cluster/cril/common.sh"
root="${1:?campaign directory}"
stage="${2:?stage}"
index="${SLURM_ARRAY_TASK_ID:-0}"
if [[ "$SLURM_JOB_PARTITION" == h100 ]]; then arr_preamble; fi
export PYTHONPATH="$root/runtime:$PYTHONPATH"
mkdir -p "$root/locks"
exec 9>"$root/locks/$stage-$index.lock"
flock -n 9
case "$stage" in
    dose|combine|replay) program=paper_dose_dropout.py ;;
    dose-results|dropout-results) program=paper_strict_results.py ;;
    esnli|esnli-results) program=paper_esnli.py ;;
    published|published-results) program=paper_published.py ;;
    *) exit 2 ;;
esac
arr_run "$root/runtime/scripts/$program" "$stage" "$root" "$index"
