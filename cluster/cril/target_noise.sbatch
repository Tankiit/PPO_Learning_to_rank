#!/bin/bash
#SBATCH --job-name=arr-noise
#SBATCH --partition=h100
#SBATCH --account=cril
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --gpu-bind=closest
#SBATCH --time=02:00:00
#SBATCH --export=NIL

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/cluster/cril/common.sh"
arr_preamble
ROOT="${1:?campaign directory}"
MODE="${2:?train or combine}"
cd "$ROOT/runtime"
SEEDS=(42 123 777)
SIGMAS=(sigma0p05 sigma0p1 sigma0p2)
TASK="${SLURM_ARRAY_TASK_ID:?}"
case "$MODE" in
    train) CELL=$((TASK / 6)) ;;
    combine) CELL=$TASK ;;
    *) exit 2 ;;
esac
SEED="${SEEDS[$((CELL % 3))]}"
SIGMA="${SIGMAS[$((CELL / 3))]}"
OUT="$ROOT/models/$SIGMA/seed$SEED"
if [[ "$MODE" == combine ]]; then
    MEMBERS=()
    for i in 0 1 2 3 4; do
        MEMBERS+=("$OUT/independent/member_${i}_seed$((SEED + i))")
    done
    arr_run -m src.arr.tier2_cli combine-independent --runs "${MEMBERS[@]}" --output "$OUT/independent/ensemble"
    exit 0
fi

cd "$ROOT/inputs"
sha256sum --quiet --check SHA256SUMS
cd "$ROOT/runtime"
TRAIN="$ROOT/inputs/${SIGMA}_train.jsonl"
DEV="$ARR_PROJECT_ROOT/data/arr/ds_critique_qidsplit_dev.jsonl"
COMMON=(--config "$ROOT/inputs/training.yaml" --train-data "$TRAIN" --validation-data "$DEV"
        --loss listnet --global-seed "$SEED")
ROLE=$((TASK % 6))
if (( ROLE == 0 )); then
    MODEL="$OUT/shared"
    arr_run -m src.arr.tier2_cli train-shared "${COMMON[@]}" --arm baseline --output "$MODEL"
else
    MEMBER=$((ROLE - 1))
    MODEL="$OUT/independent/member_${MEMBER}_seed$((SEED + MEMBER))"
    arr_run -m src.arr.tier2_cli train-member "${COMMON[@]}" --arm independent --member-id "$MEMBER" --output "$MODEL"
fi
arr_run -m src.arr.tier2_cli verify-run --run "$MODEL"
