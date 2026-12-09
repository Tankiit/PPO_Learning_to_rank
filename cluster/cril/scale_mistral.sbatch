#!/bin/bash
#SBATCH --job-name=arr-full-mistral
#SBATCH --partition=h100
#SBATCH --account=cril
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=210G
#SBATCH --gres=gpu:h100:2
#SBATCH --gpu-bind=none
#SBATCH --time=24:00:00
#SBATCH --export=NIL

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/cluster/cril/common.sh"
arr_preamble
ROOT="${1:?campaign directory}"
MODE="${2:?pilot or train}"
MODEL="$HOME/.cache/huggingface/hub/models--mistralai--Mistral-7B-v0.3/snapshots/b67d6a03ca097c5122fa65904fce0413500bf8c8"
SEEDS=(42 123 777)
case "$MODE" in
    pilot) SEED=42; OUTPUT="$ROOT/pilot"; EXTRA=(--pilot);;
    checkpoint-probe) SEED=42; OUTPUT="$ROOT/checkpoint_probe"; EXTRA=(--checkpoint-probe);;
    train) SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}"; OUTPUT="$ROOT/models/seed$SEED"; EXTRA=();;
    *) exit 2;;
esac
mkdir -p "$OUTPUT"
exec 9>"$OUTPUT/.training.lock"
flock -n 9
export OMP_NUM_THREADS=6
arr_run -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    "$ROOT/train_scale_mistral.py" --config "$ROOT/protocol.yaml" --model-path "$MODEL" \
    --output "$OUTPUT" --seed "$SEED" "${EXTRA[@]}"
