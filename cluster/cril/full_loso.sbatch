#!/bin/bash
#SBATCH --job-name=arr-full-loso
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
CAMPAIGN="${1:?campaign directory}"
sha256sum --quiet --check "$CAMPAIGN/SHA256SUMS"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$CAMPAIGN/cells.tsv")
IFS=$'\t' read -r LOSS ARM SEED <<< "$LINE"
[[ -n "$LOSS" && -n "$ARM" && -n "$SEED" ]]
BASE="$CAMPAIGN/models/$LOSS/$ARM/seed$SEED"
mkdir -p "$BASE"
exec 9>"$BASE/.training.lock"
flock -n 9
SOURCE=data/arr/r4_exposure/gpt4_loso_train_qids.jsonl
JOINT=data/arr/r4_exposure/gpt4_qid_holdout.jsonl
ARGS=(--config configs/arr/tier2_pythia.yaml --loss "$LOSS" --arm "$ARM" --global-seed "$SEED"
      --train-data data/arr/r4_exposure/train_qid100_exposure000.jsonl
      --validation-data data/arr/ds_critique_qidsplit_dev.jsonl)

score_model() {
    local model="$1"
    arr_run -m src.arr.tier2_cli verify-run --run "$model"
    arr_run -m src.arr.tier2_score score-checkpoint --run "$model" --data "$SOURCE" --output "$model/gpt4_loso"
    arr_run -m src.arr.tier2_score score-checkpoint --run "$model" --data "$JOINT" --output "$model/gpt4_holdout"
}

if [[ "$ARM" != independent* ]]; then
    arr_run -m src.arr.tier2_cli train-shared "${ARGS[@]}" --output "$BASE"
    score_model "$BASE"
else
    MEMBERS=()
    SOURCES=()
    JOINTS=()
    for i in 0 1 2 3 4; do
        member="$BASE/member_${i}_seed$((SEED + i))"
        arr_run -m src.arr.tier2_cli train-member "${ARGS[@]}" --member-id "$i" --output "$member"
        score_model "$member"
        MEMBERS+=("$member")
        SOURCES+=("$member/gpt4_loso")
        JOINTS+=("$member/gpt4_holdout")
    done
    arr_run -m src.arr.tier2_cli combine-independent --runs "${MEMBERS[@]}" --output "$BASE/ensemble"
    arr_run -m src.arr.tier2_score combine-independent --runs "${SOURCES[@]}" --data "$SOURCE" --output "$BASE/gpt4_loso_ensemble"
    arr_run -m src.arr.tier2_score combine-independent --runs "${JOINTS[@]}" --data "$JOINT" --output "$BASE/gpt4_ensemble"
fi
