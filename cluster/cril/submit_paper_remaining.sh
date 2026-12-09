#!/bin/bash
# Run from the project root on a Slurm submission node.
set -euo pipefail
root="${1:?absolute campaign directory}"
stage="${2:?stage}"
array="${3:?e.g. 0-35%4}"
dependency="${4:-}"
mkdir -p "$root/jobs" "$root/slurm"
exec 8>"$root/jobs/submit.lock"
flock 8
if [[ -f "$root/jobs/$stage.id" ]]; then
    cat "$root/jobs/$stage.id"
    exit 0
fi
options=(--parsable --job-name="arr-$stage" --array="$array"
         --output="$root/slurm/$stage-%A_%a.out" --error="$root/slurm/$stage-%A_%a.err")
case "$stage" in
    *-results|combine) options+=(--partition=core_C --cpus-per-task=4 --mem=12G) ;;
    *) options+=(--partition=h100 --gres=gpu:h100:1 --gpu-bind=closest) ;;
esac
if [[ -n "$dependency" ]]; then
    options+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
fi
job=$(sbatch "${options[@]}" "$root/runtime/cluster/cril/paper_remaining.sbatch" "$root" "$stage")
job=${job%%;*}
[[ $job =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$root/jobs/$stage.id"
printf '%s\n' "$job"
