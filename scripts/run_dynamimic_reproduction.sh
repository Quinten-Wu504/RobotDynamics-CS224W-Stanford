#!/usr/bin/env bash
set -euo pipefail

output=$(realpath -m "${1:?usage: run_dynamimic_reproduction.sh OUTPUT [SEED ...]}")
shift
seeds=("$@")
if (( ${#seeds[@]} == 0 )); then seeds=(101 102 103 104 105); fi
read -r -a arms <<< "${DYN_REPRO_ARMS:-rnn temporal_gnn}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

scratch=${SQUARE_TMP:-/root/autodl-tmp}
store=${SQUARE_STORAGE:-/root/autodl-fs}
upstream=${DYN_REPRO_UPSTREAM:-$scratch/dynamimic-reproduction}
venv=${SQUARE_VENV:-$scratch/RobotDynamics-CS224W-Stanford/.venv}
py=$venv/bin/python
raw=${SQUARE_D1_RAW:-$store/RobotDynamics-CS224W-Stanford-data/raw/square_d1.hdf5}
dataset=${DYN_SQUARE_ABSOLUTE_DATA:-$output/replayed_controller_goals_d1.hdf5}
template=$upstream/DynaMimicGen/dmg/configs/bc_configs/low_dim/bc_rnn.json
export PYTHONPATH="$upstream/robomimic:$upstream/deps:$PWD"
export LD_LIBRARY_PATH="$venv/native/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

mkdir -p "$output/logs"
exec 9>"$output/pipeline.lock"
flock -n 9
rm -f -- "$output/exit_code.txt"
trap 'printf "%s\n" "$?" >"$output/exit_code.txt"' EXIT
flags=()
prepare_flags=()
if [[ ${DYN_REPRO_SMOKE:-0} == 1 ]]; then flags=(--smoke); prepare_flags=(--audit-only); fi
if [[ -z ${DYN_SQUARE_ABSOLUTE_DATA:-} && ! -f $dataset ]]; then
    "$py" -m robot_dynamics.dynamimic_reproduction prepare --dataset "$raw" --output "$dataset" \
        --workers "${DYN_REPLAY_WORKERS:-8}" "${prepare_flags[@]}" >"$output/logs/replay.log" 2>&1
fi
if [[ -z ${DYN_SQUARE_ABSOLUTE_DATA:-} ]]; then
    "$py" -m robot_dynamics.dynamimic_reproduction audit --dataset "$raw" --converted "$dataset" \
        --output "$output/action_audit.json" >"$output/logs/action_audit.log" 2>&1
fi
if [[ -f $output/source.sha256 ]]; then
    sha256sum -c "$output/source.sha256"
else
    sha256sum "$dataset" "$template" "$upstream/robomimic-revision.txt" \
        "$upstream/robomimic/robomimic/utils/lang_utils.py" robot_dynamics/dynamimic_reproduction.py \
        robot_dynamics/dynamimic_square.py robot_dynamics/evaluate_dynamimic_reproduction.py \
        scripts/run_dynamimic_reproduction.sh >"$output/source.sha256"
fi

run_arm() {
    local arm=$1 seed=$2 complete=$output/logs/${1}_${2}.done
    if [[ -f $complete ]]; then return 0; fi
    "$py" -m robot_dynamics.dynamimic_reproduction train --template "$template" --dataset "$dataset" \
        --output "$output/native" --arm "$arm" --seed "$seed" "${flags[@]}" \
        >"$output/logs/${arm}_${seed}.log" 2>&1
    date -u --iso-8601=seconds >"$complete"
}

for seed in "${seeds[@]}"; do
    printf 'Seed %s started at %s\n' "$seed" "$(date -u --iso-8601=seconds)"
    children=()
    for arm in "${arms[@]}"; do
        run_arm "$arm" "$seed" &
        children+=("$!")
    done
    failed=0
    for child in "${children[@]}"; do wait "$child" || failed=1; done
    (( failed == 0 )) || exit 1
    if [[ ${DYN_REPRO_HELDOUT:-0} == 1 && ${DYN_REPRO_SMOKE:-0} != 1 ]]; then
        "$py" -m robot_dynamics.evaluate_dynamimic_reproduction --run "$output" \
            --output "$output/heldout_200000/seed_$seed" --seeds "$seed" --arms "${arms[@]}" \
            --workers 3 >"$output/logs/heldout_$seed.log" 2>&1
    fi
done
