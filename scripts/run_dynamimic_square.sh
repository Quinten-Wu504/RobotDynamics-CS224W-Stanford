#!/usr/bin/env bash
set -euo pipefail

output=$(realpath -m "${1:?usage: run_dynamimic_square.sh OUTPUT [smoke|pilot|goal-smoke|goal] [SEED]}")
mode=${2:-pilot}
seed=${3:-101}
case $mode in
    smoke|pilot) arms=(rnn_delta rnn gnn temporal_gnn) ;;
    goal-smoke|goal) arms=(rnn_goal temporal_gnn_goal) ;;
    *) exit 2 ;;
esac
seed_pattern='^(0|[1-9][0-9]*)$'
[[ $seed =~ $seed_pattern ]] || exit 2
cd "$(dirname "${BASH_SOURCE[0]}")/.."
store=${SQUARE_STORAGE:-/root/autodl-fs}
scratch=${SQUARE_TMP:-/root/autodl-tmp}
venv=${SQUARE_VENV:-$scratch/RobotDynamics-CS224W-Stanford/.venv}
dataset=${SQUARE_D1_RAW:-$store/RobotDynamics-CS224W-Stanford-data/raw/square_d1.hdf5}
data=${SQUARE_DYNA_DATA:-$output/data}
py=$venv/bin/python
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$venv/native/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl PYTHONUNBUFFERED=1

mkdir -p "$output"/{logs,models,evaluation}
exec 9>"$output/pipeline.lock"
flock -n 9
rm -f -- "$output/exit_code.txt"
trap 'code=$?; printf "%s\n" "$code" >"$output/exit_code.txt"' EXIT
printf '%s\n' "$$" >"$output/driver.pid"
date -u --iso-8601=seconds >"$output/start.txt"
if [[ -f $output/source.sha256 ]]; then
    sha256sum -c "$output/source.sha256"
else
    sha256sum robot_dynamics/dynamimic_square.py robot_dynamics/train_square_graph_actor.py robot_dynamics/square_graph_actor.py scripts/run_dynamimic_square.sh >"$output/source.sha256"
fi

flags=()
if [[ $mode == *smoke ]]; then flags=(--smoke); fi
"$py" -m robot_dynamics.dynamimic_square prepare --dataset "$dataset" --output "$data" "${flags[@]}" >"$output/logs/prepare.log" 2>&1

run_arm() {
    local arm=$1 model=$output/models/$1 step
    local -a pipeline=("$py" -m robot_dynamics.dynamimic_square)
    echo "$arm started"
    if [[ $mode == *smoke ]]; then
        "${pipeline[@]}" train --data "$data" --arm "$arm" --output "$model" --seed "$seed" --smoke
        "${pipeline[@]}" evaluate --data "$data" --checkpoint "$model/step4.pt" \
            --scene-start 2800000 --episodes 2 --horizon 50 --output "$output/evaluation/${arm}_smoke.json"
        return
    fi
    if [[ ! -f $model/step30000.pt ]]; then
        "${pipeline[@]}" train --data "$data" --arm "$arm" --output "$model" --seed "$seed" --steps 2000
    fi
    "${pipeline[@]}" evaluate --data "$data" --checkpoint "$model/step2000.pt" \
        --scene-start 2810000 --episodes 12 --output "$output/evaluation/${arm}_early.json"
    "${pipeline[@]}" train --data "$data" --arm "$arm" --output "$model" --seed "$seed" --steps 30000
    for step in 10000 20000 30000; do
        "${pipeline[@]}" evaluate --data "$data" --checkpoint "$model/step${step}.pt" \
            --scene-start 2811000 --episodes 30 --output "$output/evaluation/${arm}_val_${step}.json"
    done
}

children=()
for arm in "${arms[@]}"; do
    run_arm "$arm" >>"$output/logs/$arm.log" 2>&1 &
    children+=("$!")
done
failed=0
for child in "${children[@]}"; do wait "$child" || failed=1; done
(( failed == 0 )) || exit 1

if [[ $mode != *smoke ]]; then
    "$py" - "$output" "${arms[@]}" <<'PY'
import json
from pathlib import Path
import sys

from robot_dynamics.formal import write_json

root = Path(sys.argv[1])
selection = {}
fingerprints = None
for arm in sys.argv[2:]:
    results = []
    for step in (10000, 20000, 30000):
        rows = json.loads((root / 'evaluation' / f'{arm}_val_{step}.json').read_text())['episodes']
        assert [r['scene'] for r in rows] == list(range(2811000, 2811030))
        observed = [(r['initial_sha256'], r['fixtures_sha256']) for r in rows]
        assert fingerprints is None or observed == fingerprints
        fingerprints = observed
        results.append((sum(r['success'] for r in rows), -step))
    selection[arm] = -max(results)[1]
seal = root / 'selection.json'
if seal.exists() and json.loads(seal.read_text()) != selection:
    raise ValueError('Selected checkpoints changed after evaluation')
write_json(seal, selection)
for arm, step in selection.items():
    print(arm, step)
PY
    children=()
    for arm in "${arms[@]}"; do
        step=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$output/selection.json" "$arm")
        "$py" -m robot_dynamics.dynamimic_square evaluate --data "$data" --checkpoint "$output/models/$arm/step${step}.pt" \
            --scene-start 2820000 --episodes 100 --output "$output/evaluation/${arm}_test.json" >>"$output/logs/$arm.log" 2>&1 &
        children+=("$!")
    done
    failed=0
    for child in "${children[@]}"; do wait "$child" || failed=1; done
    (( failed == 0 )) || exit 1
fi

"$py" - "$output" "$mode" "$seed" "${arms[@]}" <<'PY'
import json
from pathlib import Path
import sys

from robot_dynamics.formal import write_json

root, mode, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
suffix = 'smoke' if mode.endswith('smoke') else 'test'
scenes = list(range(2800000, 2800002) if suffix == 'smoke' else range(2820000, 2820100))
reference = None
arm_results = {}
for arm in sys.argv[4:]:
    saved = json.loads((root / 'evaluation' / f'{arm}_{suffix}.json').read_text())
    rows = saved['episodes']
    assert [r['scene'] for r in rows] == scenes
    observed = [(r['initial_sha256'], r['fixtures_sha256']) for r in rows]
    assert reference is None or observed == reference
    reference = observed
    arm_results[arm] = {'successes': sum(r['success'] for r in rows), 'episodes': len(rows), 'step': saved['identity']['step']}
write_json(root / 'summary.json', {'mode': mode, 'seed': seed, 'paired_initial_states': True, 'arms': arm_results})
print(arm_results)
PY
date -u --iso-8601=seconds >"$output/finish.txt"
