#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "${1:?usage: run_dynamimic_square_seeds.sh SEED_101_ROOT}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
py=${SQUARE_VENV:-${SQUARE_TMP:-/root/autodl-tmp}/RobotDynamics-CS224W-Stanford/.venv}/bin/python
export PYTHONPATH="$PWD"

exec 8>"$root/five-seed.lock"
flock -n 8
rm -f -- "$root/five-seed-exit-code.txt"
trap 'code=$?; printf "%s\n" "$code" >"$root/five-seed-exit-code.txt"' EXIT
printf '%s\n' "$$" >"$root/five-seed-driver.pid"

completed() {
    [[ -f $1/summary.json && -f $1/exit_code.txt && $(<"$1/exit_code.txt") == 0 ]]
}

for group in pilot goal; do
    [[ -f $root/$group/pipeline.lock ]]
    echo "Waiting for seed 101 ($group)"
    flock "$root/$group/pipeline.lock" true
    if ! completed "$root/$group"; then
        echo "Seed 101 ($group) exited before writing its results" >&2
        exit 1
    fi
done

export SQUARE_DYNA_DATA="$root/pilot/data"
cmp "$SQUARE_DYNA_DATA/arrays.pt" "$root/goal/data/arrays.pt"
cmp "$SQUARE_DYNA_DATA/data.json" "$root/goal/data/data.json"

run_group() {
    local group=$1 seed=$2 output=$root/seed_$2/$1
    if ! completed "$output"; then
        bash scripts/run_dynamimic_square.sh "$output" "$group" "$seed"
    fi
}

for seed in 102 103 104 105; do
    echo "Seed $seed started at $(date -u --iso-8601=seconds)"
    run_group pilot "$seed" & pilot_pid=$!
    run_group goal "$seed" & goal_pid=$!
    failed=0
    wait "$pilot_pid" || failed=1
    wait "$goal_pid" || failed=1
    (( failed == 0 )) || exit 1
done

"$py" - "$root" <<'PY'
import json
from pathlib import Path
from statistics import mean, stdev
import sys

from robot_dynamics.formal import write_json

root = Path(sys.argv[1])
seeds = list(range(101, 106))
groups = {'pilot': ('rnn_delta', 'rnn', 'gnn', 'temporal_gnn'),
          'goal': ('rnn_goal', 'temporal_gnn_goal')}
results = {arm: {} for arms in groups.values() for arm in arms}
reference = None
for seed in seeds:
    seed_root = root if seed == 101 else root / f'seed_{seed}'
    for group, arms in groups.items():
        output = seed_root / group
        summary = json.loads((output / 'summary.json').read_text())
        assert summary['seed'] == seed and set(summary['arms']) == set(arms), output
        for arm in arms:
            stats = summary['arms'][arm]
            rows = json.loads((output / 'evaluation' / f'{arm}_test.json').read_text())['episodes']
            assert [row['scene'] for row in rows] == list(range(2820000, 2820100)), (seed, arm)
            fingerprints = [(row['initial_sha256'], row['fixtures_sha256']) for row in rows]
            assert reference is None or fingerprints == reference, (seed, arm)
            reference = fingerprints
            assert stats['successes'] == sum(row['success'] for row in rows), (seed, arm)
            assert stats['episodes'] == len(rows), (seed, arm)
            results[arm][seed] = stats

comparison = {}
for arm, by_seed in results.items():
    rates = [100 * stats['successes'] / stats['episodes'] for stats in by_seed.values()]
    comparison[arm] = {'seeds': by_seed, 'mean_success_pct': mean(rates),
                       'sample_sd_percentage_points': stdev(rates)}
write_json(root / 'five-seed-summary.json', {'training_seeds': seeds,
           'paired_initial_states': True, 'arms': comparison})
PY
