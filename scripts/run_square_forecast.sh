#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo 'Usage: bash scripts/run_square_forecast.sh D0_CACHE D1_CACHE OUTPUT [PROTOCOL] [--validation-only-check]' >&2
  exit 2
fi
d0_cache=$1
d1_cache=$2
output=$3
protocol=${4:-configs/square_forecast_protocol.yaml}
python=${SQUARE_FORECAST_PYTHON:-.venv/bin/python}
check=()
if [[ ${5:-} == '--validation-only-check' ]]; then
  check+=(--validation-only-check)
elif [[ $# == 5 ]]; then
  echo 'Unknown fifth argument' >&2
  exit 2
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

mkdir -p "$output"
exec 9>"$output/pipeline.lock"
flock -n 9 || { echo 'The forecast pipeline is already running' >&2; exit 3; }
finish() {
  code=$?
  printf '%s\n' "$code" > "$output/pipeline.exit.tmp"
  mv "$output/pipeline.exit.tmp" "$output/pipeline.exit"
  date -u +'%Y-%m-%dT%H:%M:%SZ' > "$output/pipeline.finished"
}
trap finish EXIT
rm -f "$output/pipeline.exit" "$output/pipeline.finished"
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$output/pipeline.started"
echo $$ > "$output/pipeline.pid"

"$python" -m robot_dynamics.run_formal "$d0_cache" --protocol "$protocol" --output "$output" --complete-matrix
"$python" -m robot_dynamics.select_square_forecast "$d0_cache" --protocol "$protocol" --runs "$output"
"$python" -m robot_dynamics.evaluate_formal "$d0_cache" --d1-cache "$d1_cache" --protocol "$protocol" --runs "$output" "${check[@]}"
"$python" -m robot_dynamics.analyze_formal --runs "$output"
"$python" -m robot_dynamics.plot_formal "$output/analysis/analysis.json"
echo 'Square forecast pipeline complete.'
