#!/usr/bin/env bash
set -euo pipefail
cache=${1:?Audited numeric Square D1 cache}
config=${2:?Policy matrix YAML}
output=${3:?New or resumable output directory}
python=${POLICY_PYTHON:-.venv/bin/python}
mkdir -p "$output"
exec 9>"$output/runner.lock"
flock -n 9 || { echo "Policy matrix already running" >&2; exit 1; }
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl
unset PYOPENGL_PLATFORM
if [[ -d "$PWD/.venv/native/usr/lib/x86_64-linux-gnu" ]]; then
  export LD_LIBRARY_PATH="$PWD/.venv/native/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
trap 'printf "%s\n" "$?" > "$output/exit_code.txt"' EXIT
"$python" -u -m robot_dynamics.train_square_policy "$cache" --config "$config" --output "$output"
"$python" -u -m robot_dynamics.evaluate_square_policy "$output"
