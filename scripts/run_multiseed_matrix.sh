#!/usr/bin/env bash
# Run only inside an interactive H200 allocation after calibration and pilot.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from scheduler directory}"
: "${DEVELOPMENT_PREDICTOR:?Set accepted development-only predictor path}"
: "${PILOT_SELECTION:?Set completed pilot-selection.json path}"
PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo 'Missing project venv' >&2; exit 1; }
SEEDS="${MATRIX_SEEDS:-20261114,20261115,20261116}"
ROOT="${MULTISEED_OUT:-$PWD/results/multiseed-${SLURM_JOB_ID}}"
mkdir -p "$ROOT"
IFS=',' read -r -a seed_array <<< "$SEEDS"
test "${#seed_array[@]}" -ge 2 || { echo 'Provide at least two MATRIX_SEEDS' >&2; exit 2; }
for seed in "${seed_array[@]}"; do
  test "$seed" -eq "$seed" 2>/dev/null || { echo "Invalid integer seed: $seed" >&2; exit 2; }
  MATRIX_OUT="$ROOT/seed-$seed" TRACE_SEED="$seed" /bin/bash scripts/scheduler_matrix.slurm
done
matrices=()
for seed in "${seed_array[@]}"; do matrices+=("$ROOT/seed-$seed"); done
"$PY" scripts/analyze_multiseed.py --matrices "${matrices[@]}" --out "$ROOT/multiseed-summary.json"
