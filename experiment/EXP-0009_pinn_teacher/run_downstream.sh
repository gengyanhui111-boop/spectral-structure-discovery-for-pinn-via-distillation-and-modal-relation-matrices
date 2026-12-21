#!/bin/bash
# Route B downstream queue. Runs serially on 2 threads while the main-table
# rerun occupies the other 2 threads. Every script writes into EXP-0009 only.
set -u
ROOT=/Users/gyh/WorkBuddy/2026-12-04-18-33-11/psi-nn-project
PY=/Users/gyh/WorkBuddy/2026-12-04-18-33-11/scientist-world-demo/fmip-env/.venv/bin/python
D=$ROOT/experiment/EXP-0009_pinn_teacher
export OMP_NUM_THREADS=2
export TEACHER_MODE=pinn
export PINN_EPOCHS=3000
export PINN_W_OBS=3.0
export PYTHONPATH=$ROOT

run() {
  local name="$1" script="$2"
  echo "START $name $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$D/downstream.log"
  ( cd "$ROOT" && "$PY" "$D/$script" ) > "$D/${name}.log" 2>&1
  local rc=$?
  echo "END $name exit=$rc $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$D/downstream.log"
}

run wrm            run_wrm_pinn.py
run representation run_representation_pinn.py
run noise          run_noise_pinn.py
run mesh           run_mesh_pinn.py
echo "ALL DONE $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$D/downstream.log"
