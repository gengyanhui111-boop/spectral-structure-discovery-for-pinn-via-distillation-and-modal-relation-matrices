#!/bin/bash
set -u
ROOT=/Users/gyh/WorkBuddy/2026-12-04-18-33-11/psi-nn-project/Experiment/EXP-0003_convergence
PY=/Users/gyh/WorkBuddy/2026-12-04-18-33-11/scientist-world-demo/fmip-env/.venv/bin/python
LOG=$ROOT/logs
: > "$LOG/RUN_ALL.log"
run() {
  local rid="$1" seed="$2" act="$3"
  echo "START $rid $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG/RUN_ALL.log"
  ( cd "$ROOT/code" && MPLBACKEND=Agg "$PY" run_one.py --run-id "$rid" --seed "$seed" --activation "$act" --steps 40000 --train-ratio 0.5 --grid 31 --outdir "$ROOT/results" ) > "$LOG/$rid.log" 2>&1
  local rc=$?
  echo "END $rid exit=$rc $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG/RUN_ALL.log"
}
run V01 1234 tanh
run V02 42 relu2
run V03 2024 tanh
run V04 2024 relu2
run V05 2025 relu2
echo "ALL DONE $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG/RUN_ALL.log"
