#!/usr/bin/env bash
# Train the CROS paper experiments on one GPU, detached from the shell.
#
#   scripts/paper/run_paper_experiments.sh            # all: curriculum (8+8+8 lineages), then long runs (4+4)
#   scripts/paper/run_paper_experiments.sh curriculum # only paper_curr_*
#   scripts/paper/run_paper_experiments.sh long       # only paper_long_*
#   tail -f outputs/experiments/paper_driver.log
#
# For each group it first probes how many lineages fit in one process and which
# width gives the most env-steps/s (scripts/paper/probe_gpu_throughput.py; result in
# outputs/experiments/_probe/), then trains in waves of that width
# (scripts/train_in_waves.py). Configs in a group share the width, so lineage seeds
# match across conditions (paired design). Finished waves are skipped on rerun.
# Needs the project venv activated and a CUDA GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=outputs/experiments
mkdir -p "$out"
if [ -z "${PAPER_DETACHED:-}" ]; then
  PAPER_DETACHED=1 nohup "$0" "$@" >> "$out/paper_driver.log" 2>&1 &
  echo "started pid $! ; follow with: tail -f $out/paper_driver.log"
  exit 0
fi
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}" XLA_PYTHON_CLIENT_PREALLOCATE=false
what="${1:-all}"

run_group() {  # $1: config whose probe sets the width; rest: configs to train
  local probe="$1"; shift
  echo "== $(date) probing with $probe"
  python scripts/paper/probe_gpu_throughput.py --xp "$probe"
  local width
  width=$(python -c "import json;print(json.load(open('$out/_probe/$probe.json'))['best_width'])")
  echo "== $(date) training $* with $width lineages per process"
  python scripts/train_in_waves.py --xp "$@" --lineages-per-wave "$width"
}

if [ "$what" = all ] || [ "$what" = curriculum ]; then
  run_group paper_curr_rho25 paper_curr_rho0 paper_curr_rho25 paper_curr_rho25_random
fi
if [ "$what" = all ] || [ "$what" = long ]; then
  run_group paper_long_randhist paper_long_promotion paper_long_randhist
fi
echo "== $(date) all training done"
