#!/usr/bin/env bash
# =============================================================================
# run.sh -- single entry point for the FAULT stages on ALFWorld.
#
#   bash run.sh <stage> [extra args]
#
#     check       Stage 0 sanity check (packages, GPUs, imports, ALFWorld data, one game step)
#                 -> scripts/alfworld/check_setup.sh
#     stage1      cold start (diagnosis SFT, error table, initial prices)
#                 -> scripts/alfworld/stage1_coldstart.sh
#     stage2      FAULT reinforcement learning, 160 updates
#                 -> scripts/alfworld/stage2_train.sh [extra Hydra overrides]
#     evaluation  134 unseen ALFWorld tasks, greedy
#                 -> scripts/alfworld/evaluation.sh <checkpoint> [unseen|seen]
#     calibrate   check that your evaluation setup reproduces the paper's numbers
#                 -> scripts/alfworld/calibrate_eval.sh <paper checkpoint>
#
# Examples:
#   bash run.sh stage1
#   bash run.sh stage2
#   bash run.sh evaluation runtime/ckpt/fault_alfworld_4b_s0/global_step_160/actor
#   MODEL_SIZE=1.7b bash run.sh stage2
#
# Run setup.sh first (README.md, Stage 0). MODEL_SIZE selects the backbone:
# 4b (Qwen3-4B-Instruct-2507, default) or 1.7b (Qwen3-1.7B).
# (For compatibility, `bash run.sh alfworld <stage> ...` is accepted too.)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export FAULT_ROOT="$HERE"

usage(){ sed -n '2,27p' "$0"; exit "${1:-0}"; }
[ $# -ge 1 ] || usage 2
[ "$1" = "alfworld" ] && shift          # optional benchmark word (only ALFWorld is shipped)
[ $# -ge 1 ] || usage 2
STAGE="$1"; shift
[ "${1:-}" = "--" ] && shift || true

case "$STAGE" in
  check)      SCRIPT="check_setup.sh" ;;
  stage1)     SCRIPT="stage1_coldstart.sh" ;;
  stage2)     SCRIPT="stage2_train.sh" ;;
  evaluation) SCRIPT="evaluation.sh" ;;
  calibrate)  SCRIPT="calibrate_eval.sh" ;;
  -h|--help)  usage 0 ;;
  *) echo "run.sh: unknown stage '$STAGE' (check | stage1 | stage2 | evaluation | calibrate)" >&2; exit 2 ;;
esac

export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-$HERE/framework}"
if [ ! -L "$FRAMEWORK_ROOT/agent_system/diagnosis" ]; then
  echo "run.sh: the trainer is not set up yet -- run 'bash setup.sh' first (README.md, Stage 0)." >&2
  exit 1
fi

echo "[run] stage=$STAGE -> scripts/alfworld/$SCRIPT ${*:+(args: $*)}"
exec bash "$HERE/scripts/alfworld/$SCRIPT" "$@"
