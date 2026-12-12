#!/usr/bin/env bash
# Evaluation -- ALFWorld success rate (paper Table 1, Appendix C.2).
#   Usage: bash scripts/alfworld/evaluation.sh <checkpoint> [unseen|seen]
#     <checkpoint> = a Stage-2 FSDP actor dir (runtime/ckpt/<EXP>/global_step_160/actor;
#                    merged to a Hugging Face model next to it) or a Hugging Face model dir.
#
# Protocol: the UNSEEN split (134 tasks); every task is played exactly once
# (ALFWORLD_EVAL_EXACT_ONCE=1, hook E1: worker i plays the i-th game in sorted order) with
# greedy decoding (temperature 0), at most 30 steps, and the self-diagnosis switched off.
# Greedy decoding is deterministic in this setup, so one pass suffices; the reported numbers
# come from one pass. EVAL_REPEATS=k runs k passes and averages them (they are identical).
# `seen` uses the in-distribution split (140 tasks; not reported in the paper).
#
# Output: $FAULT_WORK/outputs/eval/alfworld/<tag>.json with the overall and per-family
# success rates and numbers of solved tasks (scripts/alfworld/aggregate_eval.py).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../common.sh"

CKPT="$(_fault_abs "${1:?checkpoint: FSDP actor dir (merged here) or Hugging Face model dir}")"
CKPT="${CKPT%/}"
SPLIT="${2:-unseen}"
REPEATS="${EVAL_REPEATS:-1}"
OUTD="$(_fault_abs "${OUTD:-$WORK/outputs/eval/alfworld}")"
mkdir -p "$OUTD"

grep -q "DIAG-PATCH E1B" "$FRAMEWORK_ROOT/agent_system/environments/env_package/alfworld/envs.py" || {
  echo "the exact-once evaluation hook (E1) is missing -- run 'bash setup.sh' first" >&2; exit 1; }

# Name the run after the checkpoint: <run>_step<N> for runtime/ckpt/<run>/global_step_<N>/actor
case "$CKPT" in
  */global_step_*/actor) STEP="${CKPT%/actor}"; STEP="${STEP##*/global_step_}"
                         RUN="$(basename "$(dirname "$(dirname "$CKPT")")")"; TAG="${RUN}_step${STEP}" ;;
  *)                     TAG="$(basename "$CKPT")" ;;
esac
TAG="${TAG}_${SPLIT}"

MODEL="$(merge_to_hf "$CKPT" "${CKPT}_merged_hf")" || { echo "FSDP -> HF merge failed for $CKPT" >&2; exit 1; }
export ALFWORLD_EVAL_EXACT_ONCE=1
if [ "$SPLIT" = "unseen" ]; then
  N=134; EXTRA=(env.alfworld.eval_dataset=eval_out_of_distribution data.val_batch_size=134)
else
  N=140; EXTRA=(env.alfworld.eval_dataset=eval_in_distribution data.val_batch_size=140)
fi

LOGS=()
for r in $(seq 1 "$REPEATS"); do
  LOG="$OUTD/${TAG}_pass${r}.log"
  wait_gpus_idle 600
  echo "[eval] pass $r/$REPEATS  split=$SPLIT  model=$MODEL  -> $LOG"
  ARM="eval" MODEL_PATH="$MODEL" VAL_DATA_SIZE="$N" EXP="eval_${TAG}_pass${r}" \
    bash "$HERE/_base.sh" \
      algorithm.diag.enable=False \
      trainer.val_only=True trainer.val_before_train=True trainer.resume_mode=disable \
      actor_rollout_ref.rollout.val_kwargs.do_sample=False \
      actor_rollout_ref.rollout.val_kwargs.temperature=0 \
      "${EXTRA[@]}" > "$LOG" 2>&1 || { echo "[eval] pass $r failed; see $LOG" >&2; exit 1; }
  LOGS+=("$LOG")
done

python3 "$HERE/aggregate_eval.py" --split "$SPLIT" --alfworld-data "$ALFWORLD_DATA" \
    --out "$OUTD/${TAG}.json" "${LOGS[@]}"
echo "[eval] DONE -> $OUTD/${TAG}.json"
