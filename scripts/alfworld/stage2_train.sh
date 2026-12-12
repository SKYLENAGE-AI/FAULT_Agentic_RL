#!/usr/bin/env bash
# Stage 2 -- ALFWorld FAULT: self-evolving RL with diagnosis-guided credit (paper Sec. 2.4).
#
#   MODEL_SIZE=4b|1.7b bash scripts/alfworld/stage2_train.sh [extra Hydra overrides]
#
# FAULT on top of the shared base launcher (_base.sh), Table 3:
#   * the actor self-diagnoses every trajectory M=3 times (policy_vllm, temperature 0.7);
#     entries are verified against the cited step and the trajectory gate is applied
#   * trajectory score S from pricing-class error rates with first-error boost b = 1.5
#   * budget P = min(lambda_u S, 0.9 * 10), cosine schedule after 10 warm-up updates
#   * conserved step redistribution (b_loc = 1.5) into both advantage channels
#   * dual-channel advantage: episode + omega * step (omega = 0.8), mean centring,
#     anchor-state similarity 0.95
#   * online price refit every 10 updates from update 30 (window 50)
#
# Inputs (Stage-1 products; defaults as below):
#   MODEL_PATH  diagnosis-SFT init   (default: $FAULT_MODELS/<base>-alfworld-diag-sft)
#   TABLE       frozen error table   (default: $FAULT_WORK/outputs/coldstart/alfworld_<size>/
#                                     error_table_v1.json, written by stage1_coldstart.sh)
#   WEIGHTS     initial prices       (default: weights_l2_v0.json in the same directory)
#   LAMBDA_WARM / LAMBDA_PEAK        (defaults: Table 3 values for MODEL_SIZE)
#   EXP         run name / checkpoint directory (default fault_alfworld_<size>_s<seed>);
#               relaunching the same command resumes from the latest checkpoint
# TABLE and WEIGHTS must come from the Stage-1 run that trained MODEL_PATH: the diagnoser
# emits that table's class ids. assets/alfworld/4b/ holds the paper run's table and prices,
# which match only that run's diagnosis-SFT checkpoint.
# Baselines and ablations: README.md, "Baselines and ablations".
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../common.sh"

export ARM="${ARM:-fault}"
export RUN_SEED="${RUN_SEED:-0}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-160}"

STAGE1_OUT="$WORK/outputs/coldstart/alfworld_$MODEL_SIZE"
TABLE="${TABLE:-$STAGE1_OUT/error_table_v1.json}"
WEIGHTS="${WEIGHTS:-$STAGE1_OUT/weights_l2_v0.json}"
case " $* " in
  *" algorithm.diag.enable=False "*) : ;;            # baseline without diagnosis: no assets needed
  *) [ -f "$TABLE" ]   || { echo "missing error table for MODEL_SIZE=$MODEL_SIZE (run stage1 or set TABLE=)" >&2; exit 1; }
     [ -f "$WEIGHTS" ] || { echo "missing initial prices for MODEL_SIZE=$MODEL_SIZE (run stage1 or set WEIGHTS=)" >&2; exit 1; } ;;
esac

# Penalty strengths of Table 3. The paper defines lambda_warm = 1 x T_bar and lambda_peak =
# 3 x T_bar, with T_bar the mean active length of the first rollout batch of the diagnosis-SFT
# init; the reported runs used these constants (they are not re-measured per run).
case "$MODEL_SIZE" in
  4b)   LAMBDA_WARM="${LAMBDA_WARM:-26.5}";   LAMBDA_PEAK="${LAMBDA_PEAK:-79.5}" ;;
  1.7b) LAMBDA_WARM="${LAMBDA_WARM:-28.156}"; LAMBDA_PEAK="${LAMBDA_PEAK:-84.468}" ;;
esac

FAULT=(
  algorithm.diag.enable=True
  algorithm.diag.table_path="$TABLE"
  algorithm.diag.weights_path="$WEIGHTS"
  algorithm.diag.backend=policy_vllm
  algorithm.diag.outcome_max=10.0
  algorithm.diag.require_outcome_agreement=True
  algorithm.diag.score.level=l2
  algorithm.diag.score.rate_norm=True
  algorithm.diag.score.first_error_boost=1.5
  algorithm.diag.score.prog_weight=0.0
  algorithm.diag.score.llm_weight=1.0
  algorithm.diag.table.freeze=True
  algorithm.diag.weights.online_update=True
  algorithm.diag.penalty.mode=potential
  algorithm.diag.penalty.schedule=cosine
  algorithm.diag.penalty.warmup_steps=10
  algorithm.diag.penalty.lambda_warmup="$LAMBDA_WARM"
  algorithm.diag.penalty.lambda0="$LAMBDA_PEAK"
  algorithm.diag.penalty.outcome_gap=10.0
  algorithm.diag.penalty.max_ratio_to_outcome_gap=0.9
  algorithm.diag.penalty.enforce_max_ratio=True
  algorithm.adv_estimator=gigpo
  algorithm.gigpo.step_advantage_w=0.8
  algorithm.gigpo.mode=mean_norm
  algorithm.gigpo.enable_similarity=True
  algorithm.gigpo.similarity_thresh=0.95
)

echo "[stage2] ARM=$ARM size=$MODEL_SIZE seed=$RUN_SEED updates=$TOTAL_EPOCHS"
echo "[stage2] init=${MODEL_PATH:-$MODELS/${BASE_NAME}-alfworld-diag-sft}"
echo "[stage2] table=$TABLE"
echo "[stage2] weights=$WEIGHTS  lambda_warm=$LAMBDA_WARM lambda_peak=$LAMBDA_PEAK"
exec bash "$HERE/_base.sh" "${FAULT[@]}" "$@"
