#!/usr/bin/env bash
# Stage 1 -- ALFWorld cold start (paper Sec. 2.2, Appendices B.1 and C.3.1).
#
#   MODEL_SIZE=4b|1.7b bash scripts/alfworld/stage1_coldstart.sh
#
# Produces the three products Stage 2 consumes:
#   * the diagnosis-SFT checkpoint   $FAULT_MODELS/<base>-alfworld-diag-sft  (actor + diagnoser init)
#   * error_table_v1.json            frozen two-level error taxonomy
#   * weights_l2_v0.json             pricing classes, initial coefficients and prices w^(1)
#
# Chain (idempotent: every step is skipped when its output exists, so re-running resumes):
#   1. collect 180 train tasks x 8 rollouts from the base model
#   2. train outcome-only GRPO (mean-centred, as in the paper run) for EARLY_STEPS updates
#      (default 20), merge to HF and collect the same 180 x 8 from that checkpoint
#      (2 x 1,440 = 2,880 trajectories)
#   3. teacher diagnosis of every trajectory (single analyst, temperature 0) + completeness check
#   4. taxonomy construction (growth pass from six generic L1 families, then assignment pass),
#      rare L2 mechanisms are merged back into their L1 family
#   5. pricing classes (>= 10 verified hits, top 60% by frequency) and the initial price fit:
#      conditional logit + Firth + ridge (rho = 0.5), length covariate T / T_max, sigma_k scaling
#   6. diagnosis-SFT data (teacher JSON targets; 200 held-out trajectories stratified by
#      checkpoint, outcome and task type) + action-replay rows from successful trajectories
#   7. full-parameter diagnosis SFT (lr 1e-5, 10% warm-up, cosine, 2 epochs, global batch 32)
#   8. held-out acceptance of the diagnoser (precision/recall/dominant-step/off-table gates)
# For MODEL_SIZE=4b, steps 6-8 use the paper run's exact recipe (export_sft.py defaults; on the
# paper run's rollouts and teacher diagnoses they reproduce its SFT files byte for byte).
#
# Teacher (paper Sec. 2.2, App. C.3.1): GPT-5.6 Sol for the diagnoses and both induction
# passes (configs/coldstart.yaml). Export OPENAI_API_KEY; OPENAI_MODEL (default gpt-5.6-sol)
# and OPENAI_BASE_URL (default https://api.openai.com/v1) are optional. The induction passes
# read INDUCTOR_MODEL / INDUCTOR_BASE_URL / INDUCTOR_API_KEY, which default to OPENAI_*.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
CFG="${COLDSTART_CONFIG:-$FAULT_ROOT/configs/coldstart.yaml}"

[ -n "${FRAMEWORK_ENV_BIN:-}" ] && export PATH="$FRAMEWORK_ENV_BIN:$PATH"
export WANDB_MODE=disabled WANDB_DISABLED=true
cd "$FAULT_ROOT"          # `python -m coldstart.<step>` imports the shipped package

export INDUCTOR_MODEL="${INDUCTOR_MODEL:-${OPENAI_MODEL:-gpt-5.6-sol}}"
export INDUCTOR_BASE_URL="${INDUCTOR_BASE_URL:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}"
export INDUCTOR_API_KEY="${INDUCTOR_API_KEY:-${OPENAI_API_KEY:-}}"

# Per-size recipe of steps 6-8 (see the header).
case "$MODEL_SIZE" in
  4b)   SFT_FLAGS=(--max-tokens 16384);  SFT_MAX_LENGTH=16384
        ACC_FLAGS=() ;;                                  # paper D.5 protocol: 12288 tokens, exact step
  1.7b) SFT_FLAGS=(--no-replay-require-think --max-prompt-tokens 16000 --max-tokens 17408)
        SFT_MAX_LENGTH=17408
        ACC_FLAGS=(--max-prompt-tokens 16000) ;;
esac

BASE="${BASE_MODEL:-$MODELS/$BASE_NAME}"
OUT="${OUT:-$WORK/outputs/coldstart/alfworld_$MODEL_SIZE}"
FD="$OUT/fd"
SFT="$OUT/sft"
DIAG_SFT_OUT="${DIAG_SFT_OUT:-$MODELS/${BASE_NAME}-alfworld-diag-sft}"
CKPT_DIR="${CKPT_DIR:-$WORK/ckpt/diag_sft_alfworld_$MODEL_SIZE}"
PORT="${PORT:-60001}"
BUDGET="${TEACHER_BUDGET_USD:-1000}"
WORKERS="${TEACHER_WORKERS:-8}"
TASKS_PER_TYPE="${TASKS_PER_TYPE:-30}"     # 30 x 6 ALFWorld task types = 180 tasks
ROLLOUTS_PER_TASK="${ROLLOUTS_PER_TASK:-8}"
EARLY_STEPS="${EARLY_STEPS:-20}"           # GRPO checkpoints collected in addition to the base model
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
LOGD="$WORK/logs"; mkdir -p "$OUT" "$LOGD"
P=python3

log(){ echo "[$(date '+%F %T')] [stage1:alfworld:$MODEL_SIZE] $*"; }
[ -d "$BASE" ] || { log "FATAL: base model not found: $BASE"; exit 1; }

# collect <model_dir> <ckpt_tag> [tasks_file]
collect(){
  local model="$1" tag="$2" tasks="${3:-}" dst="$OUT/rollouts_$2.jsonl" srv
  [ -s "$dst" ] && { log "rollouts_$tag present ($(wc -l < "$dst") lines)"; return 0; }
  log "serving $model on :$PORT for collection ($tag)"
  vllm serve "$model" --served-model-name policy --port "$PORT" \
    --data-parallel-size 8 --gpu-memory-utilization 0.6 --max-model-len 4096 \
    --dtype auto > "$LOGD/stage1_alf_vllm_$tag.log" 2>&1 &
  srv=$!
  if ! wait_http "http://127.0.0.1:$PORT/v1/models" "$srv" "$READY_TIMEOUT"; then
    log "FATAL: policy server not ready; tail:"; tail -30 "$LOGD/stage1_alf_vllm_$tag.log"
    kill "$srv" 2>/dev/null; exit 1
  fi
  $P -m coldstart.collect_rollouts --env alfworld --ckpt-tag "$tag" \
     --policy-base-url "http://127.0.0.1:$PORT/v1" --policy-model policy \
     --tasks-per-type "$TASKS_PER_TYPE" --rollouts-per-task "$ROLLOUTS_PER_TASK" \
     --task-batch-size "${TASK_BATCH_SIZE:-45}" --output-dir "$OUT" --resume \
     ${tasks:+--tasks-file "$tasks"} > "$LOGD/stage1_alf_collect_$tag.log" 2>&1
  kill "$srv" 2>/dev/null; sleep 5; kill -9 "$srv" 2>/dev/null || true
  [ -s "$dst" ] || { log "FATAL: collection produced no rollouts for $tag"; exit 1; }
}

# ---- 1. base-model rollouts ----------------------------------------------------
collect "$BASE" base
ROLLOUTS=("$OUT/rollouts_base.jsonl")
TASKS_FILE="$OUT/collect_base/sampled_tasks.jsonl"

# ---- 2. outcome-only GRPO checkpoints and their rollouts (same tasks) ------------
if [ -n "$EARLY_STEPS" ]; then
  MAXS=0; SF=0
  gcd(){ local x=$1 y=$2 t; while [ "$y" -gt 0 ]; do t=$((x % y)); x=$y; y=$t; done; echo "$x"; }
  for s in $EARLY_STEPS; do [ "$s" -gt "$MAXS" ] && MAXS=$s; SF=$(gcd "$SF" "$s"); done
  GEXP="coldstart_grpo_alfworld_$MODEL_SIZE"
  for s in $EARLY_STEPS; do
    HF="$MODELS/${BASE_NAME}-alfworld-grpo-s$s"
    if [ -s "$OUT/rollouts_grpo_s$s.jsonl" ]; then        # rollouts already there (e.g. released data)
      log "rollouts_grpo_s$s present ($(wc -l < "$OUT/rollouts_grpo_s$s.jsonl") lines); GRPO step $s not needed"
      ROLLOUTS+=("$OUT/rollouts_grpo_s$s.jsonl")
      continue
    fi
    if [ ! -f "$HF/config.json" ] && [ ! -d "$WORK/ckpt/$GEXP/global_step_$s/actor" ]; then
      log "training outcome-only GRPO for $MAXS updates (checkpoints: $EARLY_STEPS)"
      ARM=grpo_cold EXP="$GEXP" MODEL_PATH="$BASE" TOTAL_EPOCHS="$MAXS" \
        bash "$HERE/_base.sh" algorithm.diag.enable=False \
          algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=False \
          trainer.save_freq="$SF" trainer.max_actor_ckpt_to_keep=null \
          trainer.test_freq=-1 trainer.val_before_train=False \
          > "$LOGD/stage1_alf_grpo.log" 2>&1 || { log "FATAL: GRPO training failed"; exit 1; }
    fi
    if [ ! -f "$HF/config.json" ]; then
      merge_to_hf "$WORK/ckpt/$GEXP/global_step_$s/actor" "$HF" >/dev/null \
        || { log "FATAL: could not merge GRPO step $s"; exit 1; }
      for f in tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
        [ -f "$HF/$f" ] || cp -a "$BASE/$f" "$HF/" 2>/dev/null || true
      done
    fi
    collect "$HF" "grpo_s$s" "$TASKS_FILE"
    ROLLOUTS+=("$OUT/rollouts_grpo_s$s.jsonl")
  done
fi
log "rollout sources: ${ROLLOUTS[*]}"

# ---- 3. teacher diagnosis + completeness check -----------------------------------
log "teacher diagnosis of ${#ROLLOUTS[@]} rollout file(s)"
teacher_diagnose "$FD" "$CFG" "$BUDGET" "$WORKERS" "$LOGD/stage1_alf_diagnose.log" "${ROLLOUTS[@]}" \
  || { log "FATAL: teacher diagnosis incomplete (re-run to resume; cached calls are free)"; exit 1; }

# ---- 4. taxonomy (empty start) -----------------------------------------------------
if [ ! -s "$OUT/error_table_v1.json" ] || [ ! -s "$OUT/diagnoses.jsonl" ]; then
  log "building the frozen error table"
  $P -m coldstart.converge_table --cards "$FD/cards.jsonl" --rollouts "${ROLLOUTS[@]}" \
     --config "$CFG" --output-dir "$OUT" --env alfworld \
     --grow-chunk 25 --inductor-max-tokens 4096 --budget-usd "$BUDGET" \
     > "$LOGD/stage1_alf_converge.log" 2>&1
  [ -s "$OUT/error_table_v1.json" ] || { log "FATAL: converge produced no table"; exit 1; }
fi

# ---- 5. pricing classes + initial prices ------------------------------------------
if [ ! -s "$OUT/weights_l2_v0.json" ]; then
  $P -m coldstart.fit_beta0 --level l2 --y-mode binary --min-hits 10 --top-frac 0.6 --rho 0.5 \
     --rollouts "${ROLLOUTS[@]}" --diagnoses "$OUT/diagnoses.jsonl" \
     --table "$OUT/error_table_v1.json" --out "$OUT/weights_l2_v0.json" \
     > "$LOGD/stage1_alf_fitbeta0.log" 2>&1
  [ -s "$OUT/weights_l2_v0.json" ] || { log "FATAL: fit_beta0 produced no prices"; exit 1; }
fi

# ---- 6. diagnosis-SFT data -----------------------------------------------------------
if [ ! -s "$SFT/sft_diag_train.parquet" ]; then
  log "exporting diagnosis-SFT data"
  $P -m coldstart.export_sft --rollouts "${ROLLOUTS[@]}" --diagnoses "$OUT/diagnoses.jsonl" \
     --table "$OUT/error_table_v1.json" --tokenizer "$BASE" --out-dir "$SFT" --holdout 200 \
     "${SFT_FLAGS[@]}" \
     > "$LOGD/stage1_alf_export.log" 2>&1
  [ -s "$SFT/sft_diag_train.parquet" ] || { log "FATAL: export_sft produced no data"; exit 1; }
fi

# ---- 7. diagnosis SFT --------------------------------------------------------------------
if [ ! -s "$DIAG_SFT_OUT/config.json" ]; then
  log "diagnosis SFT -> $DIAG_SFT_OUT"
  MODEL_PATH="$BASE" DATA_DIR="$SFT" OUTPUT_DIR="$CKPT_DIR" EXPORT_MODEL_DIR="$DIAG_SFT_OUT" \
  TOTAL_EPOCHS=2 TRAIN_BATCH_SIZE=32 LR=1e-5 MAX_LENGTH="$SFT_MAX_LENGTH" \
    bash "$FAULT_ROOT/coldstart/train_sft.sh" > "$LOGD/stage1_alf_train_sft.log" 2>&1
  [ -s "$DIAG_SFT_OUT/config.json" ] || { log "FATAL: diagnosis SFT did not export a model"; exit 1; }
fi

# ---- 8. held-out acceptance ----------------------------------------------------------
if [ ! -s "$OUT/acceptance_report.json" ]; then
  log "acceptance test on the held-out trajectories"
  unset PYTORCH_CUDA_ALLOC_CONF
  CUDA_VISIBLE_DEVICES=0 vllm serve "$DIAG_SFT_OUT" --served-model-name diag --port 60002 \
     --max-model-len 20480 --enforce-eager --tensor-parallel-size 1 \
     > "$LOGD/stage1_alf_vllm_accept.log" 2>&1 &
  VPID=$!
  if wait_http "http://127.0.0.1:60002/v1/models" "$VPID" 900; then
    $P -m coldstart.acceptance --holdout "$SFT/holdout_uids.json" --rollouts "${ROLLOUTS[@]}" \
       ${ACC_FLAGS[@]+"${ACC_FLAGS[@]}"} \
       --diagnoses "$OUT/diagnoses.jsonl" --table "$OUT/error_table_v1.json" \
       --base-url http://127.0.0.1:60002/v1 --model diag --tokenizer "$DIAG_SFT_OUT" \
       --out "$OUT/acceptance_report.json" > "$LOGD/stage1_alf_acceptance.log" 2>&1 || true
  else
    log "WARNING: acceptance server did not start; see $LOGD/stage1_alf_vllm_accept.log"
  fi
  kill "$VPID" 2>/dev/null; sleep 3; kill -9 "$VPID" 2>/dev/null || true
fi

log "COLD START COMPLETE"
log "  diagnosis-SFT init : $DIAG_SFT_OUT"
log "  error table        : $OUT/error_table_v1.json"
log "  initial prices     : $OUT/weights_l2_v0.json"
log "scripts/alfworld/stage2_train.sh picks these up automatically."
