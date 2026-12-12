#!/usr/bin/env bash
# Shared base launcher for ALFWorld (Stage-2 training, evaluation, and the outcome-only
# GRPO checkpoints of the cold start all use it). It composes the trainer config with the
# ALFWorld settings of Table 3 and appends the caller's Hydra overrides ("$@", last wins).
# With these overrides the resolved trainer config equals the paper run's (only paths and
# run names differ).
#
# Callers set:
#   ARM         short tag used for run/log naming (default run name: <ARM>_alfworld_<size>_s<seed>)
#   MODEL_PATH  policy init (default: the diagnosis-SFT export of Stage 1 for MODEL_SIZE)
#   EXP         run name (optional). The checkpoint directory is $FAULT_WORK/ckpt/$EXP;
#               relaunching with the same EXP resumes from its latest checkpoint.
# Everything else is parameterized by environment variables (see scripts/common.sh).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"        # scripts/alfworld
source "$HERE/../common.sh"

: "${ARM:?set ARM (used for run/log naming)}"
: "${RUN_SEED:=0}"
: "${GPUS:=8}"

MODEL_PATH="${MODEL_PATH:-$MODELS/${BASE_NAME}-alfworld-diag-sft}"
AGENT_DATA_ROOT="${AGENT_DATA_ROOT:-$WORK/data/agent}"
PROJECT="${PROJECT:-fault_alfworld}"
EXP="${EXP:-${ARM}_alfworld_${MODEL_SIZE}_s${RUN_SEED}}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-160}"          # U = 160 updates (one batch per epoch)
TRAIN_DATA_SIZE="${TRAIN_DATA_SIZE:-16}"     # 16 tasks x G=8 rollouts = 128 trajectories per update
VAL_DATA_SIZE="${VAL_DATA_SIZE:-32}"         # in-training validation curve only (not a reported number)
CKPT_DIR="$WORK/ckpt/$EXP"

[ -d "$ALFWORLD_DATA/json_2.1.1" ] || { echo "ALFWorld data not found at ALFWORLD_DATA=$ALFWORLD_DATA (README, Stage 0)" >&2; exit 1; }
[ -e "$MODEL_PATH" ] || { echo "model not found: MODEL_PATH=$MODEL_PATH" >&2; exit 1; }
if compgen -G "$CKPT_DIR/global_step_*" >/dev/null; then
  echo "[base] EXP=$EXP: resuming from the latest checkpoint in $CKPT_DIR"
else
  echo "[base] EXP=$EXP: new run, checkpoints -> $CKPT_DIR"
fi

# The trainer's data loader needs placeholder parquet files; their rows only set how many
# tasks are drawn per batch (the ALFWorld environment supplies the games).
python3 "$HERE/make_placeholder_data.py" --local_dir "$AGENT_DATA_ROOT" \
    --train_data_size "$TRAIN_DATA_SIZE" --val_data_size "$VAL_DATA_SIZE" >/dev/null

cd "$FRAMEWORK_ROOT"
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    data.train_files="$AGENT_DATA_ROOT/text/train.parquet" \
    data.val_files="$AGENT_DATA_ROOT/text/test.parquet" \
    data.train_batch_size="$TRAIN_DATA_SIZE" data.val_batch_size="$VAL_DATA_SIZE" \
    data.max_prompt_length=2048 data.max_response_length=512 \
    data.filter_overlong_prompts=True data.truncation=left data.return_raw_chat=True \
    +data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.clip_ratio_c=3.0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.max_model_len=20480 \
    actor_rollout_ref.rollout.max_num_batched_tokens=20480 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False algorithm.gamma=0.95 \
    env.env_name=alfworld/AlfredTWEnv env.seed="$RUN_SEED" \
    env.max_steps=30 env.history_length=5 env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    +env.projection_require_think=False \
    trainer.logger=['console'] \
    trainer.project_name="$PROJECT" trainer.experiment_name="$EXP" \
    trainer.n_gpus_per_node="$GPUS" trainer.nnodes=1 \
    trainer.save_freq=10 trainer.test_freq=5 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.total_epochs="$TOTAL_EPOCHS" trainer.val_before_train=True \
    trainer.resume_mode=auto \
    trainer.default_local_dir="$CKPT_DIR" \
    hydra.run.dir="$WORK/hydra/$EXP" \
    "$@"
