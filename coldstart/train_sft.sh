#!/usr/bin/env bash
# Cold start: diagnosis SFT (paper Eq. (2); full-parameter, verl fsdp_sft_trainer,
# multiturn: the loss covers only the assistant turn, i.e. the diagnosis tokens / the
# action-replay response). lr 1e-5, 10% warm-up, cosine decay (Table 3); epochs and global
# batch are set by the caller (2 / 32 for ALFWorld). MAX_LENGTH: 16384 for the 4B paper
# recipe, 17408 for 1.7B (set by stage1_coldstart.sh).
# Rows are pre-filtered to <= MAX_LENGTH by export_sft.py -> data.truncation=error
# catches bugs instead of silently eating the table or the JSON target.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-$HERE/../framework}"
cd "$FRAMEWORK_ROOT"

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the base model directory}"
DATA_DIR="${DATA_DIR:-./outputs/coldstart/alfworld/sft}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_DIR/sft_diag_train.parquet}"
VAL_DATA="${VAL_DATA:-$DATA_DIR/sft_diag_val.parquet}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-2}"
LR="${LR:-1e-5}"
MAX_LENGTH="${MAX_LENGTH:-17408}"   # >= export_sft.py --max-tokens, else truncation=error
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-./ckpt/diag_sft_${RUN_ID}}"
EXPORT_MODEL_DIR="${EXPORT_MODEL_DIR:-./models/diag-sft-${RUN_ID}}"
# Refuse to clobber an existing export (checked BEFORE training). With a single fixed
# default path, a second run would silently replace the previous weights.
# Set FORCE_EXPORT=1 to override.
if [ -d "$EXPORT_MODEL_DIR" ] && [ "${FORCE_EXPORT:-0}" != "1" ]; then
  echo "refusing to overwrite existing $EXPORT_MODEL_DIR (set FORCE_EXPORT=1 to allow)" >&2
  exit 1
fi
mkdir -p "$OUTPUT_DIR"

torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
  -m verl.trainer.fsdp_sft_trainer \
  "data.train_files=$TRAIN_DATA" "data.val_files=$VAL_DATA" \
  "data.multiturn.enable=True" "data.multiturn.messages_key=messages" \
  "data.train_batch_size=$TRAIN_BATCH_SIZE" \
  "data.micro_batch_size_per_gpu=$MICRO_BATCH_SIZE_PER_GPU" \
  "data.max_length=$MAX_LENGTH" "data.truncation=error" \
  "model.partial_pretrain=$MODEL_PATH" "model.enable_gradient_checkpointing=True" \
  "optim.lr=$LR" "optim.warmup_steps_ratio=0.1" "optim.lr_scheduler=cosine" \
  "use_remove_padding=true" "ulysses_sequence_parallel_size=1" \
  "trainer.default_local_dir=$OUTPUT_DIR" "trainer.project_name=coldstart-diag-sft" \
  "trainer.experiment_name=diag_sft_${RUN_ID}_ep${TOTAL_EPOCHS}_lr${LR}" \
  "trainer.logger=['console']" \
  "trainer.total_epochs=$TOTAL_EPOCHS" "trainer.default_hdfs_dir=null" \
  "$@" 2>&1 | tee "$OUTPUT_DIR/train.log"

latest="$(ls -d "$OUTPUT_DIR"/global_step_* | sort -V | tail -n 1)"
rm -rf "$EXPORT_MODEL_DIR"
cp -a "$latest" "$EXPORT_MODEL_DIR"
# full-param FSDP export may lack tokenizer files; copy from base if missing
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
  [ -f "$EXPORT_MODEL_DIR/$f" ] || cp -a "$MODEL_PATH/$f" "$EXPORT_MODEL_DIR/" 2>/dev/null || true
done
echo "exported diagnoser SFT model to $EXPORT_MODEL_DIR"
