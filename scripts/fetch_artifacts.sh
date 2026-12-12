#!/usr/bin/env bash
# =============================================================================
# fetch_artifacts.sh -- download the released artifacts of the paper's ALFWorld run and put
# them where the stages expect them (README.md, "Released artifacts").
#
#   bash scripts/fetch_artifacts.sh <diag-sft | rl | coldstart | all>
#
#     diag-sft   Stage-1 diagnosis-SFT model (the RL starting point of the paper run) and its
#                error table + initial prices -> lets you run Stage 2 without Stage 1
#     rl         final RL checkpoint (update 160) of the paper run -> evaluation / calibration
#     coldstart  Stage-1 data (rollouts, teacher diagnoses, taxonomy, prices, SFT data)
#                -> Stage 1 without any teacher-API call
#
# Source: Hugging Face (needs internet; files are verified against each repository's
# SHA256SUMS). FAULT_ARTIFACTS_DIR=/path instead copies from a local folder that holds the
# three repositories (FAULT-ALFWorld-Qwen3-4B-diag-sft, FAULT-ALFWorld-Qwen3-4B,
# FAULT-ALFWorld-coldstart).
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd "$HERE/.." && pwd -P)"
_abs(){ case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
WORK="$(_abs "${FAULT_WORK:-$ROOT/runtime}")"
MODELS="$(_abs "${FAULT_MODELS:-$ROOT/models}")"
CS="$WORK/outputs/coldstart/alfworld_4b"                   # where Stage 1 writes / Stage 2 reads

# TODO(authors): set the Hugging Face namespace of the released repositories after uploading.
HF_NAMESPACE="${HF_NAMESPACE:-ANONYMOUS}"
REPO_SFT="FAULT-ALFWorld-Qwen3-4B-diag-sft"
REPO_RL="FAULT-ALFWorld-Qwen3-4B"
REPO_DATA="FAULT-ALFWorld-coldstart"

say(){ echo "[fetch] $*"; }
die(){ echo "[fetch] ERROR: $*" >&2; exit 1; }

# fetch_repo <repo name> <model|dataset> <destination dir>
fetch_repo(){
  local name="$1" type="$2" dest="$3"
  if [ -f "$dest/SHA256SUMS" ] && ( cd "$dest" && sha256sum -c --quiet SHA256SUMS ) 2>/dev/null; then
    say "$name already present and verified: $dest"; return 0
  fi
  mkdir -p "$dest"
  if [ -n "${FAULT_ARTIFACTS_DIR:-}" ]; then
    [ -d "$FAULT_ARTIFACTS_DIR/$name" ] || die "$FAULT_ARTIFACTS_DIR/$name not found"
    say "copying $name from $FAULT_ARTIFACTS_DIR"
    cp -al "$FAULT_ARTIFACTS_DIR/$name/." "$dest/" 2>/dev/null || cp -a "$FAULT_ARTIFACTS_DIR/$name/." "$dest/"
  else
    [ "$HF_NAMESPACE" != "ANONYMOUS" ] || die "set HF_NAMESPACE to the namespace of the released repositories"
    command -v huggingface-cli >/dev/null || die "huggingface-cli not found (pip install huggingface_hub)"
    say "downloading $HF_NAMESPACE/$name ($type) -> $dest"
    HF_HUB_OFFLINE=0 huggingface-cli download "$HF_NAMESPACE/$name" --repo-type "$type" --local-dir "$dest"
  fi
  say "verifying checksums of $name"
  ( cd "$dest" && sha256sum -c --quiet SHA256SUMS ) || die "checksum mismatch in $dest"
}

# place <source file> <target file>: copy, but never overwrite a different existing file
place(){
  local src="$1" dst="$2"
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ]; then
    cmp -s "$src" "$dst" && return 0
    die "$dst exists and differs from the released file (your own Stage-1 output?). Use another FAULT_WORK."
  fi
  cp -a "$src" "$dst"
}

fetch_diag_sft(){
  local dest="$MODELS/Qwen3-4B-Instruct-2507-alfworld-diag-sft"
  if [ -e "$dest/config.json" ] && [ ! -f "$dest/SHA256SUMS" ]; then
    die "$dest holds another model (your own Stage-1 SFT?). Use another FAULT_MODELS."
  fi
  fetch_repo "$REPO_SFT" model "$dest"
  place "$dest/error_table_v1.json" "$CS/error_table_v1.json"
  place "$dest/weights_l2_v0.json"  "$CS/weights_l2_v0.json"
  say "diag-sft ready: model $dest, table and prices in $CS (bash run.sh stage2 picks them up)"
}

fetch_rl(){
  local dest="$MODELS/FAULT-ALFWorld-Qwen3-4B"
  fetch_repo "$REPO_RL" model "$dest"
  say "rl ready: $dest  (bash run.sh calibrate $dest)"
}

fetch_coldstart(){
  local d="$WORK/downloads/$REPO_DATA"
  fetch_repo "$REPO_DATA" dataset "$d"
  place "$d/rollouts/rollouts_base.jsonl"      "$CS/rollouts_base.jsonl"
  place "$d/rollouts/rollouts_grpo_s20.jsonl"  "$CS/rollouts_grpo_s20.jsonl"
  place "$d/teacher/cards.jsonl"               "$CS/fd/cards.jsonl"
  place "$d/teacher/analyst_outputs.jsonl"     "$CS/fd/analyst_outputs.jsonl"
  place "$d/taxonomy/error_table_v1.json"      "$CS/error_table_v1.json"
  place "$d/taxonomy/diagnoses.jsonl"          "$CS/diagnoses.jsonl"
  place "$d/prices/weights_l2_v0.json"         "$CS/weights_l2_v0.json"
  local f; for f in sft_diag_train.parquet sft_diag_val.parquet holdout_uids.json export_stats.json; do
    place "$d/sft/$f" "$CS/sft/$f"
  done
  place "$d/acceptance/acceptance_report.json" "$CS/reference_acceptance_report.json"
  say "coldstart ready in $CS (bash run.sh stage1 now needs no OPENAI_API_KEY)"
}

case "${1:-}" in
  diag-sft)  fetch_diag_sft ;;
  rl)        fetch_rl ;;
  coldstart) fetch_coldstart ;;
  all)       fetch_coldstart; fetch_diag_sft; fetch_rl ;;
  *) sed -n '2,19p' "$0"; exit 2 ;;
esac
