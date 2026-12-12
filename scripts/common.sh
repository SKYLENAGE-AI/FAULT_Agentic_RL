#!/usr/bin/env bash
# Shared defaults for every stage launcher (sourced, never executed directly).
#
#   FAULT_ROOT      repository root                     (default: this repository)
#   FRAMEWORK_ROOT  the trainer, patched by setup.sh    (default: $FAULT_ROOT/framework)
#   FAULT_WORK      everything the stages write          (default: $FAULT_ROOT/runtime)
#   FAULT_MODELS    base and exported models             (default: $FAULT_ROOT/models)
#   ALFWORLD_DATA   ALFWorld game files                  (default: $FAULT_WORK/data/alfworld)
#   MODEL_SIZE      4b (Qwen3-4B-Instruct-2507, default) | 1.7b (Qwen3-1.7B)
#
# Relative paths given in any of these variables, or in MODEL_PATH / TABLE / WEIGHTS /
# BASE_MODEL, are resolved against the directory you launched from (the launchers later
# change into framework/, so they are made absolute here).

# absolute path of $1 without requiring it to exist (relative to the launch directory)
_fault_abs(){ case "$1" in ""|/*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }

FAULT_ROOT="${FAULT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
FRAMEWORK_ROOT="$(_fault_abs "${FRAMEWORK_ROOT:-$FAULT_ROOT/framework}")"
WORK="$(_fault_abs "${FAULT_WORK:-$FAULT_ROOT/runtime}")"
MODELS="$(_fault_abs "${FAULT_MODELS:-$FAULT_ROOT/models}")"
export FAULT_ROOT FRAMEWORK_ROOT
export ALFWORLD_DATA="$(_fault_abs "${ALFWORLD_DATA:-$WORK/data/alfworld}")"
for _v in TABLE WEIGHTS BASE_MODEL AGENT_DATA_ROOT; do
  if [ -n "${!_v:-}" ]; then export "$_v=$(_fault_abs "${!_v}")"; fi
done
# MODEL_PATH: only rewrite it if it exists locally (keeps a Hugging Face repo id usable)
if [ -n "${MODEL_PATH:-}" ] && [ -e "$MODEL_PATH" ]; then export MODEL_PATH="$(cd "$MODEL_PATH" && pwd -P)"; fi

MODEL_SIZE="${MODEL_SIZE:-4b}"
case "$MODEL_SIZE" in
  4b)   BASE_NAME="Qwen3-4B-Instruct-2507" ;;
  1.7b) BASE_NAME="Qwen3-1.7B" ;;
  *) echo "MODEL_SIZE must be 4b or 1.7b (got '$MODEL_SIZE')" >&2; exit 2 ;;
esac
export MODEL_SIZE BASE_NAME

# ---- runtime environment of the validated runs -------------------------------------------
# The trainer and the vendored ALFWorld package are imported from this repository (as in
# the paper runs: framework/ and its env_package/alfworld are put on PYTHONPATH).
[ -n "${FRAMEWORK_ENV_BIN:-}" ] && export PATH="$FRAMEWORK_ENV_BIN:$PATH"
case ":${PYTHONPATH:-}:" in
  *":$FRAMEWORK_ROOT:"*) ;;
  *) export PYTHONPATH="$FRAMEWORK_ROOT:$FRAMEWORK_ROOT/agent_system/environments/env_package/alfworld${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=true
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARN}"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export WANDB_MODE=disabled WANDB_DISABLED=true
# Ray's socket paths must stay short (AF_UNIX limit of 107 bytes), so keep RAY_TMPDIR in /tmp.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_fault_$(id -u)}"
mkdir -p "$RAY_TMPDIR"
unset PYTORCH_CUDA_ALLOC_CONF

# merge_to_hf <FSDP actor dir | HF dir> <target dir>: echo the HF model directory
merge_to_hf(){
  local src dst
  src="$(_fault_abs "${1%/}")"; dst="$(_fault_abs "$2")"
  if [ -f "$src/model.safetensors" ] || [ -f "$src/model.safetensors.index.json" ]; then
    echo "$src"; return 0
  fi
  [ -d "$src" ] || { echo "merge_to_hf: no such checkpoint directory: $src" >&2; return 1; }
  if [ ! -f "$dst/model.safetensors" ] && [ ! -f "$dst/model.safetensors.index.json" ]; then
    mkdir -p "$dst"
    ( cd "$FRAMEWORK_ROOT" && python3 scripts/model_merger.py merge \
        --backend fsdp --local_dir "$src" --target_dir "$dst" ) >&2 || return 1
  fi
  [ -f "$dst/model.safetensors" ] || [ -f "$dst/model.safetensors.index.json" ] || return 1
  echo "$dst"
}

# wait_gpus_idle [timeout_s]: wait until the GPUs this run will use (CUDA_VISIBLE_DEVICES, or
# all of them when it is unset) each use no more than 2 GB; a process that has just exited may
# still be releasing memory for a few seconds
wait_gpus_idle(){
  local timeout="${1:-600}" t0 busy vis=""
  t0=$(date +%s)
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then vis="-i ${CUDA_VISIBLE_DEVICES}"; fi
  while :; do
    busy=$(nvidia-smi $vis --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '$1>2000' | wc -l)
    [ "$busy" -eq 0 ] && return 0
    [ $(( $(date +%s) - t0 )) -lt "$timeout" ] || { echo "GPUs still busy after ${timeout}s" >&2; return 1; }
    sleep 10
  done
}

# wait_http <url> <pid> <timeout_s>: wait until <url> answers, fail if <pid> dies
wait_http(){
  local url="$1" pid="$2" timeout="${3:-1800}" t0
  t0=$(date +%s)
  until curl -sf "$url" >/dev/null 2>&1; do
    kill -0 "$pid" 2>/dev/null || return 1
    [ $(( $(date +%s) - t0 )) -lt "$timeout" ] || return 1
    sleep 10
  done
}

# fd_coverage <cards.jsonl> <rollouts.jsonl>...: fraction of rollouts with a teacher card
fd_coverage(){
  local cards="$1"; shift
  [ -s "$cards" ] || { echo 0; return 0; }
  python3 - "$cards" "$@" <<'PY'
import json, sys
def uids(path):
    return {json.loads(l)["traj_uid"] for l in open(path) if l.strip()}
cards = uids(sys.argv[1])
want = set().union(*(uids(p) for p in sys.argv[2:]))
print(f"{len(cards & want) / max(1, len(want)):.4f}")
PY
}

# teacher_diagnose <fd_dir> <config> <budget> <workers> <log> <rollouts.jsonl>...
# Runs (or resumes) the teacher diagnosis (temperature 0; see <config>) until every rollout
# has a card; a few trajectories whose teacher output stays unparsable are tolerated
# (>= 98% coverage). Cached calls are free, so re-running resumes where it stopped.
teacher_diagnose(){
  local fd="$1" cfg="$2" budget="$3" workers="$4" logf="$5"; shift 5
  local cov; cov="$(fd_coverage "$fd/cards.jsonl" "$@")"
  [ "$cov" = "1.0000" ] && return 0
  if [ -z "${OPENAI_API_KEY:-}" ] && awk "BEGIN{exit !($cov >= 0.98)}"; then
    echo "[teacher] card coverage $cov >= 0.98 and no OPENAI_API_KEY set: keeping the existing cards" >&2
    return 0
  fi
  : "${OPENAI_API_KEY:?the teacher model needs OPENAI_API_KEY; OPENAI_MODEL and OPENAI_BASE_URL are optional (see $cfg)}"
  python3 -m coldstart.frontier_diagnose --rollouts "$@" --output-dir "$fd" \
     --config "$cfg" --budget-usd "$budget" --workers "$workers" >> "$logf" 2>&1
  local r; for r in "$@"; do
    python3 -m coldstart.verify_fd_complete --rollouts "$r" --fd-dir "$fd" >> "$logf" 2>&1 || true
  done
  cov="$(fd_coverage "$fd/cards.jsonl" "$@")"
  echo "[teacher] card coverage $cov" >&2
  awk "BEGIN{exit !($cov >= 0.98)}"
}
