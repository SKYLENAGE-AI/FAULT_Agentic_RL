#!/usr/bin/env bash
# =============================================================================
# setup.sh -- connect FAULT to the base trainer shipped in framework/.
#
# What it does (safe to re-run; every step is idempotent):
#   1. links the FAULT package diagnosis/ into the trainer as agent_system/diagnosis
#      (a RELATIVE link, so the repository can be moved or copied; a stale link is repaired)
#   2. applies FAULT's labelled hooks to the trainer (patches/apply_patches.py; every
#      insertion carries a DIAG-PATCH marker, so a second run changes nothing)
#
# After this, install the trainer into your environment (Stage 0 in README.md):
#   pip install -e framework --no-deps
#
# Usage:
#   bash setup.sh                       # link + patch framework/
#   bash setup.sh --check               # only verify the patch anchors; write nothing
#   bash setup.sh --framework-root DIR  # patch another copy of the trainer
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$HERE"

FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-$HERE/framework}"
CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --framework-root) FRAMEWORK_ROOT="${2:?}"; shift 2 ;;
    --check)          CHECK=1; shift ;;
    --benchmark)      [ "${2:-}" = "alfworld" ] || { echo "only --benchmark alfworld is shipped" >&2; exit 2; }; shift 2 ;;
    -h|--help)        sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
say(){ echo "[setup] $*"; }

PY="$(command -v python3 || command -v python || true)"
[ -n "$PY" ] || { echo "[setup] python3 not found" >&2; exit 1; }

if [ ! -d "$FRAMEWORK_ROOT/agent_system" ]; then
  echo "[setup] base trainer not found at $FRAMEWORK_ROOT (expected framework/agent_system)" >&2
  exit 1
fi
FRAMEWORK_ROOT="$(cd "$FRAMEWORK_ROOT" && pwd -P)"

if [ "$CHECK" -eq 1 ]; then
  say "verifying patch anchors in $FRAMEWORK_ROOT (no writes)"
  exec "$PY" patches/apply_patches.py --framework-root "$FRAMEWORK_ROOT" --check
fi

# ---- 1. relative symlink diagnosis/ -> framework/agent_system/diagnosis ---------------
LINK="$FRAMEWORK_ROOT/agent_system/diagnosis"
WANT="$HERE/diagnosis"
REL="$("$PY" -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' \
        "$WANT" "$FRAMEWORK_ROOT/agent_system")"
if [ -L "$LINK" ] && [ "$(cd "$LINK" 2>/dev/null && pwd -P)" = "$WANT" ]; then
  say "diagnosis link already present"
elif [ -L "$LINK" ]; then
  say "replacing a stale diagnosis link"
  ln -sfn "$REL" "$LINK"
elif [ -e "$LINK" ]; then
  echo "[setup] $LINK exists and is not a link; refusing to overwrite it" >&2
  exit 1
else
  say "linking diagnosis/ -> framework/agent_system/diagnosis"
  ln -s "$REL" "$LINK"
fi

# ---- 2. FAULT hooks ----------------------------------------------------------------------
say "applying FAULT hooks"
"$PY" patches/apply_patches.py --framework-root "$FRAMEWORK_ROOT"

cat <<EOF

[setup] done. Next (README.md, Stage 0):
    pip install -e framework --no-deps
    bash run.sh check
EOF
