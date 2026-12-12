#!/usr/bin/env bash
# Stage 0 check: Python packages, GPUs, imports from this repository, ALFWorld data, and one
# ALFWorld game step -- run with the same environment as the training/evaluation launchers.
#   bash run.sh check
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../common.sh"
exec python3 "$HERE/../check_setup.py"
