#!/usr/bin/env bash
# Calibration -- check that YOUR evaluation setup reproduces the paper's evaluation exactly.
#
#   bash scripts/alfworld/calibrate_eval.sh <paper FAULT-4B checkpoint (Hugging Face dir)>
#
# Greedy decoding is deterministic in this setup, so evaluating the paper's ALFWorld-4B FAULT
# checkpoint must give exactly the published numbers, task family by task family:
#   All 122/134 (91.0%)   Pick 22/24   Look 18/18   Clean 29/31   Heat 20/23   Cool 18/21   Pick2 15/17
# A different total or a different family split means the protocol differs (environment,
# package versions, prompt, decoding, game set), not noise. Run this before a long training
# run. The target is given as labelled pairs; override it with, e.g.,
#   EXPECT="All=122 Pick=22 Look=18 Clean=29 Heat=20 Cool=18 Pick2=15"
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/../common.sh"
CKPT="${1:?usage: calibrate_eval.sh <Hugging Face model dir of the checkpoint to check>}"
EXPECT="${EXPECT:-All=122 Pick=22 Look=18 Clean=29 Heat=20 Cool=18 Pick2=15}"

OUTD="$(_fault_abs "${OUTD:-$WORK/outputs/eval/calibration}")"
export OUTD EVAL_REPEATS=1
bash "$HERE/evaluation.sh" "$CKPT" unseen

RESULT="$(ls -t "$OUTD"/*_unseen.json | head -1)"
python3 "$HERE/check_calibration.py" "$RESULT" $EXPECT
