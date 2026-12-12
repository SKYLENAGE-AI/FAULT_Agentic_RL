#!/usr/bin/env python3
"""Summarize ALFWorld evaluation passes (paper Table 1 columns).

Each pass plays every task of the split exactly once with greedy decoding. This script
reads the console log of each pass, takes the full-precision validation metrics the
trainer prints ("Initial validation metrics: {...}"; falls back to the 3-decimal console
line), converts the success rates to numbers of solved tasks, and averages the passes.
Greedy decoding is deterministic here, so repeated passes give identical numbers; the
paper's numbers come from one pass.

  python scripts/alfworld/aggregate_eval.py --split unseen --out result.json pass1.log [...]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

FAMILIES = {  # paper column -> task-type key logged by the environment manager
    "Pick": "pick_and_place", "Look": "look_at_obj_in_light",
    "Clean": "pick_clean_then_place_in_recep", "Heat": "pick_heat_then_place_in_recep",
    "Cool": "pick_cool_then_place_in_recep", "Pick2": "pick_two_obj_and_place",
}
DIR_PREFIX = {  # paper column -> ALFWorld task directory prefix
    "Pick": "pick_and_place_simple", "Look": "look_at_obj_in_light",
    "Clean": "pick_clean_then_place_in_recep", "Heat": "pick_heat_then_place_in_recep",
    "Cool": "pick_cool_then_place_in_recep", "Pick2": "pick_two_obj_and_place",
}
SPLIT_DIR = {"unseen": "valid_unseen", "seen": "valid_seen"}


def family_sizes(alfworld_data: str, split: str) -> dict:
    """Number of games per task family, counted from the ALFWorld game files."""
    root = os.path.join(alfworld_data, "json_2.1.1", SPLIT_DIR[split])
    counts = collections.Counter()
    for game in glob.glob(os.path.join(root, "*", "*", "game.tw-pddl")):
        task_dir = os.path.basename(os.path.dirname(os.path.dirname(game)))
        for col, prefix in DIR_PREFIX.items():
            if task_dir.startswith(prefix + "-"):
                counts[col] += 1
    return dict(counts)


def read_metrics(path: str) -> dict:
    text = open(path, errors="replace").read()
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)                    # ANSI colours
    text = re.sub(r"\((?:TaskRunner|WorkerDict)[^)]*\)\s*", "", text)  # Ray line prefixes
    text = re.sub(r"[\"']\s*\n\s*[\"']", "", text)                # join pprint continuations
    out = {}
    for key, value in re.findall(r"(val/[A-Za-z0-9_./]*success_rate):(-?\d+(?:\.\d+)?)", text):
        out[key] = float(value)                                   # console line, %.3f
    for key, value in re.findall(r"'(val/[A-Za-z0-9_./]*success_rate)':\s*(?:np\.float64\()?"
                                 r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text):
        out[key] = float(value)                                   # full precision wins
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=list(SPLIT_DIR), default="unseen")
    ap.add_argument("--alfworld-data", default=os.environ.get("ALFWORLD_DATA", ""))
    a = ap.parse_args()
    passes = [read_metrics(p) for p in a.logs]
    missing = [p for p, m in zip(a.logs, passes) if "val/success_rate" not in m]
    if missing:
        print(f"[aggregate] no val/success_rate in: {missing}", file=sys.stderr)
        return 1
    sizes = family_sizes(a.alfworld_data, a.split) if a.alfworld_data else {}
    n_tasks = sum(sizes.values()) if sizes else None
    mean = lambda key: sum(m[key] for m in passes) / len(passes)
    result = {"split": a.split, "passes": len(passes), "n_tasks": n_tasks,
              "all_percent": round(100 * mean("val/success_rate"), 1),
              "per_pass_all_percent": [round(100 * m["val/success_rate"], 1) for m in passes],
              "families_percent": {}, "solved": {}}
    if n_tasks:
        result["solved"]["All"] = round(mean("val/success_rate") * n_tasks, 2)
    for column, task_type in FAMILIES.items():
        key = f"val/{task_type}_success_rate"
        if all(key in m for m in passes):
            result["families_percent"][column] = round(100 * mean(key), 1)
            if column in sizes:
                result["solved"][column] = round(mean(key) * sizes[column], 2)
    result["family_sizes"] = sizes
    json.dump(result, open(a.out, "w"), indent=2)
    print(json.dumps(result, indent=2))
    if n_tasks:
        fam = " ".join(f"{c} {result['solved'].get(c, '?')}/{sizes.get(c, '?')}" for c in FAMILIES)
        print(f"[aggregate] solved {result['solved']['All']}/{n_tasks}  ({fam})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
