#!/usr/bin/env python3
"""Compare an evaluation result (aggregate_eval.py JSON) with expected solved-task counts given
as labelled pairs, e.g.

  python scripts/alfworld/check_calibration.py result.json All=122 Pick=22 Look=18 Clean=29 Heat=20 Cool=18 Pick2=15

Families are matched by name (never by position), so a transposed pair cannot pass silently.
Exit code 0 iff every listed family matches exactly.
"""
import json
import sys

FAMILIES = ("All", "Pick", "Look", "Clean", "Heat", "Cool", "Pick2")


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    res = json.load(open(sys.argv[1]))
    want = {}
    for item in sys.argv[2:]:
        name, sep, value = item.partition("=")
        if not sep or name not in FAMILIES:
            print(f"[calibrate] bad expectation '{item}': use Family=count with Family in {FAMILIES}")
            return 2
        want[name] = int(value)
    got = {k: res.get("solved", {}).get(k) for k in want}
    ok = all(got[k] is not None and abs(got[k] - want[k]) < 1e-6 for k in want)
    print("[calibrate] expected:", " ".join(f"{k}={v}" for k, v in want.items()))
    print("[calibrate] measured:", " ".join(f"{k}={got[k]}" for k in want))
    print("[calibrate] PASS -- your evaluation reproduces the paper's protocol" if ok else
          "[calibrate] FAIL -- the evaluation protocol differs from the paper's (see README, Troubleshooting)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
