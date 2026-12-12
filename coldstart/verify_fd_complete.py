#!/usr/bin/env python3
"""Verify a frontier_diagnose run actually labelled EVERY trajectory.

Why this exists. frontier_diagnose._pmap deliberately swallows per-item exceptions
("never lets one bad item kill the run") and BudgetExceeded is an ordinary exception,
so a run that walks into its --budget-usd wall does not abort: it logs one
"item failed, skipped" line per remaining trajectory, builds cards from the
trajectories it did finish, and exits 0. A short corpus then flows silently into
export -> beta fit -> SFT, where it looks like a data-scale effect rather than a
truncated label set. Cost is not the reason to care: cache hits return before the
meter is touched (common.py:169-173), so a resume re-pays nothing. Detection is.

  python coldstart/verify_fd_complete.py --rollouts R.jsonl --fd-dir DIR
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def uids(path: Path, key: str = "traj_uid") -> list[str]:
    out = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line)[key])
            except json.JSONDecodeError:
                # a torn final line from a killed process: report, do not crash
                print(f"[verify] WARNING: unparseable line in {path.name} (torn write?)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--fd-dir", required=True)
    ap.add_argument("--price-in-per-m", type=float, default=0.0)
    ap.add_argument("--price-out-per-m", type=float, default=0.0)
    a = ap.parse_args()

    fd = Path(a.fd_dir)
    want = uids(Path(a.rollouts))
    n_want = len(want)
    want_set = set(want)
    if len(want_set) != n_want:
        print(f"[verify] WARNING: rollouts contain {n_want - len(want_set)} duplicate traj_uid")

    ao = fd / "analyst_outputs.jsonl"
    ok_by_traj: dict[str, set] = {}
    n_records = n_bad = 0
    if ao.exists():
        with ao.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    n_bad += 1
                    continue
                n_records += 1
                if r.get("ok"):
                    ok_by_traj.setdefault(r["traj_uid"], set()).add(r.get("analyst"))
    cards = set(uids(fd / "cards.jsonl")) if (fd / "cards.jsonl").exists() else set()

    pt = ct = n_calls = 0
    db = fd / "llm_cache.sqlite"
    if db.exists():
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for (u,) in c.execute("select usage from cache"):
            if not u:
                continue
            d = json.loads(u)
            pt += d.get("pt", 0)
            ct += d.get("ct", 0)
            n_calls += 1
    cost = pt * a.price_in_per_m / 1e6 + ct * a.price_out_per_m / 1e6

    missing_analyst = sorted(want_set - set(ok_by_traj))
    missing_cards = sorted(want_set - cards) if cards else sorted(want_set)

    print(f"rollouts            : {n_want}")
    print(f"analyst records     : {n_records} ({n_bad} unparseable)")
    print(f"trajs with >=1 ok   : {len(ok_by_traj)}")
    print(f"cards               : {len(cards)}")
    print(f"cached calls / cost : {n_calls}  ${cost:.2f}"
          + (f"  (${cost/n_calls:.4f}/call)" if n_calls else ""))
    if missing_analyst:
        print(f"MISSING analyst out : {len(missing_analyst)}  e.g. {missing_analyst[:3]}")
    if missing_cards:
        print(f"MISSING cards       : {len(missing_cards)}  e.g. {missing_cards[:3]}")

    if missing_analyst or missing_cards:
        raise SystemExit(
            "[verify] INCOMPLETE -- re-run the same frontier_diagnose command with a "
            "higher --budget-usd. Completed calls are cached and re-cost nothing, and "
            "cache hits are not metered, so the resume only pays for what is missing.")
    print("[verify] COMPLETE: every rollout has an ok analyst output and a card")


if __name__ == "__main__":
    main()
