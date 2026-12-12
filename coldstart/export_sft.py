#!/usr/bin/env python3
"""Cold start: export the diagnosis-SFT data (paper Sec. 2.2, Eq. (2); Appendix B.1).

Diagnosis rows: (diagnosis prompt, teacher diagnosis JSON). The prompt side goes through
diagnosis.prompts.build_diag_messages + the SAME flatten_messages the RL engine uses; only
the trajectory rendering budget (--max-prompt-tokens) can differ from the RL-time value.
The target is the teacher's diagnosis mapped to the frozen taxonomy, which contains
outcome_seen: the online trajectory gate checks it, so the diagnoser must learn to emit it.

Task rows ("action-replay examples"): single steps of successful trajectories (user =
the exact rollout prompt the policy saw; assistant = its response), format-checked.

Held-out set: N trajectories (200 in the paper) stratified by checkpoint, outcome and
task type; they are excluded from both row types and used by coldstart/acceptance.py.

Defaults reproduce the paper's ALFWorld-4B diagnosis-SFT data exactly (verified to give
byte-identical parquet files and held-out list from the paper run's rollouts and teacher
diagnoses):
  --holdout-mode stratified_rr   equal-share round-robin over (checkpoint, outcome, task type)
  --replay-require-think         action-replay rows must contain a literal <think> (the 4B
                                 policy almost never writes one, so only ~21 rows qualify)
  --gold-schema verbatim         teacher diagnosis JSON as the target, unchanged
  --max-prompt-tokens 12288      trajectory rendering budget of the SFT prompts (RL renders
                                 at 16000, so long trajectories are abbreviated only in SFT)

  python coldstart/export_sft.py --rollouts ... --diagnoses ... \
      --table .../error_table_v1.json --tokenizer /path/to/Qwen3-4B-Instruct-2507 \
      --out-dir .../sft
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coldstart.common import read_jsonl, episode_from_unified            # noqa: E402
from diagnosis.prompts import ErrorTable, build_diag_messages            # noqa: E402
from diagnosis.diagnose import flatten_messages                          # noqa: E402


class _DiagCfg:
    # Trajectory rendering budget of the SFT prompts; set from --max-prompt-tokens in main().
    # The paper's 4B SFT data used 12288; the RL engine renders at
    # algorithm.diag.max_prompt_tokens = 16000.
    max_prompt_tokens = 12288
    keep_head_steps = 4
    keep_tail_steps = 6
    max_errors = 5
    verify = {"max_quote_words": 25}


def select_holdout_stratified(trajs, n: int, seed: int, eligible=None):
    """Trajectory-level holdout of n trajectories, stratified by (checkpoint, outcome,
    task type): each stratum contributes in proportion to its size (largest-remainder
    rounding), sampled with a seeded RNG. Only `eligible` traj_uids (the teacher-diagnosed
    ones) can be held out."""
    strata = defaultdict(list)
    for t in trajs:
        if eligible is not None and t["traj_uid"] not in eligible:
            continue
        key = (str(t.get("ckpt_tag")), int(bool(t["outcome"]["success"])), str(t.get("task_type")))
        strata[key].append(t["traj_uid"])
    total = sum(len(v) for v in strata.values())
    n = min(int(n), total)
    if n <= 0:
        return set(), set()
    keys = sorted(strata)
    quota = {k: n * len(strata[k]) / total for k in keys}
    alloc = {k: int(quota[k]) for k in keys}
    rest = n - sum(alloc.values())
    for k in sorted(keys, key=lambda k: (-(quota[k] - alloc[k]), k))[:rest]:
        alloc[k] += 1
    rng = random.Random(seed)
    held = set()
    for k in keys:
        pool = sorted(strata[k])
        rng.shuffle(pool)
        held.update(pool[:alloc[k]])
    tasks = {t["task_id"] for t in trajs if t["traj_uid"] in held}
    return held, tasks


def select_holdout_stratified_rr(trajs, n: int, seed: int):
    """Paper rule (ALFWorld-4B): bucket ALL trajectories by (checkpoint, outcome, task type)
    in file order, shuffle each bucket with random.Random(seed), then take one trajectory
    per bucket in sorted-key order (round robin, from the end of each shuffled bucket) until
    n are held out. Every stratum contributes about equally (successes are over-represented
    relative to their share)."""
    buckets = defaultdict(list)
    for t in trajs:
        buckets[(t.get("ckpt_tag"), t["outcome"]["success"], t.get("task_type"))].append(t["traj_uid"])
    rng = random.Random(seed)
    for v in buckets.values():
        rng.shuffle(v)
    keys = sorted(buckets, key=str)
    held, i = set(), 0
    while len(held) < n and any(buckets[k] for k in keys):
        k = keys[i % len(keys)]
        if buckets[k]:
            held.add(buckets[k].pop())
        i += 1
    tasks = {t["task_id"] for t in trajs if t["traj_uid"] in held}
    return held, tasks


def select_holdout(trajs, n: int, seed: int, n_tasks: int | None = None,
                   task_ids=None):
    """Task-level holdout (optional; --holdout-mode task): pick whole TASKS, then exclude
    all of their trajectories, so no task appears on both sides of the split.

    Three stopping rules, in precedence order:
      * `task_ids` -- use exactly this set (a shared list across cold-start runs).
      * `n_tasks` -- stop after this many whole tasks.
      * `n` -- stop once this many trajectories have accumulated.
    """
    by_task = defaultdict(list)
    task_type = {}
    for t in trajs:
        by_task[t["task_id"]].append(t["traj_uid"])
        task_type[t["task_id"]] = t.get("task_type")
    if task_ids is not None:
        missing = sorted(set(task_ids) - set(by_task))
        if missing:
            raise SystemExit(f"[sft] {len(missing)} holdout task_ids absent from the "
                             f"rollouts, e.g. {missing[:3]} -- wrong list for these rollouts?")
        holdout_tasks = sorted(set(task_ids))
        return {u for tid in holdout_tasks for u in by_task[tid]}, set(holdout_tasks)
    buckets = defaultdict(list)
    for tid in sorted(by_task):
        buckets[task_type[tid]].append(tid)
    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets, key=str)
    holdout_tasks, i = [], 0
    n_traj = 0
    while any(buckets[k] for k in keys):
        if n_tasks is not None:
            if len(holdout_tasks) >= n_tasks:
                break
        elif n_traj >= n:
            break
        k = keys[i % len(keys)]
        if buckets[k]:
            tid = buckets[k].pop()
            holdout_tasks.append(tid)
            n_traj += len(by_task[tid])
        i += 1
    return {u for tid in holdout_tasks for u in by_task[tid]}, set(holdout_tasks)


def has_action_format(resp: str, env: str = "alfworld") -> bool:
    if env == "search_qa":
        # Search-QA steps are <search>query</search> (a retrieval turn) or
        # <answer>text</answer> (the terminal turn); the env projector accepts exactly one,
        # so a valid acting example is the XOR of the two well-formed pairs.
        low = resp.lower()
        has_search = "<search>" in low and "</search>" in low
        has_answer = "<answer>" in low and "</answer>" in low
        return has_search != has_answer
    # A valid acting example needs a parseable <action>...</action> pair -- the same bar
    # the env's action projector applies at rollout time. A literal <think> is NOT
    # required: under enable_thinking=False the chat template of a thinking-capable model
    # (Qwen3-1.7B) pre-fills the <think> opener into the prompt, so responses never
    # contain it.
    return "<action>" in resp and "</action>" in resp


def build_gold_full(diag: dict, max_errors: int = _DiagCfg.max_errors) -> dict:
    """Full-schema target = the teacher diagnosis mapped to the frozen table, in exactly
    the output schema of the diagnosis prompt (DIAG_SCHEMA_TEXT). Entries whose L2 was
    pruned or absent keep their L1 id with l2 = null (the L1 fallback class)."""
    errors = []
    for e in diag.get("errors", []) or []:
        l2 = e.get("l2")
        if l2 is not None and str(l2).strip().lower() in ("", "none", "null"):
            l2 = None
        errors.append({"l1": e.get("l1"), "l2": l2, "step": e.get("step"),
                       "quote": e.get("quote", ""),
                       "severity_hint": _severity(e.get("severity_hint"))})
    off = [{"label": o.get("label", ""), "step": o.get("step"), "quote": o.get("quote", ""),
            "mechanism": o.get("mechanism", "")} for o in (diag.get("off_table") or [])]
    return {"outcome_seen": str(diag.get("outcome_seen", "")),
            "errors": errors[:max_errors],
            "dominant": diag.get("dominant"),
            "off_table": off}


def _severity(v) -> str:
    """Teacher cards use high|mid|low; the diagnosis prompt asks for minor|major|fatal."""
    s = str(v or "").strip().lower()
    return {"high": "fatal", "mid": "major", "low": "minor"}.get(s, s or "major")


def merged_l2_rescue(table_json: dict) -> dict[str, str]:
    """(--gold-schema minimal only) Map L1-only entries of an L1 group that holds >= 1
    pruned_rare L2 and exactly one active L2 onto that active L2. Off by default: the
    paper merges rare L2 classes back into their L1 family instead."""
    out = {}
    for g in table_json.get("l1") or []:
        l2s = g.get("l2") or []
        active = [l["id"] for l in l2s if l.get("status") != "pruned_rare"]
        pruned = [l["id"] for l in l2s if l.get("status") == "pruned_rare"]
        if pruned and len(active) == 1:
            out[str(g["id"])] = active[0]
    return out


def build_gold(diag, max_errors: int = _DiagCfg.max_errors,
               rescue: dict[str, str] | None = None) -> tuple[dict, int, int]:
    """(--gold-schema minimal; NOT the paper's configuration) {"errors":[{"l2","step",
    "quote"}]} only. It omits outcome_seen, so a diagnoser trained on it fails the online
    trajectory gate unless algorithm.diag.require_outcome_agreement=False, and it drops
    L1-fallback (_other/null) entries. Kept for comparison only."""
    errors, n_skipped, n_rescued = [], 0, 0
    for e in diag.get("errors", []) or []:
        l2 = e.get("l2")
        if l2 is None or str(l2).strip().lower() in ("", "none", "null") \
                or str(l2).endswith("_other"):
            target = (rescue or {}).get(str(e.get("l1")))
            if target is None:
                n_skipped += 1
                continue
            l2 = target
            n_rescued += 1
        errors.append({"l2": str(l2), "step": e.get("step"), "quote": e.get("quote")})
    return {"errors": errors[:max_errors]}, n_skipped, n_rescued


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--diagnoses", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gold-schema", choices=["verbatim", "full", "minimal"], default="verbatim",
                    help="verbatim (paper, 4B): the teacher diagnosis JSON unchanged; "
                         "full: re-mapped to the diagnosis prompt's schema (severity high/mid/low -> "
                         "fatal/major/minor, off_table entries rebuilt); "
                         "minimal: errors[l2,step,quote] only (no outcome_seen)")
    ap.add_argument("--max-prompt-tokens", type=int, default=12288,
                    help="trajectory rendering budget of the SFT prompts (paper 4B: 12288; RL: 16000)")
    ap.add_argument("--replay-require-think", dest="replay_require_think", action="store_true",
                    default=True,
                    help="(default, paper 4B) action-replay rows must contain a literal <think>")
    ap.add_argument("--no-replay-require-think", dest="replay_require_think", action="store_false",
                    help="accept every step with a well-formed <action>...</action> as a replay row")
    ap.add_argument("--holdout", type=int, default=200,
                    help="held-out trajectories for the acceptance test (paper: 200)")
    ap.add_argument("--holdout-mode", choices=["stratified_rr", "stratified", "task"],
                    default="stratified_rr",
                    help="stratified_rr (paper, 4B): equal-share round robin over (checkpoint, "
                         "outcome, task type); stratified: proportional to stratum size; "
                         "task: whole tasks")
    ap.add_argument("--holdout-n-tasks", type=int, default=None,
                    help="(--holdout-mode task) hold out this many whole tasks")
    ap.add_argument("--holdout-tasks", default=None,
                    help="JSON list of task_ids to hold out (implies whole-task holdout)")
    ap.add_argument("--task-ratio", type=int, default=3,
                    help="at most this many action-replay rows per diagnosis row")
    ap.add_argument("--max-tokens", type=int, default=17408)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--min-val", type=int, default=8,
                    help="floor on validation rows (each SFT data-parallel rank needs >=1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rescue-merged-l2", action="store_true",
                    help="(minimal schema only) remap merge-demoted entries; off by default")
    a = ap.parse_args()
    _DiagCfg.max_prompt_tokens = int(a.max_prompt_tokens)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    table = ErrorTable(a.table)
    rescue = (merged_l2_rescue(json.loads(Path(a.table).read_text()))
              if (a.gold_schema == "minimal" and a.rescue_merged_l2) else {})
    trajs = [t for p in a.rollouts for t in read_jsonl(p)]
    diag_by_uid = {d["traj_uid"]: d for d in read_jsonl(a.diagnoses)}
    rng = random.Random(a.seed)

    if a.holdout_tasks:
        fixed_tasks = json.loads(Path(a.holdout_tasks).read_text())
        holdout, holdout_tasks = select_holdout(trajs, a.holdout, a.seed, task_ids=fixed_tasks)
        holdout_mode = "fixed_task_list"
    elif a.holdout_mode == "stratified_rr":
        holdout, holdout_tasks = select_holdout_stratified_rr(trajs, a.holdout, a.seed)
        holdout_mode = "stratified_round_robin"
    elif a.holdout_mode == "task":
        holdout, holdout_tasks = select_holdout(trajs, a.holdout, a.seed,
                                                n_tasks=a.holdout_n_tasks)
        holdout_mode = "task"
    else:
        holdout, holdout_tasks = select_holdout_stratified(trajs, a.holdout, a.seed,
                                                           eligible=set(diag_by_uid))
        holdout_mode = "stratified_trajectories"
    (out / "holdout_uids.json").write_text(json.dumps(sorted(holdout)))
    (out / "holdout_task_ids.json").write_text(json.dumps(sorted(holdout_tasks)))

    # diag rows: the assistant target is the teacher diagnosis JSON; the user prompt is
    # the flattened RL-time diagnosis prompt (single user turn = engine path).
    diag_rows = []
    n_other_dropped = n_rescued_total = n_rows_empty_gold = 0
    for t in trajs:
        if t["traj_uid"] in holdout:
            continue
        d = diag_by_uid.get(t["traj_uid"])
        if d is None:
            continue
        ep = episode_from_unified(t)
        msgs = build_diag_messages(ep, table, _DiagCfg, tok)
        if a.gold_schema == "verbatim":
            gold = dict(d["diag"])
        elif a.gold_schema == "full":
            gold = build_gold_full(d["diag"])
        else:
            gold, n_skipped, n_resc = build_gold(d["diag"], rescue=rescue)
            n_other_dropped += n_skipped
            n_rescued_total += n_resc
        if not gold["errors"]:
            n_rows_empty_gold += 1
        diag_rows.append({
            "messages": [{"role": "user", "content": flatten_messages(msgs)},
                         {"role": "assistant",
                          "content": json.dumps(gold, ensure_ascii=False)}],
            "sample_type": "diag", "traj_uid": t["traj_uid"],
            "task_id": t["task_id"], "ckpt_tag": t.get("ckpt_tag")})

    # task rows (action replay): successful trajectories only, per step, format-checked.
    task_pool = []
    for t in trajs:
        if not t["outcome"]["success"] or t["traj_uid"] in holdout:
            continue
        for s in t["steps"]:
            if has_action_format(s["response"], t.get("env", "alfworld")) and \
                    (not a.replay_require_think or "<think>" in s["response"]):
                task_pool.append({
                    "messages": [{"role": "user", "content": s["observation_prompt"]},
                                 {"role": "assistant", "content": s["response"]}],
                    "sample_type": "task", "traj_uid": t["traj_uid"],
                    "task_id": t["task_id"], "ckpt_tag": t.get("ckpt_tag")})
    rng.shuffle(task_pool)
    task_rows = task_pool[: a.task_ratio * len(diag_rows)]

    def tok_len(msgs) -> int:
        return len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))

    rows, n_drop = [], 0
    for r in diag_rows + task_rows:
        if tok_len(r["messages"]) <= a.max_tokens:
            rows.append(r)
        else:
            n_drop += 1        # drop over-long rather than truncate (truncation eats the table/JSON)
    rng.shuffle(rows)
    # verl's SFT val dataloader shards by rank and drops empty shards silently ->
    # "stack expects a non-empty TensorList" when n_val < world size; keep a floor.
    n_val = min(max(int(len(rows) * a.val_ratio), a.min_val), max(1, len(rows) - 1))
    pd.DataFrame(rows[n_val:]).to_parquet(out / "sft_diag_train.parquet")
    pd.DataFrame(rows[:n_val]).to_parquet(out / "sft_diag_val.parquet")
    # per-class support of the diagnosis targets that actually reach the loss
    cls_occ, cls_tasks = defaultdict(int), defaultdict(set)
    for r in rows:
        if r["sample_type"] != "diag":
            continue
        for e in json.loads(r["messages"][1]["content"])["errors"]:
            key = f'{e.get("l1")}/{e.get("l2")}' if e.get("l2") and "l1" in e else \
                (f'{e.get("l1")}/_other' if "l1" in e else str(e.get("l2")))
            cls_occ[key] += 1
            cls_tasks[key].add(r["task_id"])
    support = {k: {"occurrences": v, "tasks": len(cls_tasks[k])}
               for k, v in sorted(cls_occ.items(), key=lambda kv: -kv[1])}

    stats = {"n_diag": len(diag_rows), "n_task": len(task_rows),
             "n_dropped_overlong": n_drop, "n_val": n_val,
             "gold_schema": {"verbatim": "teacher diagnosis JSON (verbatim)",
                             "full": "outcome_seen,errors[].{l1,l2,step,quote,severity_hint},dominant,off_table",
                             "minimal": "errors[].{l2,step,quote}"}[a.gold_schema],
             "replay_require_think": bool(a.replay_require_think),
             "n_other_entries_dropped": n_other_dropped,
             "n_entries_rescued_from_merge": n_rescued_total,
             "n_rows_empty_gold": n_rows_empty_gold,
             "n_holdout_trajs": len(holdout), "n_holdout_tasks": len(holdout_tasks),
             "holdout_mode": holdout_mode, "holdout_tasks_file": a.holdout_tasks,
             "n_train_tasks": len({r["task_id"] for r in rows}),
             "max_tokens": a.max_tokens,
             "max_prompt_tokens": _DiagCfg.max_prompt_tokens,
             "n_class_keys": len(support),
             "class_support": support,
             "real_task_ratio": (len(task_rows) / max(1, len(diag_rows)))}
    (out / "export_stats.json").write_text(json.dumps(stats, indent=1))
    print("[sft] " + json.dumps({k: v for k, v in stats.items() if k != "class_support"}))


if __name__ == "__main__":
    main()
