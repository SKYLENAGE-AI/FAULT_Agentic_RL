#!/usr/bin/env python3
"""Cold start: build the frozen error taxonomy from the accepted teacher labels, then
classify ALL labels against it (paper Appendix B.1, "Taxonomy construction").

Both induction passes (Phase A growth, Phase B assignment) are run by the teacher model,
GPT-5.6 Sol at temperature 0: the `reviewer` entry of configs/coldstart.yaml. By default the
growth pass starts from six generic L1 families (STARTER_L1); --no-seed-table starts from an
empty table instead.

  Phase A (grow, sequential): unique normalized labels, most frequent first, one
    representative item each, chunks of --grow-chunk (25). Failed inductions do NOT
    count toward convergence. Freeze after 2 consecutive successful chunks adding
    <=1 new class (and >=200 labels seen), or at --grow-max-chunks.
  Phase B (assign, parallel): remaining unique labels classified against the FROZEN
    table (verdict SAME:<l2_id> | OFF only), chunks of 30, threaded.
  Propagate: every one of the ~14K items gets its (l1, l2) via its normalized label.
    (Items sharing an exact normalized label are treated as one mechanism.)

Outputs error_table_v1.json + diagnoses.jsonl exactly as before.

  python coldstart/converge_table.py --cards .../cards.jsonl \
      --rollouts ... --config configs/coldstart.yaml --output-dir .../full
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coldstart.common import read_jsonl, load_clients          # noqa: E402
from diagnosis.table_manager import ErrorTableManager, TableConfig   # noqa: E402
from diagnosis.verify import extract_json_object               # noqa: E402


STARTER_L1 = [
    {"id": "E1", "slug": "state_misjudgment", "name": "state misjudgment",
     "definition": "acts on a belief about the world state that the latest observation contradicts",
     "beta0": -1.0, "l2": []},
    {"id": "E2", "slug": "unsupported_inference", "name": "unsupported inference",
     "definition": "asserts or relies on a fact no prior observation supports",
     "beta0": -1.0, "l2": []},
    {"id": "E3", "slug": "repeat_ineffective", "name": "repeat ineffective action",
     "definition": "repeats an action after the environment signalled it had no effect",
     "beta0": -1.0, "l2": []},
    {"id": "E4", "slug": "loop_no_progress", "name": "loop without progress",
     "definition": "cycles through a short action pattern without state progress",
     "beta0": -1.0, "l2": []},
    {"id": "E5", "slug": "goal_deviation", "name": "goal deviation",
     "definition": "pursues an object/receptacle/subtask different from the task goal",
     "beta0": -1.0, "l2": []},
    {"id": "E6", "slug": "premature_abandon", "name": "premature abandonment",
     "definition": "stops exploring or commits an end state while cheap options remain",
     "beta0": -1.0, "l2": []},
]

ASSIGN_SYSTEM = """You are assigning error observations to a FROZEN two-level error table. For each observation output exactly one verdict:
- SAME:<l2_id>   it is the same MECHANISM as that existing L2 row (compare signal/behavior/missing-link/consequence, not wording)
- SAME:<l1_id>   it belongs to that L1 family but matches no specific L2
- OFF            it fits nowhere in the table
Output ONE JSON object only:
{"classifications": [{"index": 0, "verdict": "SAME:E1.x" | "SAME:E1" | "OFF"}]}"""


def norm_label(s: str) -> str:
    s = str(s or "").strip().lower()
    s = re.sub(r"[\s\-]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


class _Adapter:
    def __init__(self, client):
        self.client = client

    def complete(self, messages, temperature=0.0, max_tokens=4096) -> str:
        return self.client.chat(messages, tag="table_inductor",
                                temperature=temperature, max_tokens=max_tokens)


def table_block(raw: dict) -> str:
    lines = []
    for g in raw["l1"]:
        lines.append(f'- {g["id"]} {g.get("slug", "")}: {g["definition"]}')
        for l2 in g.get("l2") or []:
            if l2.get("status") == "pruned_rare":
                continue
            lines.append(f'    - {l2["id"]} {l2.get("slug", "")}: {l2["definition"]}')
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--grow-chunk", type=int, default=25)
    ap.add_argument("--grow-max-chunks", type=int, default=60)
    ap.add_argument("--inductor-max-tokens", type=int, default=4096,
                    help="completion cap for the growth pass (paper run: 4096). If the inductor "
                         "spends reasoning tokens, they count toward this cap; raise it then.")
    ap.add_argument("--assign-chunk", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-count-for-v1", type=int, default=5)
    ap.add_argument("--budget-usd", type=float, default=300.0)
    ap.add_argument("--seed-table", dest="seed_table", action="store_true", default=True,
                    help="(default, paper run) start from the six generic L1 families in STARTER_L1")
    ap.add_argument("--no-seed-table", dest="seed_table", action="store_false",
                    help="start from an empty table instead")
    ap.add_argument("--seed-table-file", default=None,
                    help="seed L1s from a converged table json (e.g. ALFWorld "
                         "error_table_v1.json) instead of the built-in STARTER_L1; "
                         "l2 lists are reset (they re-converge per env)")
    ap.add_argument("--env", default="alfworld")
    ap.add_argument("--seed-keep-l2", action="store_true",
                    help="keep the seed table's L2 lists (same-env round-2 growth "
                         "targeting off_table mass) instead of resetting them")
    a = ap.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cards = read_jsonl(a.cards)
    # Deterministic convergence order: base-collection sources first (priority 0),
    # any other source next, then by traj_uid within a tier.
    order = {"base": 0, "aw_base": 0}
    cards.sort(key=lambda c: (order.get(str(c.get("ckpt_tag")), 1), str(c["traj_uid"])))

    # flatten items; group by normalized label
    items = []
    for c in cards:
        for e in c["errors"]:
            label = "; ".join(str(v) for v in e["labels_by_analyst"].values())
            items.append({"traj_uid": c["traj_uid"], "group_id": e.get("group_id"),
                          "label": label, "nlabel": norm_label(label),
                          "mechanism": e.get("mechanism", ""),
                          "step": (e["steps"][0] if e.get("steps") else None),
                          "quote": e.get("quote", ""), "outcome": c["outcome"]})
    by_label: dict = defaultdict(list)
    for it in items:
        by_label[it["nlabel"]].append(it)
    uniq = sorted(by_label, key=lambda k: -len(by_label[k]))
    print(f"[table] items={len(items)}  unique normalized labels={len(uniq)}")

    _, reviewer, meter, _cfg = load_clients(a.config, out / "llm_cache.sqlite", a.budget_usd)
    tm = ErrorTableManager(TableConfig(
        table_path="", export_dir=str(out), inductor="frontier",
        min_pending_items=1, cooldown_steps=0, off_table_consecutive=0,
        max_items_per_induction=a.grow_chunk,
        # Grow induction emits a verbose per-item JSON (verdict+reason+new_entry) for the
        # full chunk. If the endpoint spends reasoning tokens, they count toward completion
        # and the default 4096 cap truncates the JSON mid-array -> _parse None -> every grow
        # chunk fails -> 0 L2. Give it ample room; billing is on actual tokens, so a high
        # ceiling costs nothing when unused.
        inductor_max_tokens=a.inductor_max_tokens,
        # Growth-pass temperature comes from the reviewer spec (0.0 for GPT-5.6 Sol, the
        # paper's inductor); a null spec temperature is OMITTED here too, as reviewer.chat()
        # does for the assignment pass.
        inductor_temperature=reviewer.spec.temperature,
        max_new_l1_per_run=6, max_new_l2_per_run=25, allow_new_l1=True),
        frontier_client=_Adapter(reviewer))
    if a.seed_table_file:
        _prev = json.loads(Path(a.seed_table_file).read_text())
        seed_l1 = [{"id": x["id"], "slug": x.get("slug", x["id"]),
                    "name": x.get("name", ""), "definition": x["definition"],
                    "beta0": x.get("beta0", -1.0),
                    "l2": (x.get("l2", []) if a.seed_keep_l2 else [])} for x in _prev["l1"]]
        print(f"[table] seeded {len(seed_l1)} L1s from {a.seed_table_file}")
    else:
        seed_l1 = [dict(x) for x in STARTER_L1] if a.seed_table else []
    tm.raw = {"version": 1, "env": a.env, "l1": seed_l1}

    label_map: dict = {}          # nlabel -> {"l1":..., "l2":...} | None(OFF)

    # ---------------- Phase A: sequential grow on diverse representatives ----------
    frozen = False
    growth: list = []
    step = 0
    seen = 0
    pending_labels = list(uniq)
    while pending_labels and not frozen and step < a.grow_max_chunks:
        chunk_labels = pending_labels[: a.grow_chunk]
        pending_labels = pending_labels[a.grow_chunk:]
        chunk = []
        for nl in chunk_labels:
            rep = max(by_label[nl], key=lambda it: len(it.get("mechanism", "")))
            chunk.append(rep)
        step += 1
        seen += len(chunk)
        before = (len(tm.raw["l1"]),
                  sum(len(g.get("l2") or []) for g in tm.raw["l1"]))
        tm._pending = list(chunk)
        tm._streak = 999
        m = tm.induce(step)
        ok = bool(m.get("table/induction_ran"))
        recent = [l for l in tm.ledger if l.get("global_step") == step and "verdict" in l]
        if ok:
            for it, led in zip(chunk, recent):
                if led["verdict"] in ("SAME", "NEW_L2", "NEW_L1"):
                    t = str(led.get("target", ""))
                    label_map[it["nlabel"]] = {"l1": t.split(".")[0],
                                               "l2": (t if "." in t else None)}
                else:
                    label_map.setdefault(it["nlabel"], None)
            n_new = (len(tm.raw["l1"]) - before[0]) + \
                (sum(len(g.get("l2") or []) for g in tm.raw["l1"]) - before[1])
            growth.append(n_new)
        else:
            pending_labels = chunk_labels + pending_labels   # retry later, do NOT count
        print(f"[grow] chunk {step}: labels={len(chunk)} ok={ok} "
              f"new={growth[-1] if ok else '-'} l1={len(tm.raw['l1'])} "
              f"l2={sum(len(g.get('l2') or []) for g in tm.raw['l1'])}")
        if len(growth) >= 2 and sum(growth[-2:]) <= 1 and seen >= 200:
            frozen = True
            print(f"[grow] FROZEN after chunk {step} (labels seen={seen})")
    if not frozen:
        print(f"[grow] max chunks reached; freezing with growth history {growth[-5:]}")

    # ---------------- Phase B: parallel assign of remaining labels -----------------
    tb = table_block(tm.raw)
    valid_ids = {g["id"] for g in tm.raw["l1"]}
    valid_l2 = {l2["id"]: g["id"] for g in tm.raw["l1"] for l2 in (g.get("l2") or [])}
    todo = [nl for nl in uniq if nl not in label_map]
    print(f"[assign] labels to classify against frozen table: {len(todo)}")

    def classify(chunk_labels):
        payload = []
        for i, nl in enumerate(chunk_labels):
            rep = max(by_label[nl], key=lambda it: len(it.get("mechanism", "")))
            payload.append({"index": i, "label": rep["label"][:120],
                            "mechanism": rep["mechanism"][:240],
                            "quote": rep["quote"][:160]})
        msgs = [{"role": "system", "content": ASSIGN_SYSTEM},
                {"role": "user", "content": "## Frozen error table\n" + tb
                 + "\n\n## Observations\n" + json.dumps(payload, ensure_ascii=False)
                 + "\n\nNow output the JSON."}]
        raw = reviewer.chat(msgs, tag=f"assign:{chunk_labels[0]}")
        obj = extract_json_object(raw)
        if obj is None or "classifications" not in (obj or {}):
            raw2 = reviewer.chat(msgs + [
                {"role": "assistant", "content": (raw or "")[-1500:]},
                {"role": "user", "content": "Not valid JSON. Output ONLY the complete "
                 "JSON object with a 'classifications' list covering every index."}],
                tag=f"assign-retry:{chunk_labels[0]}")
            obj = extract_json_object(raw2)
        verdicts = {}
        for v in (obj or {}).get("classifications", []) or []:
            if not isinstance(v, dict):
                continue
            idx = v.get("index")
            verdict = str(v.get("verdict", "OFF")).strip()
            if isinstance(idx, int) and 0 <= idx < len(chunk_labels):
                verdicts[idx] = verdict
        result = {}
        for i, nl in enumerate(chunk_labels):
            verdict = verdicts.get(i, "OFF")
            if verdict.upper().startswith("SAME:"):
                t = verdict[5:].strip()
                if t in valid_l2:
                    result[nl] = {"l1": valid_l2[t], "l2": t}
                    continue
                if t in valid_ids:
                    result[nl] = {"l1": t, "l2": None}
                    continue
            result[nl] = None
        return result

    chunks = [todo[i:i + a.assign_chunk] for i in range(0, len(todo), a.assign_chunk)]
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(classify, ch): ch for ch in chunks}
        for fut in as_completed(futs):
            try:
                label_map.update(fut.result())
            except Exception as exc:            # noqa: BLE001
                for nl in futs[fut]:
                    label_map.setdefault(nl, None)
                print(f"[assign] chunk failed -> OFF: {type(exc).__name__}: {str(exc)[:100]}")
            done += 1
            if done % 20 == 0:
                print(f"[assign] {done}/{len(chunks)} chunks, cost ${meter.total_cost():.2f}")

    # ---------------- propagate to items, bump counts, prune, write ---------------
    assignments = {}
    counts: Counter = Counter()
    n_off = 0
    for it in items:
        asg = label_map.get(it["nlabel"])
        if asg:
            assignments[(it["traj_uid"], it["group_id"])] = asg
            counts[asg["l2"] or asg["l1"]] += 1
        else:
            n_off += 1
    for g in tm.raw["l1"]:
        for l2 in g.get("l2") or []:
            l2["count"] = int(counts.get(l2["id"], 0))
            if l2["count"] < a.min_count_for_v1:
                l2["status"] = "pruned_rare"
    pruned = {l2["id"] for g in tm.raw["l1"] for l2 in (g.get("l2") or [])
              if l2.get("status") == "pruned_rare"}
    # demote assignments to pruned L2s to their L1
    for k, asg in assignments.items():
        if asg["l2"] in pruned:
            assignments[k] = {"l1": asg["l1"], "l2": None}
    tm.raw["version"] = tm.version + 1
    table_path = out / "error_table_v1.json"
    table_path.write_text(json.dumps(tm.raw, ensure_ascii=False, indent=1))
    n_l2_active = sum(1 for g in tm.raw["l1"] for l2 in (g.get("l2") or [])
                      if l2.get("status") != "pruned_rare")
    print(f"[table] wrote {table_path}: {len(tm.raw['l1'])} L1, {n_l2_active} active L2 "
          f"({len(pruned)} pruned); assigned={len(items) - n_off}/{len(items)} "
          f"off_table={n_off} ({n_off / max(1, len(items)):.1%})")
    l1_counts = Counter(asg["l1"] for asg in assignments.values())
    print("[table] items per L1:", dict(l1_counts.most_common()))

    # ---- diagnoses.jsonl (unchanged format) ----
    diag_path = out / "diagnoses.jsonl"
    diag_path.unlink(missing_ok=True)
    with open(diag_path, "a") as f:
        for c in cards:
            errors, off = [], []
            for e in c["errors"]:
                asg = assignments.get((c["traj_uid"], e.get("group_id")))
                entry = {"step": (e["steps"][0] if e.get("steps") else None),
                         "quote": e.get("quote", ""),
                         "severity_hint": e.get("severity_hint", "mid")}
                if asg:
                    errors.append({"l1": asg["l1"], "l2": asg["l2"], **entry})
                else:
                    off.append({"label": "; ".join(str(v) for v in
                                                   e["labels_by_analyst"].values()),
                                **entry})
            errors = errors[:5]
            dom = None
            if c.get("dominant") and errors:
                gid = c["dominant"].get("mechanism_group")
                asg = assignments.get((c["traj_uid"], gid))
                if asg:
                    dom = {"l1": asg["l1"], "step": c["dominant"].get("step")}
            f.write(json.dumps({
                "traj_uid": c["traj_uid"], "ckpt_tag": c.get("ckpt_tag"),
                "outcome": c["outcome"],
                "diag": {"outcome_seen": "success" if c["outcome"] else "failure",
                         "errors": errors, "dominant": dom, "off_table": off}},
                ensure_ascii=False) + "\n")
    print(f"[table] wrote {diag_path}; total cost ${meter.total_cost():.2f}")


if __name__ == "__main__":
    main()
