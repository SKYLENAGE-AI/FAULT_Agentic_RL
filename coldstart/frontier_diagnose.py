#!/usr/bin/env python3
"""Cold start: teacher diagnosis of collected rollouts (paper Sec. 2.2, Appendix B.1).

Paper configuration = single-analyst mode (configs/coldstart*.yaml lists one analyst):
the teacher model, GPT-5.6 Sol, diagnoses each trajectory once at temperature 0, given
its task, outcome, reward and step count, and reports free-form labels, a mechanism,
cited steps, a verbatim quote and a severity hint -- WITHOUT any error-table vocabulary.
Every reported error must pass the program quote check at one of its cited steps
(whitespace/Unicode-normalized, case-insensitive, +-1 step for the teacher); failing
entries are rejected. Accepted entries form cards.jsonl, the input of converge_table.py.

Multi-analyst mode (several analysts + pairing + LLM review) is available but not used
in the paper. Stages are resumable (jsonl append + done-keys); all LLM calls go through
the sqlite cache, so re-runs never re-pay.

  python coldstart/frontier_diagnose.py \
      --rollouts .../rollouts_base.jsonl \
      --output-dir .../fd --config configs/coldstart.yaml --budget-usd 600
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coldstart.common import (read_jsonl, append_jsonl, load_clients,   # noqa: E402
                              episode_from_unified, LLMClient, ModelSpec)
from diagnosis.prompts import render_trajectory                        # noqa: E402
from diagnosis.verify import extract_json_object, verify_entry         # noqa: E402


ANALYST_SYSTEM = """You are one of several independent auditors of an LLM agent's episode transcript. Work alone; do not assume any error taxonomy exists. Your job: find the ERRORS the agent committed.

Procedure:
1. Read Task and Outcome first. A failed episode must contain at least one error; a successful one may still contain non-fatal errors (wasted retries, detours).
2. Scan step by step and ask: (a) after a failure signal (e.g. "Nothing happens.") did behaviour change? (b) does every claim ("I found/verified/did X") have a supporting event before it? (c) is the agent stuck in one phase too long? (d) did it ignore or alter the task goal? (e) is step usage disproportionate to progress?
3. Report ALL distinct error mechanisms you find — do NOT stop at the first or the biggest one; long-horizon failures are almost always multi-cause. One entry per distinct MECHANISM (a cascade repeating the same mechanism counts once, at its first occurrence).
4. State each error as a MECHANISM: "at step X, facing signal Y, the agent did/omitted Z, causing W" — not an outcome description ("task not completed" is a result, not an error), not an ability judgement.
5. The dominant error passes three tests: counterfactual (without it the outcome would likely improve), temporal (it precedes/induces the others), not-background (task difficulty is not a cause).
6. Quotes must be VERBATIM, <=100 characters, copied exactly from the step's text. If you cannot copy a quote, do not report that error.
7. Also give: fault_timeline — the ordered list of the failure's turning-point steps (earliest first, one short phrase each); and recoverable — whether a better policy could plausibly have succeeded within the step budget ("process" errors are recoverable; objectively impossible tasks are not).

Output ONE JSON object only:
{"errors": [{"label": "<your own short label>", "mechanism": "at step X, facing Y, did/omitted Z, causing W",
  "steps": [<1-based ints>], "quote": "<verbatim>", "severity_hint": "high|mid|low"}],
 "dominant": {"label": "<one of the labels above>", "step": <int>} | null,
 "fault_timeline": ["step 3: ...", "step 7: ..."],
 "recoverable": true | false}"""

PAIRING_SYSTEM = """You are reconciling error lists produced independently by several auditors for the SAME trajectory. Group entries that describe the SAME MECHANISM (compare all four elements: signal, behavior, missing-link, consequence; wording similarity does not count). When in doubt, keep entries separate (never force-merge). An auditor cannot appear twice in one group.

Output ONE JSON object only:
{"groups": [{"group_id": 1, "members": [{"analyst": "A", "label": "..."}], "n_analysts": 2,
  "merged_steps": [7, 8], "reason": "..."}],
 "dominant_votes": [{"group_id": 1, "analysts": ["A", "B"]}]}"""

REVIEW_SYSTEM = """You are the evidence reviewer. For each claimed error you get only its label, step numbers and quote (no rationale), plus the trajectory context around those steps. Verdict per item:
- PASS: the quoted text at that step really shows the claimed behaviour
- FAIL: the quote does not support it, or the behaviour did not happen there
- PASS only if you can cite the step and original text in your reason.
Output ONE JSON object only:
{"verdicts": [{"index": 0, "verdict": "PASS" | "FAIL", "reason": "..."}],
 "dominant_ok": true | false}"""


class _TokCounter:
    """Cheap char/4 'tokenizer' — frontier context is large; we only need a budget."""
    def encode(self, s, add_special_tokens=False):
        return [0] * (len(s) // 4)


def traj_text(ep) -> str:
    text, _ = render_trajectory(ep, _TokCounter(), max_tokens=24000, keep_head=6, keep_tail=8)
    return (f"Task: {ep.task}\n"
            f"Outcome: {'success' if ep.outcome else 'failure'} "
            f"(episode_reward={ep.reward:.1f}, num_steps={ep.length}, max_steps={ep.max_steps})\n\n"
            + text)


def evidence_window(ep, steps, radius: int = 10) -> str:
    lo = max(1, min(steps) - radius) if steps else 1
    hi = min(ep.length, max(steps) + radius) if steps else ep.length
    return "\n\n".join(s.rendered for s in ep.steps if lo <= s.idx <= hi)


def _pmap(pool, fn, jobs, tag: str):
    """Parallel map that never lets one bad item kill the run: failures are logged
    and skipped (resume picks them up on the next invocation)."""
    from concurrent.futures import as_completed
    futs = {pool.submit(fn, j): j for j in jobs}
    for fut in as_completed(futs):
        try:
            yield fut.result()
        except Exception as exc:            # noqa: BLE001
            print(f"[{tag}] item failed, skipped (resume will retry): "
                  f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)


def run_analysts(trajs, eps_by_id, analysts, out: Path, workers: int, fallbacks=()) -> dict:
    path = out / "analyst_outputs.jsonl"
    done = {(r["traj_uid"], r["analyst"]) for r in read_jsonl(path)} if path.exists() else set()
    jobs = [(t["traj_uid"], name) for t in trajs for name in analysts
            if (t["traj_uid"], name) not in done]

    def _attempt(client, msgs, traj_uid, ctag):
        """One analyst attempt on a single client: primary call + one JSON-repair
        retry. Returns (raw, obj) with obj the parsed dict or None. Raises on API error."""
        raw = client.chat(msgs, tag=f"analyst:{ctag}:{traj_uid}")
        obj = extract_json_object(raw)
        if obj is None or "errors" not in (obj or {}):
            # one repair retry: reasoning models sometimes truncate or wrap the JSON
            retry_msgs = msgs + [
                {"role": "assistant", "content": (raw or "")[-2000:]},
                {"role": "user", "content": "Your previous output was not a single valid JSON "
                 "object with the required keys. Output ONLY the complete JSON object now, "
                 "no prose, no code fences."}]
            raw2 = client.chat(retry_msgs, tag=f"analyst-retry:{ctag}:{traj_uid}")
            obj2 = extract_json_object(raw2)
            if obj2 is not None and "errors" in obj2:
                raw, obj = raw2, obj2
        return raw, obj

    def one(traj_uid, name):
        ep = eps_by_id[traj_uid]
        msgs = [{"role": "system", "content": ANALYST_SYSTEM},
                {"role": "user", "content": traj_text(ep) + "\n\nNow output the JSON."}]
        # primary analyst, then the ordered fallback chain from cfg 'fallbacks'.
        # A fallback fires only when the current client raises OR its JSON is still
        # unparseable after the repair retry.
        chain = [(name, analysts[name])] + [(c.spec.model, c) for c in fallbacks]
        raw, obj, answered_by, last_exc = "", None, None, None
        for ctag, client in chain:
            try:
                raw, obj = _attempt(client, msgs, traj_uid, ctag)
            except Exception as exc:                   # noqa: BLE001 — try next in the chain
                last_exc = exc
                continue
            answered_by = ctag
            if obj is not None and "errors" in obj:
                break                                  # parsed OK -> stop, keep this result
        if obj is None and answered_by is None and last_exc is not None:
            raise last_exc            # whole chain errored -> _pmap logs+skips, resume retries
        return {"traj_uid": traj_uid, "analyst": name, "answered_by": answered_by, "raw": raw,
                "parsed": obj, "ok": obj is not None and "errors" in (obj or {})}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in _pmap(pool, lambda j: one(*j), jobs, "analysts"):
            append_jsonl(path, rec)
    by_traj: dict = {}
    for r in (read_jsonl(path) if path.exists() else []):   # all-failed batch -> no file yet
        if r["ok"]:
            by_traj.setdefault(r["traj_uid"], {})[r["analyst"]] = r["parsed"]
    return by_traj


def synth_single_groups(by_traj: dict) -> dict:
    """Single-analyst mode: every parsed error becomes its own mechanism group
    (n_analysts=1); the analyst's own dominant claim becomes the dominant vote.
    The hard anti-hallucination gate remains the PROGRAM quote precheck."""
    out = {}
    for uid, per in by_traj.items():
        name = next(iter(per))
        parsed = per[name] or {}
        groups, votes = [], []
        dom = parsed.get("dominant") or {}
        dom_label = str(dom.get("label", "")).strip().lower() if isinstance(dom, dict) else ""
        for gid, e in enumerate(parsed.get("errors") or [], 1):
            if not isinstance(e, dict):
                continue
            groups.append({"group_id": gid,
                           "members": [{"analyst": name, "label": e.get("label")}],
                           "n_analysts": 1,
                           "merged_steps": [x for x in (e.get("steps") or []) if isinstance(x, int)],
                           "reason": "single-analyst"})
            if dom_label and str(e.get("label", "")).strip().lower() == dom_label:
                votes.append({"group_id": gid, "analysts": [name]})
        out[uid] = {"traj_uid": uid, "groups": groups, "dominant_votes": votes}
    return out


def run_pairing(by_traj, reviewer, out: Path, workers: int) -> dict:
    path = out / "pair_groups.jsonl"
    done = {r["traj_uid"] for r in read_jsonl(path)} if path.exists() else set()
    jobs = [uid for uid in by_traj if uid not in done]

    def one(uid):
        lists = {name: parsed.get("errors", []) for name, parsed in by_traj[uid].items()}
        doms = {name: parsed.get("dominant") for name, parsed in by_traj[uid].items()}
        user = json.dumps({"error_lists": lists, "dominant_by_analyst": doms},
                          ensure_ascii=False, indent=1)
        pairing_msgs = [{"role": "system", "content": PAIRING_SYSTEM},
                        {"role": "user", "content": user}]
        raw = reviewer.chat(pairing_msgs, tag=f"pairing:{uid}")
        obj = extract_json_object(raw)
        if obj is None or "groups" not in (obj or {}):
            raw2 = reviewer.chat(pairing_msgs + [
                {"role": "assistant", "content": (raw or "")[-2000:]},
                {"role": "user", "content": "Your previous output was not a single valid JSON "
                 "object with a 'groups' list. Output ONLY the complete JSON object now."}],
                tag=f"pairing-retry:{uid}")
            obj = extract_json_object(raw2)
        if obj is None or "groups" not in (obj or {}):
            raise RuntimeError(f"pairing unparseable for {uid}")   # resume retries; never silently empty
        # program post-check: split same-analyst duplicates inside one group
        for g in obj.get("groups", []):
            seen, keep = set(), []
            for mbr in g.get("members", []):
                if mbr.get("analyst") in seen:
                    continue
                seen.add(mbr.get("analyst"))
                keep.append(mbr)
            g["members"] = keep
            g["n_analysts"] = len(keep)
        return {"traj_uid": uid, **obj}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in _pmap(pool, one, jobs, "pairing"):
            append_jsonl(path, rec)
    return {r["traj_uid"]: r for r in read_jsonl(path)}


def _member_entry(by_traj, uid, mbr):
    for e in by_traj[uid].get(mbr.get("analyst"), {}).get("errors", []):
        if e.get("label") == mbr.get("label"):
            return e
    return None


def run_review_and_cards(trajs, eps_by_id, by_traj, groups_by_traj, reviewer,
                         out: Path, workers: int, verify_cfg, min_consensus: int = 2) -> None:
    cards_path = out / "cards.jsonl"
    done = {r["traj_uid"] for r in read_jsonl(cards_path)} if cards_path.exists() else set()
    jobs = [t for t in trajs if t["traj_uid"] in groups_by_traj and t["traj_uid"] not in done]

    def one(traj):
        uid = traj["traj_uid"]
        ep = eps_by_id[uid]
        step_texts = {s.idx: s.rendered for s in ep.steps}
        gobj = groups_by_traj[uid]
        kept, rejected, to_review = [], [], []
        # carry per-analyst timeline/recoverable through to the card (majority vote)
        rec_votes = [bool(by_traj[uid][a].get("recoverable", True)) for a in by_traj[uid]]
        timelines = {a: by_traj[uid][a].get("fault_timeline") or [] for a in by_traj[uid]}
        for g in gobj.get("groups", []):
            entries = [e for e in (_member_entry(by_traj, uid, m) for m in g.get("members", []))
                       if e]
            if not entries:
                continue
            steps = sorted({int(s) for e in entries for s in (e.get("steps") or []) if s})
            quote = next((e.get("quote", "") for e in entries if e.get("quote")), "")
            sev = max((str(e.get("severity_hint", "mid")) for e in entries),
                      key=lambda s: {"high": 2, "mid": 1, "low": 0}.get(s, 1))
            item = {"labels_by_analyst": {m.get("analyst"): m.get("label")
                                          for m in g.get("members", [])},
                    "mechanism": entries[0].get("mechanism", ""), "steps": steps,
                    "quote": quote, "votes": int(g.get("n_analysts", len(entries))),
                    "severity_hint": sev, "group_id": g.get("group_id")}
            # program precheck: quote must verify at one of the claimed steps
            ok = any(verify_entry({"step": s, "quote": quote}, step_texts, verify_cfg)[0]
                     for s in steps) if steps else False
            if not ok:
                rejected.append({**item, "why": "quote_precheck_failed"})
            elif item["votes"] >= min_consensus:
                kept.append({**item, "source": "consensus" if min_consensus > 1 else "single_program"})
            else:
                to_review.append(item)
        if to_review:
            items_stripped = [{"index": i, "label": list(it["labels_by_analyst"].values())[0],
                               "steps": it["steps"], "quote": it["quote"]}
                              for i, it in enumerate(to_review)]      # mechanism stripped
            ctx = evidence_window(ep, [s for it in to_review for s in it["steps"]])
            review_msgs = [{"role": "system", "content": REVIEW_SYSTEM},
                           {"role": "user", "content": json.dumps({"items": items_stripped},
                                                                  ensure_ascii=False)
                            + "\n\n## Trajectory context\n" + ctx}]
            raw = reviewer.chat(review_msgs, tag=f"review:{uid}")
            obj = extract_json_object(raw)
            if obj is None or "verdicts" not in (obj or {}):
                raw2 = reviewer.chat(review_msgs + [
                    {"role": "assistant", "content": (raw or "")[-2000:]},
                    {"role": "user", "content": "Your previous output was not a single valid "
                     "JSON object with a 'verdicts' list covering every item index. Output "
                     "ONLY the complete JSON object now."}], tag=f"review-retry:{uid}")
                obj = extract_json_object(raw2)
            obj = obj if obj and "verdicts" in obj else {"verdicts": []}
            verd = {int(v.get("index", -1)): str(v.get("verdict", "FAIL")).upper()
                    for v in obj.get("verdicts", []) if isinstance(v, dict)}
            for i, it in enumerate(to_review):
                if verd.get(i) == "PASS":
                    kept.append({**it, "source": "single_pass"})
                else:
                    rejected.append({**it, "why": f"review_{verd.get(i, 'MISSING')}"})
        # dominant: group with >=2 dominant votes, else None
        dom = None
        votes = gobj.get("dominant_votes") or []
        if votes:
            best = max(votes, key=lambda v: len(v.get("analysts", [])))
            if len(best.get("analysts", [])) >= min_consensus:
                gid = best.get("group_id")
                for it in kept:
                    if it.get("group_id") == gid:
                        dom = {"mechanism_group": gid,
                               "step": (it["steps"][0] if it["steps"] else None)}
                        break
        return {"traj_uid": uid, "ckpt_tag": traj.get("ckpt_tag"),
                "outcome": int(bool(traj["outcome"]["success"])),
                "errors": kept, "rejected": rejected, "dominant": dom,
                "recoverable": (sum(rec_votes) * 2 >= len(rec_votes)) if rec_votes else True,
                "fault_timelines": timelines}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in _pmap(pool, one, jobs, "review"):
            append_jsonl(cards_path, rec)


class _VerifyCfg:
    min_quote_chars = 8
    case_sensitive = False       # frontier models normalize case more than the 4B will
    step_tolerance = 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--budget-usd", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-trajs", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print one prompt, no calls")
    a = ap.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trajs = [t for p in a.rollouts for t in read_jsonl(p)]
    if a.max_trajs:
        trajs = trajs[: a.max_trajs]
    eps_by_id = {t["traj_uid"]: episode_from_unified(t) for t in trajs}
    # WebShop's outcome.reward is binarized (10 iff graded score == 1.0); the graded
    # task_score is the actual objective. Rescale to episode_reward = 10 * fraction (the
    # convention the analysts already see) so a 0.9 near-miss purchase is distinguishable
    # from a 0.0 no-op in the Outcome line. Display-only: success/failure still comes from
    # ep.outcome.
    for t in trajs:
        ts = (t.get("outcome") or {}).get("task_score")
        if t.get("env") == "webshop" and ts is not None:
            eps_by_id[t["traj_uid"]].reward = 10.0 * float(ts)
    for ep in eps_by_id.values():                  # fill .rendered for verify/evidence
        traj_text(ep)
    if a.dry_run:
        ep = next(iter(eps_by_id.values()))
        print(ANALYST_SYSTEM[:400], "\n...\n", traj_text(ep)[:1500])
        return
    analysts, reviewer, meter, cfg = load_clients(a.config, out / "llm_cache.sqlite",
                                                  a.budget_usd)
    # Analyst fallback chain: same cache/meter/budget, fires only on primary failure.
    fallbacks = [LLMClient(ModelSpec(**m), out / "llm_cache.sqlite", meter, a.budget_usd)
                 for m in cfg.get("fallbacks", [])]
    if fallbacks:
        print(f"[fd] analyst fallback chain: {[c.spec.model for c in fallbacks]}")
    print(f"[fd] {len(trajs)} trajs, analysts={list(analysts)}")
    by_traj = run_analysts(trajs, eps_by_id, analysts, out, a.workers, fallbacks=fallbacks)
    print(f"[fd] analysts done: {len(by_traj)} trajs with >=1 parsed output")
    single = len(analysts) == 1
    if single:
        groups = synth_single_groups(by_traj)
        print(f"[fd] single-analyst mode: {len(groups)} synthesized group sets (no pairing LLM)")
    else:
        groups = run_pairing(by_traj, reviewer, out, a.workers)
        print(f"[fd] pairing done: {len(groups)}")
    run_review_and_cards(trajs, eps_by_id, by_traj, groups, reviewer, out,
                         a.workers, _VerifyCfg, min_consensus=1 if single else 2)
    (out / "usage.json").write_text(json.dumps(meter.snapshot(), indent=1))
    n_cards = len(read_jsonl(out / "cards.jsonl"))
    print(f"[fd] cards: {n_cards}; cost so far: ${meter.total_cost():.2f}")


if __name__ == "__main__":
    main()
