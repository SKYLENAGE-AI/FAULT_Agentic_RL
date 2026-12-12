#!/usr/bin/env python3
"""Cold start, last step: held-out acceptance of the diagnosis-SFT model against the
teacher's diagnoses (paper App. D.5), using the RL-time protocol (n samples, >= min votes,
quote verification). Defaults reproduce the protocol behind the paper's D.5 numbers:
prompts rendered at --max-prompt-tokens 12288 and exact-step quote verification
(--step-tolerance 0).

Gates (paper App. D.5):
  precision_l1 >= 0.75   recall_l1 >= 0.50   dominant_step_pm2 >= 0.60
  off_table_abuse_rate <= 0.10
Exit code 0 iff all gates pass.

  vllm serve $EXPORT_MODEL_DIR --served-model-name diag --port 60002 --max-model-len 20480 &
  python coldstart/acceptance.py --holdout .../sft/holdout_uids.json \
      --rollouts ... --diagnoses ... --table .../error_table_v1.json \
      --base-url http://127.0.0.1:60002/v1 --model diag --tokenizer $MODEL_DIR \
      --out .../acceptance_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coldstart.common import (read_jsonl, episode_from_unified,          # noqa: E402
                              ModelSpec, LLMClient, UsageMeter)
from diagnosis.prompts import ErrorTable, build_diag_messages            # noqa: E402
from diagnosis.diagnose import flatten_messages                          # noqa: E402
from diagnosis.verify import (extract_json_object, normalize_diag,       # noqa: E402
                              verify_diag, vote_l1, votes_needed, vote_dominant)

GATES = {"precision_l1": (">=", 0.75), "recall_l1": (">=", 0.50),
         "dominant_step_pm2": (">=", 0.60), "off_table_abuse_rate": ("<=", 0.10)}


class _DiagCfg:
    max_prompt_tokens = 12288      # set from --max-prompt-tokens (paper: 12288, = the SFT prompts)
    keep_head_steps = 4
    keep_tail_steps = 6
    max_errors = 5
    verify = {"max_quote_words": 25}


class _VerifyCfg:
    min_quote_chars = 8
    case_sensitive = True          # as online verification; the teacher-side check is case-insensitive
    # Set from --step-tolerance. The paper's D.5 numbers used 0 (the quote must match the
    # cited step itself, as in online verification); 1 also accepts the neighbouring steps.
    step_tolerance = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--diagnoses", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="explicit per-sample seeds (len >= n-samples). "
                         "Default None -> 0..n_samples-1 (legacy, unchanged). "
                         "Use to avoid model-specific degenerate seeds where a "
                         "fixed seed deterministically yields an empty diagnosis.")
    ap.add_argument("--max-prompt-tokens", type=int, default=12288,
                    help="trajectory rendering budget of the prompts (paper D.5: 12288)")
    ap.add_argument("--step-tolerance", type=int, default=0,
                    help="quote verification step tolerance (paper D.5: 0)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _DiagCfg.max_prompt_tokens = int(a.max_prompt_tokens)
    _VerifyCfg.step_tolerance = int(a.step_tolerance)
    seeds = a.seeds if a.seeds is not None else list(range(a.n_samples))
    if len(seeds) < a.n_samples:
        ap.error(f"--seeds needs >= n-samples ({a.n_samples}) values, got {len(seeds)}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    table = ErrorTable(a.table)
    holdout = set(json.loads(Path(a.holdout).read_text()))
    trajs = {t["traj_uid"]: t for p in a.rollouts for t in read_jsonl(p)
             if t["traj_uid"] in holdout}
    golds = {d["traj_uid"]: d for d in read_jsonl(a.diagnoses) if d["traj_uid"] in holdout}
    uids = sorted(set(trajs) & set(golds))
    print(f"[acc] holdout with gold: {len(uids)}")

    meter = UsageMeter()
    client = LLMClient(ModelSpec(name="diag", model=a.model, base_url=a.base_url,
                                 api_key="EMPTY", rpm=100000,
                                 temperature=a.temperature,
                                 max_completion_tokens=a.max_tokens),
                       Path(a.out).with_suffix(".cache.sqlite"), meter, budget_usd=1e9)
    need = votes_needed(a.n_samples, 0.667, a.min_votes)

    def predict(uid: str):
        ep = episode_from_unified(trajs[uid])
        msgs = build_diag_messages(ep, table, _DiagCfg, tok)
        user = [{"role": "user", "content": flatten_messages(msgs)}]
        step_texts = {s.idx: s.rendered for s in ep.steps}
        diags, fails = [], 0
        for s in range(a.n_samples):
            raw = client.chat(user, tag=f"acc:{uid}:{seeds[s]}", seed=seeds[s])
            obj = extract_json_object(raw)
            if obj is None:
                fails += 1
                diags.append(None)
            else:
                diags.append(verify_diag(normalize_diag(obj, table, 5), step_texts, _VerifyCfg))
        hits, n_valid = vote_l1(diags, table.l1_ids, need)
        dom = vote_dominant(diags, need)
        off = any(d and d.get("off_table_verified") for d in diags if d)
        return uid, {"hits": hits, "dominant": dom, "off_table": off,
                     "json_fail_frac": fails / a.n_samples, "n_valid": n_valid}

    preds = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for uid, p in pool.map(predict, uids):
            preds[uid] = p

    tp = fp = fn = 0
    dom_hit = dom_hit_l1 = n_dom = 0
    abuse = n_gold_no_off = 0
    empty_on_fail = n_fail = 0
    per_l1 = {g: {"tp": 0, "fp": 0, "fn": 0} for g in table.l1_ids}
    for uid in uids:
        p, gd = preds[uid], golds[uid]["diag"]
        P = {g for g, v in p["hits"].items() if v}
        G = {e["l1"] for e in gd["errors"]}
        tp += len(P & G)
        fp += len(P - G)
        fn += len(G - P)
        for g in table.l1_ids:
            per_l1[g]["tp"] += int(g in P and g in G)
            per_l1[g]["fp"] += int(g in P and g not in G)
            per_l1[g]["fn"] += int(g not in P and g in G)
        if gd.get("dominant"):
            n_dom += 1
            pd_, gdom = p["dominant"], gd["dominant"]
            if pd_ and pd_.get("step") is not None and gdom.get("step") is not None \
                    and abs(pd_["step"] - gdom["step"]) <= 2:
                dom_hit += 1
                if pd_["l1"] == gdom["l1"]:
                    dom_hit_l1 += 1
        if not gd.get("off_table"):
            n_gold_no_off += 1
            abuse += int(p["off_table"])
        if golds[uid]["outcome"] == 0:
            n_fail += 1
            empty_on_fail += int(not P)

    rep = {"n": len(uids),
           "precision_l1": tp / max(1, tp + fp), "recall_l1": tp / max(1, tp + fn),
           "dominant_step_pm2": dom_hit / max(1, n_dom),
           "dominant_l1_and_step_pm2": dom_hit_l1 / max(1, n_dom),
           "off_table_abuse_rate": abuse / max(1, n_gold_no_off),
           "empty_errors_on_failure_rate": empty_on_fail / max(1, n_fail),
           "json_fail_rate": sum(p["json_fail_frac"] for p in preds.values()) / max(1, len(preds)),
           "per_l1": per_l1}
    gates = {}
    ok = True
    for k, (op, thr) in GATES.items():
        passed = rep[k] >= thr if op == ">=" else rep[k] <= thr
        gates[k] = {"value": rep[k], "op": op, "threshold": thr, "pass": passed}
        ok = ok and passed
    rep["gates"] = gates
    rep["all_gates_pass"] = ok
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in rep.items() if k not in ("per_l1", "gates")}, indent=1))
    print("GATES:", {k: v["pass"] for k, v in gates.items()})
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
