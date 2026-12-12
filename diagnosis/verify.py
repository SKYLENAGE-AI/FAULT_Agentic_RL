# Robust JSON extraction, schema normalization, entry verification (step exists +
# verbatim quote), and multi-sample voting.
from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

_WS = re.compile(r"\s+")


def norm_text(s: str, case_sensitive: bool = True) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    s = _WS.sub(" ", s).strip()
    return s if case_sensitive else s.lower()


def extract_json_object(text: str) -> Optional[dict]:
    """Fenced ```json blocks first, then raw_decode from every '{' with
    trailing-comma repair. Prefers the first dict containing key 'errors'."""
    if not text:
        return None
    cands = [b.strip() for b in re.findall(r"```(?:json|JSON)?\s*(.*?)```", text, flags=re.DOTALL) if b.strip()]
    cands.append(text.strip())
    dec = json.JSONDecoder(strict=False)
    objs: List[dict] = []
    for c in cands:
        for variant in (c, re.sub(r",\s*([}\]])", r"\1", c)):
            i = variant.find("{")
            while i != -1:
                try:
                    obj, end = dec.raw_decode(variant, i)
                    if isinstance(obj, dict):
                        objs.append(obj)
                    i = variant.find("{", max(end, i + 1))
                except json.JSONDecodeError:
                    i = variant.find("{", i + 1)
        if objs:
            break
    for o in objs:
        if "errors" in o:
            return o
    return objs[0] if objs else None


def _to_int(v) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    m = re.search(r"-?\d+", str(v or ""))
    return int(m.group()) if m else None


def normalize_diag(obj: dict, table, max_errors: int) -> dict:
    """Coerce to canonical schema. Unknown l1/l2 names go to 'unknown_id'
    (counted separately from off_table)."""
    out = {"outcome_seen": str(obj.get("outcome_seen", "")).strip().lower(),
           "errors": [], "off_table": [], "unknown_id": [], "dominant": None}
    _errs = obj.get("errors")
    if not isinstance(_errs, list):        # container-level guard: a dict here made
        _errs = []                          # [:max_errors] raise KeyError(slice) and
    _off = obj.get("off_table")             # abort the WHOLE step's diagnosis
    if not isinstance(_off, list):
        _off = []
    for e in _errs[: max_errors]:
        if not isinstance(e, dict):
            continue
        l1 = table.resolve_l1(e.get("l1"))
        l2pair = table.resolve_l2(e.get("l2"))
        if l1 is None and l2pair is not None:
            l1 = l2pair[0]
        raw_l2 = e.get("l2")
        entry = {"l1": l1, "l2": (l2pair[1] if l2pair else ("" if raw_l2 is None else str(raw_l2).strip())),
                 "step": _to_int(e.get("step")), "quote": str(e.get("quote", "")),
                 "severity_hint": str(e.get("severity_hint", "")),
                 "raw_l1": str(e.get("l1", "")), "raw_l2": str(e.get("l2", ""))}
        (out["errors"] if l1 is not None else out["unknown_id"]).append(entry)
    for e in _off:
        if isinstance(e, dict):
            out["off_table"].append({"label": str(e.get("label", "")), "step": _to_int(e.get("step")),
                                     "quote": str(e.get("quote", "")),
                                     "mechanism": str(e.get("mechanism", ""))})
        elif e:
            out["off_table"].append({"label": str(e), "step": None, "quote": "", "mechanism": ""})
    d = obj.get("dominant")
    if isinstance(d, dict):
        dl1 = table.resolve_l1(d.get("l1"))
        if dl1 is not None:
            out["dominant"] = {"l1": dl1, "step": _to_int(d.get("step"))}
    return out


def verify_entry(entry: dict, step_texts: Dict[int, str], cfg) -> Tuple[bool, str]:
    """Program pre-check: step exists + whitespace-normalized quote is a substring
    of that step's rendered block (truncation ok, rewriting not)."""
    step = entry.get("step")
    if step is None or step not in step_texts:
        return False, "step_missing"
    case = bool(_g(cfg, "case_sensitive", True))
    q = norm_text(entry.get("quote", ""), case).strip(" .…\"'`")
    if len(q) < int(_g(cfg, "min_quote_chars", 8)):
        return False, "quote_too_short"
    tol = int(_g(cfg, "step_tolerance", 0))
    for k in range(step - tol, step + tol + 1):
        if k in step_texts and q in norm_text(step_texts[k], case):
            return True, ("ok" if k == step else "ok_tol")
    for k, t in step_texts.items():
        if q in norm_text(t, case):
            return False, "step_drift"     # quote exists but at a different step
    return False, "quote_not_found"


def verify_diag(diag: dict, step_texts: Dict[int, str], cfg) -> dict:
    """Adds diag['verified'] / diag['rejected'] (with reason). off_table entries are
    verified too; only verified ones count toward the off-table rate."""
    diag["verified"], diag["rejected"] = [], []
    for e in diag["errors"]:
        ok, why = verify_entry(e, step_texts, cfg)
        (diag["verified"] if ok else diag["rejected"]).append({**e, "verify": why})
    diag["off_table_verified"] = [e for e in diag["off_table"] if verify_entry(e, step_texts, cfg)[0]]
    return diag


def votes_needed(n_samples: int, vote_ratio: float, min_votes: Optional[int] = None) -> int:
    """min_votes wins when configured; otherwise ceil(ratio*n) with a slop guard so
    0.667*3 means 2-of-3 (not 3-of-3 from float representation)."""
    if min_votes is not None:
        return max(1, int(min_votes))
    return max(1, math.ceil(vote_ratio * n_samples - 0.01))


def vote_l1(sample_diags: List[Optional[dict]], l1_ids: List[str],
            need: int) -> Tuple[Dict[str, int], int]:
    """L1 g is present iff >= need valid samples contain >= 1 VERIFIED entry with
    l1 == g. sample_diags[i] is None if JSON failed."""
    valid = [d for d in sample_diags if d is not None]
    hits = {g: sum(1 for d in valid if any(e["l1"] == g for e in d.get("verified", []))) for g in l1_ids}
    return {g: int(h >= need) for g, h in hits.items()}, len(valid)


def vote_dominant(sample_diags: List[Optional[dict]], need: int) -> Optional[dict]:
    """Dominant by plurality over (l1, step bucket of +-2); requires >= need votes."""
    votes: Dict[tuple, List[dict]] = {}
    for d in sample_diags:
        if d is None or not d.get("dominant"):
            continue
        dom = d["dominant"]
        step = dom.get("step")
        key = (dom["l1"], None if step is None else step // 3)
        votes.setdefault(key, []).append(dom)
    if not votes:
        return None
    key, doms = max(votes.items(), key=lambda kv: len(kv[1]))
    if len(doms) < need:
        return None
    steps = sorted(x["step"] for x in doms if x.get("step") is not None)
    return {"l1": key[0], "step": (steps[len(steps) // 2] if steps else None)}


def outcome_agreement(sample_diags: List[Optional[dict]], outcome: int) -> bool:
    """Majority of valid samples echo the true outcome. No valid samples -> False."""
    valid = [d for d in sample_diags if d is not None]
    if not valid:
        return False
    want = "success" if outcome else "failure"
    agree = sum(1 for d in valid if d.get("outcome_seen") == want)
    return agree * 2 >= len(valid) + (len(valid) % 2)  # strict majority (>= ceil(n/2)+ for even ties -> agree)


def _g(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    try:
        v = getattr(cfg, key)
        return default if v is None else v
    except AttributeError:
        try:
            return cfg[key]
        except Exception:
            return default
