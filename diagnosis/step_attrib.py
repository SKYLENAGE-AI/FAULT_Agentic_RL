# Step-localization helpers for conserved step redistribution (paper Eqs. (5), (24),
# (25)), imported ONLY when algorithm.diag.penalty.mode == "potential" (the config name of
# the conserved per-step redistribution); the trajectory-level penalty mode never imports
# this module. These localize errors to 1-based active step indices by reimplementing the
# flat detector loops WITH step numbers, so the two copies cannot drift silently.
from __future__ import annotations

from typing import Dict, List

from .detectors import norm_action, _g


# ---------------- step-localizing detector variants (1-based StepRecord.idx) ----
def steps_verbatim_retry(steps, env: str, require_prev_failure: bool) -> List[int]:
    hits = []
    for k in range(1, len(steps)):
        if norm_action(steps[k].action) and \
                norm_action(steps[k].action) == norm_action(steps[k - 1].action):
            if not require_prev_failure or steps[k - 1].env_invalid:
                hits.append(int(steps[k].idx))
    return hits


def steps_invalid_action(steps, sources) -> List[int]:
    return [int(s.idx) for s in steps
            if ("format" in sources and not s.is_valid) or ("env" in sources and s.env_invalid)]


def steps_ping_pong(steps, periods=(2, 3), min_repeats=2, ignore=("look", "inventory")) -> List[int]:
    kept = [(int(s.idx), norm_action(s.action)) for s in steps
            if norm_action(s.action) not in ignore]
    acts = [a for _, a in kept]
    covered = set()
    for p in periods:
        for start in range(0, len(acts) - p * (min_repeats + 1) + 1):
            pat = acts[start:start + p]
            if len(set(pat)) < p:
                continue                      # A,A is a retry, not a cycle
            if all(acts[start + r * p: start + (r + 1) * p] == pat for r in range(min_repeats + 1)):
                for j in range(start, start + p * (min_repeats + 1)):
                    covered.add(kept[j][0])
    return sorted(covered)


def prog_step_map(ep, cfg) -> Dict[str, List[int]]:
    """Rule-detector step lists (Table 3, "rule-detector allocation weights").
    timeout_no_commit is trajectory-level by design and has NO step list."""
    g = _g
    return {
        "verbatim_retry": steps_verbatim_retry(
            ep.steps, ep.env, bool(g(cfg, "retry_requires_prev_failure", True))),
        "invalid_action": steps_invalid_action(
            ep.steps, list(g(cfg, "invalid_action_sources", ["format", "env"]))),
        "ping_pong_loop": steps_ping_pong(
            ep.steps, tuple(g(cfg, "cycle_periods", (2, 3))), int(g(cfg, "min_cycle_repeats", 2))),
        "timeout_no_commit": [],
    }


# ---------------- LLM error locations (verified entries only) ------------------
def collect_llm_steps(valid_diags, weights, score_level: str) -> List[dict]:
    out = []
    for d in valid_diags or []:
        for e in d.get("verified", []):       # verified ONLY -- step_drift lives in rejected
            st = e.get("step")
            if st is None:
                continue
            if score_level == "l2":
                key = f'{e.get("l1")}/{e.get("l2")}' if e.get("l2") else f'{e.get("l1")}/_other'
                w = weights.w.get(key, weights.w.get(f'{e.get("l1")}/_other', 0.0))
            else:
                w = weights.w.get(e.get("l1"), 0.0)
            out.append({"l1": e.get("l1"), "l2": e.get("l2"), "step": int(st), "w": float(w)})
    return out


def per_step_weight(llm_steps, prog_steps, prog_w: Dict[str, float],
                    first_error_boost: float = 1.5) -> Dict[int, float]:
    """{1-based ACTIVE step -> localization weight h_t >= 0}. Shape only -- the penalty
    layer conserves the trajectory total (delta_t = P * h_t / sum_r h_r), so scale is free.
    Repeats of (class, step) across diagnosis samples add up (a class reported at the same
    step by three diagnoses contributes 3 w_k).

    First-error boost (b_loc = first_error_boost): the EARLIEST ATTRIBUTED step -- the
    smallest step carrying any verified diagnosis entry or rule-detector hit -- is multiplied
    by b_loc. If that step's weight is 0 (e.g. its only entry is a verified error of a
    zero-priced class), the multiplication leaves it at 0 and no step is boosted."""
    wmap: Dict[int, float] = {}
    for e in llm_steps or []:
        st = int(e.get("step") or 0)
        if st >= 1:
            wmap[st] = wmap.get(st, 0.0) + max(0.0, float(e.get("w", 0.0)))
    for name, steps in (prog_steps or {}).items():
        pw = float(prog_w.get(name, 0.0))
        if pw <= 0:
            continue
        for st in steps or []:
            if int(st) >= 1:
                wmap[int(st)] = wmap.get(int(st), 0.0) + pw
    if wmap and first_error_boost and float(first_error_boost) != 1.0:
        wmap[min(wmap)] *= float(first_error_boost)
    return wmap


# ---------------- write-back (list positions are NOT step numbers) ---------------
def annotate_step_attribution(results, total_batch_list, prog_cfg, weights, prog_w,
                              score_level: str, first_error_boost: float = 1.5) -> None:
    """Second pass AFTER the engine's write-back: adds diag_step_w / diag_step_idx per
    step dict. The k_active recurrence mirrors the episode builder -- list positions are
    NOT step numbers (inactive placeholder rows exist)."""
    for r in results:
        i = r["i"]
        ep = r["ep"]
        llm_steps = collect_llm_steps(r.get("_valid_diags"), weights, score_level)
        wmap = per_step_weight(llm_steps, prog_step_map(ep, prog_cfg), prog_w,
                               first_error_boost=first_error_boost)
        k_active = 0
        for st in total_batch_list[i]:
            if not bool(st["active_masks"]):
                st["diag_step_w"] = 0.0
                st["diag_step_idx"] = 0       # 0 = row takes no step attribution
                continue
            k_active += 1
            st["diag_step_w"] = float(wmap.get(k_active, 0.0))
            st["diag_step_idx"] = int(k_active)
        assert k_active == int(ep.length), \
            f"step-index misalignment traj={ep.traj_uid}: written-back {k_active} != Episode.length {ep.length}"
        assert not wmap or max(wmap) <= k_active, \
            f"per_step_weight step out of range {max(wmap)} > {k_active} traj={ep.traj_uid}"
