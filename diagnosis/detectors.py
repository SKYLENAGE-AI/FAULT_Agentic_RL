# Rule detectors computed from the action log (used as allocation weights, Table 3).
from __future__ import annotations

import re
from typing import Dict

ALF_FAIL_RE = re.compile(r"nothing happens", re.I)
# Execution-error marker for code-execution environments (not used by the paper benchmarks)
APP_FAIL_RE = re.compile(r"(traceback|error|exception)", re.I)

THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def norm_action(a: str) -> str:
    return re.sub(r"\s+", " ", str(a)).strip().lower()


def is_failure_feedback(env: str, obs_after: str, obs_before: str = "") -> bool:
    """Did the environment reject the action?

    WebShop needs its own branch and cannot use a regex at all. web_agent_text_env.step
    documents "If action not valid, perform nothing" -- an unavailable click is a silent
    no-op that leaves the page byte-identical and emits no marker (the 'Invalid action'
    print in web_agent_site_env.py belongs to the *browser* env and never reaches a text
    observation). So the signal is the unchanged observation. Falling through to
    APP_FAIL_RE here would be actively wrong: it matches the bare word "error", which
    appears in ordinary WebShop product titles and reviews.
    """
    if env == "webshop":
        return bool(obs_before) and obs_after.strip() == obs_before.strip()
    if env == "search_qa":
        # The observation after a search is the retrieved Wikipedia passages, which
        # routinely contain the words "error"/"exception" -- falling through to
        # APP_FAIL_RE would false-positive on ordinary QA content. The only genuine
        # env-side failure is a retriever error, which the search tool emits verbatim
        # (the search tool's own error strings); action-format validity is carried
        # separately as steps[].is_valid.
        o = obs_after or ""
        return ("Search error:" in o) or ("Search request failed or timed out after retries." in o)
    return bool((ALF_FAIL_RE if env == "alfworld" else APP_FAIL_RE).search(obs_after or ""))


def detect_verbatim_retry(steps, env: str, require_prev_failure: bool) -> int:
    for k in range(1, len(steps)):
        if norm_action(steps[k].action) and norm_action(steps[k].action) == norm_action(steps[k - 1].action):
            # steps[].env_invalid is the same predicate, already computed where BOTH
            # observations were in scope. Recomputing from obs_after alone silently
            # loses WebShop, whose rejection signal is obs_after == obs_before.
            if not require_prev_failure or steps[k - 1].env_invalid:
                return 1
    return 0


def detect_invalid_action(steps, sources) -> int:
    for s in steps:
        if "format" in sources and not s.is_valid:
            return 1
        if "env" in sources and s.env_invalid:
            return 1
    return 0


def detect_ping_pong(steps, periods=(2, 3), min_repeats=2, ignore=("look", "inventory")) -> int:
    acts = [norm_action(s.action) for s in steps if norm_action(s.action) not in ignore]
    for p in periods:
        for start in range(0, len(acts) - p * (min_repeats + 1) + 1):
            pat = acts[start:start + p]
            if len(set(pat)) < p:
                continue  # A,A is a retry, not a cycle
            if all(acts[start + r * p: start + (r + 1) * p] == pat for r in range(min_repeats + 1)):
                return 1
    return 0


def detect_timeout_no_commit(ep, max_steps_effective: int) -> int:
    if ep.outcome:
        return 0
    if ep.length < max_steps_effective:
        return 0
    if ep.env == "appworld" and any("complete_task" in s.action for s in ep.steps):
        return 0
    return 1


def run_detectors(ep, cfg) -> Dict[str, int]:
    """cfg needs: retry_requires_prev_failure, invalid_action_sources,
    cycle_periods, min_cycle_repeats (attribute or mapping access).
    These trajectory-level flags feed S_prog (weight 0 in the paper configurations).
    Step-localizing variants (rule-detector allocation weights of Table 3) live in
    diagnosis/step_attrib.py and are only used when penalty.mode=potential."""
    g = _g
    return {
        "verbatim_retry": detect_verbatim_retry(ep.steps, ep.env, bool(g(cfg, "retry_requires_prev_failure", True))),
        "invalid_action": detect_invalid_action(ep.steps, list(g(cfg, "invalid_action_sources", ["format", "env"]))),
        "ping_pong_loop": detect_ping_pong(ep.steps, tuple(g(cfg, "cycle_periods", (2, 3))),
                                           int(g(cfg, "min_cycle_repeats", 2))),
        "timeout_no_commit": detect_timeout_no_commit(ep, ep.max_steps),
    }


# monitoring-only signals (never enter S): whitewash watch = S falls while text shrinks
def think_ratio(response: str) -> float:
    m = THINK_RE.search(response or "")
    return (len(m.group(1)) / max(1, len(response))) if m else 0.0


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
