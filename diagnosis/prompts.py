# Prompts, trajectory rendering and the frozen error table (read side).
# One rendering function is shared by RL-time self-diagnosis (engine), cold-start SFT
# export and acceptance, so the diagnoser always sees byte-identical prompts.
# Step numbering is 1-based EVERYWHERE (prompt, quotes, verification, SFT labels).
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

MAX_ERRORS_DEFAULT = 5

ENV_DESC = {
    "alfworld": ("household text game; actions must be one of the admissible commands; "
                 "'Nothing happens.' means the action had no effect"),
    "appworld": ("Python REPL over app APIs; the task ends only when "
                 "apis.supervisor.complete_task() is called"),
    "webshop": ("text web shop; actions are search[query] or click[button]; the episode "
                "ends at the first 'Buy Now' click (right or wrong product) or at the "
                "step limit; an action the page does not offer leaves the page unchanged"),
    "search_qa": ("open-domain QA with a Wikipedia retriever; each step is either "
                  "<search>query</search> to fetch passages (returned inside "
                  "<information>...</information>) or <answer>text</answer> to finish; the "
                  "episode ends at the first <answer> or the step limit; success = the "
                  "answer exactly matches one of the gold answers"),
}


def outcome_note(env: str, outcome: int, max_steps: int) -> str:
    if outcome:
        return "task completed"
    if env == "appworld":
        return "unit tests failed or complete_task never called"
    if env == "webshop":
        return ("purchased item did not match ALL required attributes/options/price, "
                f"or nothing was bought within {max_steps} steps")
    if env == "search_qa":
        return ("the final answer did not exactly match any gold answer, "
                f"or no answer was given within {max_steps} steps")
    return f"task not completed within {max_steps} steps"


@dataclass
class StepRecord:
    idx: int                 # 1-based
    obs_before: str
    response: str            # decoded full response text (contains <think>/<action> or <code>)
    action: str              # projected action executed by the env
    obs_after: str
    is_valid: bool           # projection format validity (is_action_valid)
    env_invalid: bool        # env-level no-effect / exec error
    reward: float = 0.0
    rendered: str = ""       # exact block shown to the diagnoser; the ONLY truth for quote verify
    elided: bool = False


@dataclass
class Episode:
    traj_uid: str
    uid: str                 # GRPO group id
    env: str                 # "alfworld" | "webshop" | "search_qa"
    task: str
    steps: List[StepRecord]
    outcome: int             # 1 success / 0 failure
    reward: float            # raw episode reward (10-point scale for ALFWorld/WebShop, {0,1} for Search-QA)
    length: int
    max_steps: int


class ErrorTable:
    """Read-only view of the frozen error table for the diagnosis engine.

    File format (JSON or YAML, produced by coldstart/converge_table.py):
      {"version": 1, "env": "alfworld",
       "l1": [{"id": "E1", "slug": "state_misjudgment", "name": "...", "definition": "...",
               "l2": [{"id": "E1.1", "slug": "ignores_feedback", "definition": "...", "typical": [...]}]},
              ...]}
    """

    def __init__(self, path: Optional[str] = None, raw: Optional[dict] = None):
        if raw is None:
            if path is None:
                raise ValueError("ErrorTable needs a path or a raw dict")
            with open(path) as f:
                text = f.read()
            try:
                raw = json.loads(text)
            except json.JSONDecodeError:
                import yaml
                raw = yaml.safe_load(text)
        self.raw = raw
        self.reload(raw)

    def reload(self, raw: dict) -> None:
        self.raw = raw
        self.version = int(raw.get("version", 1))
        self.l1_ids: List[str] = [g["id"] for g in raw["l1"]]
        # resolve() accepts ids and slugs, case-insensitive
        self._l1_index: Dict[str, str] = {}
        self._l2_index: Dict[str, tuple] = {}
        for g in raw["l1"]:
            for key in (g["id"], g.get("slug", "")):
                if key:
                    self._l1_index[str(key).strip().lower()] = g["id"]
            for l2 in g.get("l2", []) or []:
                for key in (l2["id"], l2.get("slug", "")):
                    if key:
                        self._l2_index[str(key).strip().lower()] = (g["id"], l2["id"])

    def resolve_l1(self, name: str) -> Optional[str]:
        return self._l1_index.get(str(name or "").strip().lower())

    def resolve_l2(self, name: str) -> Optional[tuple]:
        return self._l2_index.get(str(name or "").strip().lower())

    def render(self) -> str:
        """Compact English rendering for the diagnoser system prompt."""
        lines = []
        for g in self.raw["l1"]:
            head = f'{g["id"]} {g.get("slug", "")}: {g["definition"]}.'
            l2s = "; ".join(
                f'{x["id"]} {x.get("slug", "")} ({x["definition"]})'
                for x in (g.get("l2") or [])
                if x.get("status", "active") in ("active", "verified", "NEW_unverified")
            )
            lines.append(head + (f"  L2: {l2s}" if l2s else ""))
        return "\n".join(lines)


# ---------------------------------------------------------------- prompts
DIAG_SYSTEM = """You are the trajectory diagnostician for an AI agent. You will read ONE complete trajectory of the agent solving a task in {env_name}, together with the FINAL OUTCOME, and identify the ERRORS the agent made, using ONLY the error table below.

Error table (use these ids only):
{table_text}

Rules:
1. Report at most {max_errors} errors, most important first. One entry per distinct error mechanism; a cascade after the first error counts once.
2. Every entry MUST cite the step number (1-based, exactly as shown as [Step k]) and a VERBATIM quote of at most {max_quote_words} words copied character-for-character from that step's text (the agent's own text or the environment feedback shown under that step). Never paraphrase, never quote from another step.
3. Use l1/l2 ids from the table. If you see a real error that fits no row, put it in "off_table" (label, step, quote, one-line mechanism) instead of forcing an id.
4. A SUCCESSFUL trajectory can still contain errors (e.g., wasted retries). A FAILED trajectory may have no identifiable table error other than running out of steps: do NOT invent errors.
5. severity_hint is your judgement (minor|major|fatal); it does not change the outcome you were told.
6. Output ONLY one JSON object, no prose, exactly this schema:
{schema_text}"""

DIAG_SCHEMA_TEXT = """{"outcome_seen": "success" | "failure",
 "errors": [{"l1": "E1", "l2": "E1.2", "step": 7, "quote": "...", "severity_hint": "major"}],
 "dominant": {"l1": "E1", "step": 7} | null,
 "off_table": [{"label": "...", "step": 12, "quote": "...", "mechanism": "..."}]}"""

DIAG_USER = """Task: {task}
Environment: {env_desc}
FINAL OUTCOME: {outcome_word} (env reward {reward:.1f}; {outcome_note})
Trajectory: {n_steps} steps{elision_note}

{trajectory_text}

Now output the JSON."""


def render_step_block(s: StepRecord, env: str, skeleton: bool, feedback_chars: int = 200) -> str:
    if not skeleton:
        parts = [f"[Step {s.idx}]"]
        if env != "appworld" or s.idx == 1:
            parts.append(f"Observation: {s.obs_before}")
        parts.append(f"Agent: {s.response}")
        parts.append(f"Env feedback: {s.obs_after}")
        return "\n".join(parts)
    if feedback_chars <= 0:
        return f"[Step {s.idx}] Agent action: {s.action}"
    fb = s.obs_after if len(s.obs_after) <= feedback_chars else s.obs_after[:feedback_chars] + " ..."
    return f"[Step {s.idx}] Agent action: {s.action}\nEnv feedback: {fb}"


def render_trajectory(ep: Episode, tokenizer, max_tokens: int, keep_head: int, keep_tail: int):
    """Fills s.rendered / s.elided in place; returns (text, n_elided).

    Over-budget trajectories skeletonize middle steps (keep first `keep_head` and last
    `keep_tail` fully); a second stage drops the skeleton feedback entirely.
    """
    def total_len(blocks):
        return len(tokenizer.encode("\n\n".join(blocks), add_special_tokens=False))

    blocks = [render_step_block(s, ep.env, skeleton=False) for s in ep.steps]
    if total_len(blocks) <= max_tokens:
        for s, b in zip(ep.steps, blocks):
            s.rendered, s.elided = b, False
        return "\n\n".join(blocks), 0
    n = len(ep.steps)
    mid = list(range(keep_head, max(keep_head, n - keep_tail)))
    for k in mid:
        blocks[k] = render_step_block(ep.steps[k], ep.env, skeleton=True)
        ep.steps[k].elided = True
    if total_len(blocks) > max_tokens:
        for k in mid:
            blocks[k] = render_step_block(ep.steps[k], ep.env, skeleton=True, feedback_chars=0)
    for s, b in zip(ep.steps, blocks):
        s.rendered = b
    return "\n\n".join(blocks), len(mid)


def build_diag_messages(ep: Episode, table: ErrorTable, cfg, tokenizer) -> List[Dict[str, str]]:
    """cfg needs: max_prompt_tokens, keep_head_steps, keep_tail_steps, max_errors,
    verify.max_quote_words (attribute or mapping access)."""
    g = _cfg_get
    traj_text, n_elided = render_trajectory(
        ep, tokenizer, int(g(cfg, "max_prompt_tokens", 12288)),
        int(g(cfg, "keep_head_steps", 4)), int(g(cfg, "keep_tail_steps", 6)))
    system = DIAG_SYSTEM.format(
        env_name=ep.env, table_text=table.render(),
        max_errors=int(g(cfg, "max_errors", MAX_ERRORS_DEFAULT)),
        max_quote_words=int(g(g(cfg, "verify", {}), "max_quote_words", 25)),
        schema_text=DIAG_SCHEMA_TEXT)
    head, tail = int(g(cfg, "keep_head_steps", 4)), int(g(cfg, "keep_tail_steps", 6))
    user = DIAG_USER.format(
        task=ep.task, env_desc=ENV_DESC.get(ep.env, ep.env),
        outcome_word="SUCCESS" if ep.outcome else "FAILURE", reward=ep.reward,
        outcome_note=outcome_note(ep.env, ep.outcome, ep.max_steps), n_steps=ep.length,
        elision_note=(f" (steps {head + 1}-{ep.length - tail} abbreviated)" if n_elided else ""),
        trajectory_text=traj_text)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _cfg_get(cfg, key, default=None):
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


def cfg_as_dict(node, default=None):
    """Config node (dict / OmegaConf / SimpleNamespace) -> plain dict."""
    if node is None:
        return dict(default or {})
    if isinstance(node, dict):
        return dict(node)
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(node):
            return dict(OmegaConf.to_container(node, resolve=True))
    except Exception:
        pass
    if hasattr(node, "__dict__"):
        return dict(vars(node))
    try:
        return {k: node[k] for k in node}
    except Exception:
        return dict(default or {})
