# Cold start: shared helpers.
# The unified trajectory record (one JSON line per trajectory) and its conversion to
# the SAME Episode/StepRecord the RL-time diagnosis engine uses — so frontier labels,
# SFT data, acceptance and RL self-diagnosis all see byte-identical renderings.
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # repository root
from diagnosis.prompts import Episode, StepRecord                     # noqa: E402
from diagnosis.detectors import is_failure_feedback, run_detectors    # noqa: E402


def read_jsonl(path) -> List[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path, rec: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class ProgCfg:
    retry_requires_prev_failure = True
    invalid_action_sources = ["format", "env"]
    cycle_periods = (2, 3)
    min_cycle_repeats = 2


def episode_from_unified(traj: dict) -> Episode:
    """Unified rollout record -> Episode (1-based step idx, matching RL time)."""
    env = traj.get("env", "alfworld")
    steps = []
    for k, s in enumerate(traj["steps"]):
        obs_after = s.get("next_observation", "")
        steps.append(StepRecord(
            idx=k + 1, obs_before=str(s["observation"]), response=str(s["response"]),
            action=str(s.get("action", "")), obs_after=str(obs_after),
            is_valid=bool(s.get("action_valid", True)),
            env_invalid=is_failure_feedback(env, str(obs_after), str(s["observation"])),
            reward=float(s.get("reward", 0.0))))
    o = traj["outcome"]
    return Episode(
        traj_uid=str(traj["traj_uid"]), uid=str(traj.get("task_id", "")), env=env,
        task=str(traj.get("task_description", "")), steps=steps,
        outcome=int(bool(o["success"])), reward=float(o.get("reward", 10.0 * bool(o["success"]))),
        length=len(steps), max_steps=int(traj.get("max_steps", 30)))


def prog_flags(traj: dict) -> Dict[str, int]:
    return run_detectors(episode_from_unified(traj), ProgCfg)


# ------------------------------------------------------------ frontier client
@dataclass
class ModelSpec:
    name: str                      # anonymous handle: "A"/"B"/"C"/"R"
    model: str
    base_url: str = ""
    api_key: str = ""
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    rpm: int = 120
    temperature: Optional[float] = 0.0   # null in yaml -> omit from request (reasoning models)
    max_completion_tokens: int = 2048
    timeout: float = 180.0        # httpx transport timeout (per-op read/connect/write/pool)
    call_timeout: float = 300.0   # HARD wall-clock cap per attempt: some OpenAI-compatible
                                  # endpoints intermittently stall in _receive_response_headers
                                  # while dribbling keepalive bytes, so httpx's read-timeout
                                  # never fires and a call can hang for a long time. We run each
                                  # create() in an abandonable thread and drop it past this
                                  # deadline; the retry loop then opens a fresh connection.
    retries: int = 6
    extra_body: Optional[dict] = None   # extra request fields, e.g. {reasoning_effort: none}


class RateLimiter:
    def __init__(self, rpm: int):
        self.interval = 60.0 / max(1, rpm)
        self._lock = threading.Lock()
        self._next = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.time()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if wait:
            time.sleep(wait)


class UsageMeter:
    def __init__(self):
        self._lock = threading.Lock()
        self.by_model: Dict[str, dict] = {}

    def add(self, name: str, pt: int, ct: int, cost: float) -> None:
        with self._lock:
            d = self.by_model.setdefault(name, {"prompt_tokens": 0, "completion_tokens": 0,
                                                "cost_usd": 0.0, "calls": 0})
            d["prompt_tokens"] += pt
            d["completion_tokens"] += ct
            d["cost_usd"] += cost
            d["calls"] += 1

    def total_cost(self) -> float:
        with self._lock:
            return sum(d["cost_usd"] for d in self.by_model.values())

    def snapshot(self) -> dict:
        with self._lock:
            return {"total_cost_usd": sum(d["cost_usd"] for d in self.by_model.values()),
                    "by_model": {k: dict(v) for k, v in self.by_model.items()}}


class BudgetExceeded(RuntimeError):
    pass


class LLMClient:
    """OpenAI-compatible chat: sqlite cache (key = sha256(model+messages+params)),
    exponential backoff, budget circuit breaker. Raw text always returned/cached so
    parsing upgrades never re-pay."""

    def __init__(self, spec: ModelSpec, cache_db: Path, meter: UsageMeter, budget_usd: float):
        self.spec, self.meter, self.budget_usd = spec, meter, budget_usd
        from openai import OpenAI
        self.client = OpenAI(api_key=spec.api_key or "EMPTY", base_url=spec.base_url or None,
                             timeout=spec.timeout, max_retries=0)
        self.limiter = RateLimiter(spec.rpm)
        Path(cache_db).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_db), check_same_thread=False)
        self._db_lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, usage TEXT, ts REAL)")
        self.db.commit()

    def _cache_get(self, key: str) -> Optional[str]:
        with self._db_lock:
            row = self.db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        return row[0] if row else None

    def _cache_put(self, key: str, text: str, usage: dict) -> None:
        with self._db_lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)",
                            (key, text, json.dumps(usage), time.time()))
            self.db.commit()

    def chat(self, messages: List[dict], *, tag: str, temperature: Optional[float] = None,
             max_tokens: Optional[int] = None, seed: Optional[int] = None) -> str:
        temperature = self.spec.temperature if temperature is None else temperature
        max_tokens = self.spec.max_completion_tokens if max_tokens is None else max_tokens
        req = {"m": self.spec.model, "msgs": messages, "t": temperature, "mt": max_tokens,
               "seed": seed}
        if self.spec.extra_body:                          # e.g. reasoning_effort is part of the request
            req["xb"] = self.spec.extra_body
        key = sha256_text(json.dumps(req, ensure_ascii=False, sort_keys=True))
        hit = self._cache_get(key)
        if hit is not None:
            return hit
        if self.meter.total_cost() >= self.budget_usd:
            raise BudgetExceeded(f"budget {self.budget_usd} USD exhausted before {tag}")
        last = None
        for attempt in range(self.spec.retries):
            self.limiter.acquire()
            try:
                kw: Dict[str, Any] = dict(model=self.spec.model, messages=messages,
                                          max_completion_tokens=max_tokens, n=1)
                if temperature is not None:               # some reasoning models reject temperature
                    kw["temperature"] = temperature
                if seed is not None:
                    kw["seed"] = seed
                if self.spec.extra_body:
                    kw["extra_body"] = self.spec.extra_body
                resp = self._create_with_deadline(kw)
                text = resp.choices[0].message.content or ""
                u = getattr(resp, "usage", None)
                pt, ct = (int(u.prompt_tokens), int(u.completion_tokens)) if u else (0, 0)
                cost = pt / 1e6 * self.spec.price_in_per_m + ct / 1e6 * self.spec.price_out_per_m
                self.meter.add(self.spec.name, pt, ct, cost)
                self._cache_put(key, text, {"pt": pt, "ct": ct})
                return text
            except Exception as exc:                    # noqa: BLE001 (429/5xx/timeout/hang)
                last = exc
                time.sleep(min(60.0, (2 ** attempt) + random.random()))
        raise RuntimeError(f"{tag}: {type(last).__name__}: {last}")

    def _create_with_deadline(self, kw: Dict[str, Any]):
        """Run chat.completions.create in a daemon thread and ABANDON it past
        spec.call_timeout. Guards against gateway stalls where httpx's read-timeout never
        fires (keepalive bytes reset the read deadline) and a call would otherwise hang
        indefinitely. The abandoned thread is a daemon (dies with the process); we open a
        fresh connection on the next retry, which empirically always succeeds."""
        box: Dict[str, Any] = {}

        def _worker():
            try:
                box["resp"] = self.client.chat.completions.create(**kw)
            except Exception as exc:                    # noqa: BLE001
                box["exc"] = exc

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        th.join(self.spec.call_timeout)
        if th.is_alive():
            raise TimeoutError(f"create() exceeded call_timeout={self.spec.call_timeout}s")
        if "exc" in box:
            raise box["exc"]
        return box["resp"]


def load_clients(config_path: str, cache_db: Path, budget_usd: float):
    """coldstart.yaml -> ({analyst_name: LLMClient}, reviewer_client, meter).
    ${VAR} and ${VAR:-default} placeholders in the yaml are expanded from the environment
    (as in the shell, the default applies when VAR is unset or empty)."""
    import os
    import re
    import yaml
    text = Path(config_path).read_text()
    def _sub(m):
        name, default = m.group(1), m.group(2)
        v = os.environ.get(name)
        if default is not None and not v:
            return default
        if v is None:
            raise KeyError(f"coldstart config references ${{{name}}} but it is not set")
        return v
    cfg = yaml.safe_load(re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", _sub, text))
    meter = UsageMeter()
    analysts = {m["name"]: LLMClient(ModelSpec(**m), cache_db, meter, budget_usd)
                for m in cfg["analysts"]}
    reviewer = LLMClient(ModelSpec(**cfg["reviewer"]), cache_db, meter, budget_usd)
    return analysts, reviewer, meter, cfg
