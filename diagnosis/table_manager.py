# Error-table growth during RL ("loop C"; disabled in the paper, table.freeze=True) and
# logging-only training monitors.
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ loop C
@dataclass
class TableConfig:
    table_path: str = ""
    export_dir: Optional[str] = None
    off_table_rate_thresh: float = 0.15
    off_table_consecutive: int = 3
    min_pending_items: int = 20
    cooldown_steps: int = 10
    max_items_per_induction: int = 200
    allow_new_l1: bool = True
    max_new_l1_per_run: int = 1
    max_new_l2_per_run: int = 8
    inductor: str = "none"                 # frontier | none (accounting only)
    inductor_model: str = ""
    inductor_temperature: float = 0.0
    inductor_max_tokens: int = 4096
    inductor_retries: int = 3
    quote_chars_in_prompt: int = 240


INDUCTOR_SYSTEM = """You are the error-table curator for an LLM agent diagnosis system. You receive (a) the current two-level error table and (b) a batch of error observations the diagnoser could not map to the table. For each observation decide exactly one verdict:
- SAME:<l2_id>          it is the same MECHANISM as an existing L2 row (never match on surface wording; compare signal/behavior/missing-link/consequence; if any of the four differs, it is NOT the same)
- NEW_L2:<l1_id>        a new mechanism belonging to an existing L1 family (provide new_entry)
- NEW_L1                a new mechanism outside every L1 family (provide new_entry; use sparingly)
- OFF                   not enough evidence to classify (stays pending)
If UNSURE between SAME and NEW, answer NEW (never force-merge). New class names must describe the mechanism, not domain objects or abilities. The table only grows; merging is proposal-only via merge_proposals.
Output ONE JSON object:
{"classifications": [{"index": 0, "verdict": "SAME:E1.2" | "NEW_L2:E1" | "NEW_L1" | "OFF", "reason": "...",
  "new_entry": {"slug": "...", "name": "...", "definition": "at step X, facing signal Y, did/omitted Z, causing W", "typical": ["..."]}}],
 "merge_proposals": []}"""


class ErrorTableManager:
    """Owns the mutable error table. record_step() does the accounting; when the
    off-table rate stays above threshold, induce() sends pending items to a frontier
    inductor and applies SAME/NEW_L2/NEW_L1 verdicts (ledgered, version+1)."""

    def __init__(self, cfg: TableConfig, frontier_client=None):
        self.cfg = cfg
        self.client = frontier_client
        self.raw: dict = {"version": 0, "l1": []}
        self.ledger: List[dict] = []
        self._pending: List[dict] = []
        self._rate_hist: deque = deque(maxlen=64)
        self._streak = 0
        self.last_induction_step = -10 ** 9
        self.n_inductions = 0
        if cfg.table_path:
            self.load(cfg.table_path)

    # ------------------------------------------------------------- file io
    def load(self, path: str) -> None:
        with open(path) as f:
            text = f.read()
        try:
            self.raw = json.loads(text)
        except json.JSONDecodeError:
            import yaml
            self.raw = yaml.safe_load(text)
        self.raw.setdefault("version", 1)
        self.raw.setdefault("l1", [])

    def save(self) -> None:
        if not self.cfg.export_dir:
            return
        os.makedirs(self.cfg.export_dir, exist_ok=True)
        payload = json.dumps(self.raw, ensure_ascii=False, indent=1)
        for name in (f"error_table_v{int(self.raw['version']):04d}.json", "error_table_latest.json"):
            path = os.path.join(self.cfg.export_dir, name)
            fd, tmp = tempfile.mkstemp(dir=self.cfg.export_dir, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                f.write(payload)
            os.replace(tmp, path)

    @property
    def version(self) -> int:
        return int(self.raw.get("version", 0))

    @property
    def l1_ids(self) -> List[str]:
        return [g["id"] for g in self.raw["l1"]]

    def beta0_dict(self) -> Dict[str, float]:
        return {g["id"]: float(g.get("beta0", -1.0)) for g in self.raw["l1"]}

    # -------------------------------------------------------- accounting
    def record_step(self, global_step: int, off_rate: float, pending_items: List[dict]) -> Dict[str, float]:
        self._rate_hist.append((int(global_step), float(off_rate)))
        self._streak = self._streak + 1 if off_rate > self.cfg.off_table_rate_thresh else 0
        self._pending.extend(pending_items)
        self._pending = self._pending[-5 * self.cfg.max_items_per_induction:]
        return {"table/version": float(self.version),
                "table/off_table_rate": float(off_rate),
                "table/off_table_streak": float(self._streak),
                "table/pending_items": float(len(self._pending)),
                "table/n_l1": float(len(self.raw["l1"])),
                "table/n_l2": float(sum(len(g.get("l2") or []) for g in self.raw["l1"])),
                "table/n_inductions": float(self.n_inductions)}

    def should_induce(self, s: int) -> bool:
        return (self.cfg.inductor != "none"
                and self._streak >= self.cfg.off_table_consecutive
                and len(self._pending) >= self.cfg.min_pending_items
                and (s - self.last_induction_step) >= self.cfg.cooldown_steps)

    def maybe_induce(self, s: int, on_new_l1=None) -> Dict[str, float]:
        return self.induce(s, on_new_l1) if self.should_induce(s) else {}

    # ---------------------------------------------------------- induction
    def induce(self, global_step: int, on_new_l1=None) -> Dict[str, float]:
        items = self._pending[-self.cfg.max_items_per_induction:]
        self._pending = self._pending[: len(self._pending) - len(items)]
        self.last_induction_step = int(global_step)
        self.n_inductions += 1
        if self.client is None:
            self._streak = 0
            return {"table/induction_ran": 0.0}
        prompt = self._build_prompt(items)
        verdicts = None
        for attempt in range(self.cfg.inductor_retries):
            try:
                text = self.client.complete(prompt, temperature=self.cfg.inductor_temperature,
                                            max_tokens=self.cfg.inductor_max_tokens)
                verdicts = self._parse(text)
                if verdicts is not None:
                    break
            except Exception as exc:            # noqa: BLE001
                logger.warning("inductor attempt %s failed: %s", attempt + 1, exc)
        if verdicts is None:
            self.ledger.append({"global_step": global_step, "event": "induction_failed",
                                "n_items": len(items)})
            self._pending = items + self._pending
            self._streak = 0
            return {"table/induction_ran": 0.0, "table/induction_failed": 1.0}

        n_same = n_new_l2 = n_new_l1 = n_off = 0
        new_l1_created: List[str] = []
        cls = verdicts.get("classifications", [])
        for k, it in enumerate(items):
            v = cls[k] if k < len(cls) else {"verdict": "OFF", "reason": "missing"}
            verdict = str(v.get("verdict", "OFF")).strip()
            if verdict.upper().startswith("SAME:"):
                l2_id = verdict[5:].strip()
                if self._bump_l2(l2_id, alias=it.get("label", "")):
                    n_same += 1
                    self.ledger.append({"global_step": global_step, "verdict": "SAME",
                                        "target": l2_id, "label": it.get("label")})
                    continue
                verdict = "OFF"
            if verdict.upper().startswith("NEW_L2:") and n_new_l2 < self.cfg.max_new_l2_per_run:
                parent = verdict[7:].strip()
                spec = v.get("new_entry") or {}
                l2_id = self._add_l2(parent, spec, it, global_step)
                if l2_id:
                    n_new_l2 += 1
                    self.ledger.append({"global_step": global_step, "verdict": "NEW_L2",
                                        "target": l2_id, "label": it.get("label")})
                    continue
                verdict = "OFF"
            if verdict.upper().startswith("NEW_L1") and self.cfg.allow_new_l1 \
                    and n_new_l1 < self.cfg.max_new_l1_per_run:
                spec = v.get("new_entry") or {}
                l1_id = self._add_l1(spec, it, global_step)
                if l1_id:
                    n_new_l1 += 1
                    new_l1_created.append(l1_id)
                    self.ledger.append({"global_step": global_step, "verdict": "NEW_L1",
                                        "target": l1_id, "label": it.get("label")})
                    continue
            n_off += 1
            self._pending.append(it)
            self.ledger.append({"global_step": global_step, "verdict": "OFF",
                                "label": it.get("label"), "reason": v.get("reason", "")})
        for mp in verdicts.get("merge_proposals") or []:
            self.ledger.append({"global_step": global_step, "event": "merge_proposal",
                                "proposal": mp})
        balanced = len(items) == n_same + n_new_l2 + n_new_l1 + n_off
        if not balanced:
            logger.error("table ledger unbalanced at step %s", global_step)
        self.raw["version"] = self.version + 1
        self.raw.setdefault("ledger", []).append(
            {"global_step": global_step, "n_items": len(items), "same": n_same,
             "new_l2": n_new_l2, "new_l1": n_new_l1, "off": n_off, "balanced": balanced})
        self.save()
        self._streak = 0
        for l1_id in new_l1_created:
            b0 = self._mean_beta0()
            for g in self.raw["l1"]:
                if g["id"] == l1_id:
                    g["beta0"] = b0
            if on_new_l1 is not None:
                on_new_l1(l1_id, b0)
        return {"table/induction_ran": 1.0, "table/induction_n_items": float(len(items)),
                "table/induction_n_same": float(n_same),
                "table/induction_n_new_l2": float(n_new_l2),
                "table/induction_n_new_l1": float(n_new_l1),
                "table/induction_n_off": float(n_off),
                "table/induction_balanced": float(balanced),
                "table/version": float(self.version)}

    # ------------------------------------------------------------ helpers
    def _mean_beta0(self) -> float:
        vals = [float(g.get("beta0", -1.0)) for g in self.raw["l1"]]
        return float(min(0.0, sum(vals) / len(vals))) if vals else -1.0

    def _bump_l2(self, l2_id: str, alias: str = "") -> bool:
        for g in self.raw["l1"]:
            for l2 in g.get("l2") or []:
                if l2["id"].lower() == l2_id.lower():
                    l2["count"] = int(l2.get("count", 0)) + 1
                    if alias and alias not in (l2.get("aliases") or []):
                        l2.setdefault("aliases", []).append(alias)
                    return True
        return False

    @staticmethod
    def _slug(s: str) -> str:
        s = unicodedata.normalize("NFKC", str(s or "")).strip().lower()
        s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
        return s or "unnamed"

    def _add_l2(self, parent_l1: str, spec: dict, it: dict, global_step: int) -> Optional[str]:
        for g in self.raw["l1"]:
            if g["id"].lower() == str(parent_l1).lower():
                existing = {l2["id"] for l2 in (g.get("l2") or [])}
                base = f'{g["id"]}.{self._slug(spec.get("slug") or spec.get("name") or it.get("label"))}'
                l2_id, k = base, 2
                while l2_id in existing:
                    l2_id, k = f"{base}_{k}", k + 1
                g.setdefault("l2", []).append({
                    "id": l2_id, "slug": self._slug(spec.get("slug", "")),
                    "name": str(spec.get("name", "")),
                    "definition": str(spec.get("definition", "")),
                    "typical": list(spec.get("typical") or []) + ([it.get("quote")] if it.get("quote") else []),
                    "aliases": [it.get("label", "")], "status": "NEW_unverified",
                    "count": 1, "first_seen": {"global_step": global_step,
                                               "traj_uid": it.get("traj_uid")}})
                return l2_id
        return None

    def _add_l1(self, spec: dict, it: dict, global_step: int) -> Optional[str]:
        existing = {g["id"] for g in self.raw["l1"]}
        n = 1
        while f"E{len(existing) + n}" in existing:
            n += 1
        l1_id = f"E{len(existing) + n}"
        entry = {"id": l1_id, "slug": self._slug(spec.get("slug") or it.get("label")),
                 "name": str(spec.get("name", "")),
                 "definition": str(spec.get("definition", "")) or str(it.get("mechanism", "")),
                 "beta0": self._mean_beta0(), "l2": []}
        self.raw["l1"].append(entry)
        self._add_l2(l1_id, spec, it, global_step)
        return l1_id

    def _build_prompt(self, items: List[dict]) -> List[dict]:
        table_lines = []
        for g in self.raw["l1"]:
            table_lines.append(f'- {g["id"]} {g.get("slug", "")}: {g["definition"]}')
            for l2 in g.get("l2") or []:
                table_lines.append(f'    - {l2["id"]} {l2.get("slug", "")}: {l2["definition"]}')
        item_lines = []
        for i, it in enumerate(items):
            q = str(it.get("quote", ""))[: self.cfg.quote_chars_in_prompt]
            item_lines.append(f'[{i}] label={it.get("label")!r} step={it.get("step")} '
                              f'outcome={it.get("outcome")} mechanism={it.get("mechanism", "")!r} '
                              f'quote={q!r}')
        user = ("## Current error table\n" + "\n".join(table_lines)
                + "\n\n## Pending observations\n" + "\n".join(item_lines)
                + "\n\nNow output the JSON.")
        return [{"role": "system", "content": INDUCTOR_SYSTEM},
                {"role": "user", "content": user}]

    @staticmethod
    def _parse(text: str) -> Optional[dict]:
        from .verify import extract_json_object
        obj = extract_json_object(text or "")
        if obj is None or "classifications" not in obj:
            return None
        cls = obj["classifications"]
        if isinstance(cls, list) and all(isinstance(c, dict) for c in cls):
            cls.sort(key=lambda c: int(c.get("index", 0)))
            return obj
        return None

    def state_dict(self) -> dict:
        return {"raw": self.raw, "pending": self._pending,
                "rate_hist": list(self._rate_hist), "streak": self._streak,
                "last_induction_step": self.last_induction_step,
                "n_inductions": self.n_inductions, "ledger": self.ledger}

    def load_state_dict(self, sd: dict) -> None:
        self.raw = sd["raw"]
        self._pending = list(sd.get("pending", []))
        self._rate_hist = deque(tuple(x) for x in sd.get("rate_hist", []))
        self._rate_hist = deque(self._rate_hist, maxlen=64)
        self._streak = int(sd.get("streak", 0))
        self.last_induction_step = int(sd.get("last_induction_step", -10 ** 9))
        self.n_inductions = int(sd.get("n_inductions", 0))
        self.ledger = list(sd.get("ledger", []))


# ------------------------------------------------------------------ monitors
@dataclass
class MonitorConfig:
    window: int = 20
    min_points: int = 8
    s_drop_ratio: float = 2.0
    s_drop_min: float = 0.20
    text_shrink_min: float = 0.20
    failed_empty_abs: float = 0.50
    failed_empty_rise: float = 0.15
    json_fail_thresh: float = 0.05
    ref_gap_points: float = 5.0
    ref_curve_path: Optional[str] = None
    escalate_after: int = 20
    escalate_action: str = "log"          # log | pause_penalty
    export_dir: Optional[str] = None


def _rel_change(first: float, last: float, floor: float = 0.05) -> float:
    return (last - first) / max(abs(first), floor)


class DiagnosisMonitors:
    """Six logging-only red-flag monitors, with per-flag streaks and an
    escalation state machine ('log' only for the first run: auto-changing lambda
    would break arm comparability)."""

    FLAGS = ["s_vs_success", "text_shrink", "failed_empty", "json_fail", "beta_sign", "ref_gap"]

    def __init__(self, cfg: MonitorConfig):
        self.cfg = cfg
        self.hist: deque = deque(maxlen=max(cfg.window * 4, 100))
        self.streak = {f: 0 for f in self.FLAGS}
        self.escalations: List[dict] = []
        self._paused_penalty = False
        self.ref_curve: Dict[int, float] = {}
        if cfg.ref_curve_path and os.path.exists(cfg.ref_curve_path):
            self.ref_curve = {int(k): float(v)
                             for k, v in json.load(open(cfg.ref_curve_path)).items()}

    def update(self, st: dict, n_sign_alarm: int, val_success_rate: Optional[float],
               lambda_t: float) -> Dict[str, float]:
        c = self.cfg
        rec = dict(st)
        rec["val_success_rate"] = val_success_rate
        self.hist.append(rec)
        win = [h for h in self.hist if h["global_step"] > rec["global_step"] - c.window]
        flags = {f: False for f in self.FLAGS}
        m: Dict[str, float] = {
            "monitor/s_mean": rec.get("s_mean", 0.0),
            "monitor/train_success_rate": rec.get("success_rate", 0.0),
            "monitor/failed_empty_rate": (rec["n_failed_empty"] / rec["n_failed"]) if rec.get("n_failed") else 0.0,
            "monitor/json_fail_rate": (rec["n_json_fail"] / rec["n_json_samples"]) if rec.get("n_json_samples") else 0.0,
            "monitor/reasoning_chars_mean": rec.get("reasoning_chars_mean", 0.0),
            "monitor/response_chars_mean": rec.get("response_chars_mean", 0.0),
            "monitor/lambda_t": float(lambda_t),
        }
        if len(win) >= c.min_points:
            rel_s_drop = -_rel_change(win[0].get("s_mean", 0.0), rec.get("s_mean", 0.0))
            rel_sr_rise = _rel_change(win[0].get("success_rate", 0.0), rec.get("success_rate", 0.0))
            m["monitor/rel_s_drop_win"] = rel_s_drop
            m["monitor/rel_success_rise_win"] = rel_sr_rise
            flags["s_vs_success"] = (rel_s_drop >= c.s_drop_min
                                     and rel_s_drop > c.s_drop_ratio * max(rel_sr_rise, 0.0))
            rel_text_drop = -_rel_change(win[0].get("reasoning_chars_mean", 0.0),
                                         rec.get("reasoning_chars_mean", 0.0), floor=1.0)
            flags["text_shrink"] = rel_s_drop >= c.s_drop_min and rel_text_drop >= c.text_shrink_min
            fe0 = (win[0]["n_failed_empty"] / win[0]["n_failed"]) if win[0].get("n_failed") else 0.0
            fe1 = m["monitor/failed_empty_rate"]
            flags["failed_empty"] = fe1 > c.failed_empty_abs or (fe1 - fe0) > c.failed_empty_rise
        flags["json_fail"] = m["monitor/json_fail_rate"] > c.json_fail_thresh
        flags["beta_sign"] = n_sign_alarm > 0
        gap_pts = None
        if val_success_rate is not None and self.ref_curve:
            ref = self._ref_at(rec["global_step"])
            if ref is not None:
                gap_pts = 100.0 * (ref - val_success_rate)
                m["monitor/ref_gap_points"] = gap_pts
                flags["ref_gap"] = gap_pts > c.ref_gap_points
        for f in self.FLAGS:
            if f == "ref_gap" and gap_pts is None:
                continue
            self.streak[f] = self.streak[f] + 1 if flags[f] else 0
            m[f"monitor/flag/{f}"] = float(flags[f])
            m[f"monitor/streak/{f}"] = float(self.streak[f])
        trig = sorted(f for f in self.FLAGS if self.streak[f] >= c.escalate_after)
        m["monitor/n_red_flags"] = float(sum(flags.values()))
        m["monitor/escalated"] = float(bool(trig))
        if trig:
            record = {"global_step": rec["global_step"], "flags": trig,
                      "streaks": dict(self.streak), "action": c.escalate_action,
                      "time": time.time()}
            self.escalations.append(record)
            if c.export_dir:
                os.makedirs(c.export_dir, exist_ok=True)
                with open(os.path.join(c.export_dir,
                                       f"escalation_{rec['global_step']:06d}.json"), "w") as f:
                    json.dump(record, f, ensure_ascii=False, indent=1)
            logger.warning("diagnosis monitors escalated at step %s: %s",
                           rec["global_step"], trig)
            if c.escalate_action == "pause_penalty":
                self._paused_penalty = True
        m["monitor/penalty_paused"] = float(self._paused_penalty)
        return m

    def _ref_at(self, step: int) -> Optional[float]:
        if not self.ref_curve:
            return None
        keys = sorted(self.ref_curve)
        if step in self.ref_curve:
            return self.ref_curve[step]
        lo = [k for k in keys if k < step]
        hi = [k for k in keys if k > step]
        if not lo or not hi:
            return None
        k0, k1 = lo[-1], hi[0]
        w = (step - k0) / (k1 - k0)
        return (1 - w) * self.ref_curve[k0] + w * self.ref_curve[k1]

    @property
    def penalty_paused(self) -> bool:
        return self._paused_penalty

    def state_dict(self) -> dict:
        return {"hist": list(self.hist), "streak": dict(self.streak),
                "escalations": self.escalations, "paused": self._paused_penalty}

    def load_state_dict(self, sd: dict) -> None:
        self.hist = deque(sd.get("hist", []), maxlen=max(self.cfg.window * 4, 100))
        self.streak = {f: int(sd.get("streak", {}).get(f, 0)) for f in self.FLAGS}
        self.escalations = list(sd.get("escalations", []))
        self._paused_penalty = bool(sd.get("paused", False))
