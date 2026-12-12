# Price table, trajectory score S (Eq. (21), gate-failure imputation, and the
# penalty schedule lambda_u (Eq. (22).
from __future__ import annotations

import json
import math
from typing import Dict, Optional, Set


class WeightTable:
    """L1 -> w in [0,1]. Owned by DiagnosisEngine; loop B pushes updates via set()."""

    def __init__(self, l1_ids, path: Optional[str] = None, mode: str = "table"):
        self.l1_ids = list(l1_ids)
        self.mode = mode              # "table" | "uniform"
        self.version = 0
        self.frozen: Set[str] = set()
        self.beta: Dict[str, float] = {}
        self.w: Dict[str, float] = {g: 1.0 for g in self.l1_ids}
        if mode == "table" and path:
            with open(path) as f:
                text = f.read()
            try:
                d = json.loads(text)
            except json.JSONDecodeError:
                import yaml
                d = yaml.safe_load(text)
            self.version = int(d.get("version", 0))
            self.beta = dict(d.get("beta", {}))
            w_in = d.get("w", d.get("weights", {})) or {}
            mean_default = (sum(float(v) for v in w_in.values()) / len(w_in)) if w_in else 1.0
            for g in self.l1_ids:
                self.w[g] = float(w_in.get(g, mean_default))

    def _mean_w(self) -> float:
        return sum(self.w.values()) / max(1, len(self.w))

    def set(self, w: Dict[str, float], version: int, frozen: Optional[Set[str]] = None) -> None:
        if self.mode == "uniform":
            return
        for g, v in w.items():
            if g in self.w and g not in self.frozen:
                self.w[g] = float(v)
        self.version = int(version)
        if frozen is not None:
            self.frozen = set(frozen)

    def add_l1(self, g: str) -> None:
        if g not in self.w:
            self.w[g] = self._mean_w()
            self.l1_ids.append(g)


def s_llm(l1_hits: Dict[str, int], wt: WeightTable) -> float:
    """Score with L1 hit indicators as features (Search-based QA, Table 3): Eq. (4) with
    x_k = hit_k, i.e. S = clip(sum_k w_k hit_k, 0, 1); no first-error boost."""
    return float(min(1.0, max(0.0, sum(wt.w[g] * int(bool(l1_hits.get(g, 0)))
                                        for g in wt.l1_ids))))


def load_frozen_classes(path: str):
    """The level-l2 weights file (coldstart/fit_beta0.py --level l2) carries the FROZEN
    pricing classes C = {c_1..c_K}. Returns the class list, or None for a plain L1
    weights file without a 'classes' field."""
    with open(path) as f:
        d = json.load(f)
    cls = d.get("classes")
    return list(cls) if cls else None


def s_llm_l2(l2_counts: Dict[str, float], first_l2: Optional[str], T: int,
             wt: WeightTable, first_error_boost: float = 1.5,
             rate_norm: bool = True) -> float:
    """Trajectory score of Eq. (21):
        S = clip( (sum_k w_k n_k + (b - 1) w_{k*}) / T , 0, 1 )
    with n_k the soft counts over the FROZEN pricing classes (wt.l1_ids), k* the class of
    the earliest verified error, b = first_error_boost, and T the executed length
    (rate form, so the score does not grow with trajectory length). Prices are
    max-normalized to 1. rate_norm=False is a legacy (non-paper) sum form."""
    if not wt.l1_ids:
        return 0.0
    num = 0.0
    for g in wt.l1_ids:
        n = float(l2_counts.get(g, 0.0))
        if n <= 0:
            continue
        if first_l2 is not None and g == first_l2:
            num += wt.w[g] * (n - 1.0 + float(first_error_boost))
        else:
            num += wt.w[g] * n
    if rate_norm:
        num /= max(1, int(T))
    else:
        den = sum(wt.w[g] for g in wt.l1_ids)
        num = num / den if den > 0 else 0.0
    return float(min(1.0, max(0.0, num)))


def s_prog(prog_hits: Dict[str, int], prog_w: Dict[str, float]) -> float:
    den = sum(prog_w.values())
    if den <= 0:
        return 0.0
    return sum(prog_w[d] * int(bool(prog_hits.get(d, 0))) for d in prog_w) / den


def combine(sp: float, sl: float, prog_weight: float = 0.5, llm_weight: float = 0.5) -> float:
    return prog_weight * sp + llm_weight * sl


class FallbackState:
    """Gate-failure imputation (Appendix "Trajectory selection"): a trajectory whose
    diagnosis passed the gate keeps its score, including S = 0 when nothing priced was
    found. Only gate failures (too few parsable samples / outcome not reported) are
    imputed, with the mean score of the batch's same-outcome, non-imputed trajectories;
    imputed trajectories are flagged s_imputed and never enter the price refit.
    Implementation detail for the empty case (no such trajectory in the batch): an EMA
    of earlier batch means, and before any such mean exists `default_fail` (failures)
    or 0 (successes)."""

    def __init__(self, ema: float = 0.9, default_fail: float = 0.5):
        self.ema = ema
        self.default_fail = default_fail
        self.ema_fail: Optional[float] = None
        self.ema_succ: Optional[float] = None

    def resolve(self, results) -> None:
        fail_valid = [r["S_llm"] for r in results if r["outcome"] == 0 and r["status"] == "ok"]
        succ_valid = [r["S_llm"] for r in results if r["outcome"] == 1 and r["status"] == "ok"]
        m_fail = (sum(fail_valid) / len(fail_valid)) if fail_valid else (
            self.ema_fail if self.ema_fail is not None else self.default_fail)
        m_succ = (sum(succ_valid) / len(succ_valid)) if succ_valid else (
            self.ema_succ if self.ema_succ is not None else 0.0)
        for r in results:
            if r["status"] == "diag_fail":
                r["S_llm"] = m_fail if r["outcome"] == 0 else m_succ
                r["s_imputed"] = True
        a = self.ema
        if fail_valid:
            self.ema_fail = m_fail if self.ema_fail is None else a * self.ema_fail + (1 - a) * m_fail
        if succ_valid:
            self.ema_succ = m_succ if self.ema_succ is None else a * self.ema_succ + (1 - a) * m_succ

    def state_dict(self):
        return {"ema_fail": self.ema_fail, "ema_succ": self.ema_succ}

    def load_state_dict(self, sd):
        self.ema_fail = sd.get("ema_fail")
        self.ema_succ = sd.get("ema_succ")


def lambda_at(step: int, total_steps: int, *, enable: bool = True, lambda0: float = 3.0,
              lambda_warmup: float = 1.0, warmup_steps: int = 10,
              schedule: str = "cosine", ramp_low: float = 0.5,
              ramp_peak_frac: float = 0.5) -> float:
    """Penalty strength lambda_u of Eq. (22); step is the 1-based update index u.
    cosine   (paper): lambda_warm for u <= U_w, then
             lambda_peak/2 * (1 + cos(pi (u - U_w) / (U - U_w))), reaching 0 at u = U.
             Here lambda_warmup = lambda_warm, lambda0 = lambda_peak, warmup_steps = U_w.
    constant (ablation "cosine -> constant lambda"): lambda_warm, then lambda0 forever.
    ramp     (not used in the paper): low value, linear rise to lambda0, cosine decay."""
    if not enable:
        return 0.0
    if step <= warmup_steps:
        return float(lambda_warmup)
    if schedule == "constant":
        return float(lambda0)
    T = max(1, int(total_steps) - int(warmup_steps))
    t = min(step - warmup_steps, T)
    if schedule == "ramp":
        peak = max(1, int(T * ramp_peak_frac))
        if t <= peak:
            return float(ramp_low) + (float(lambda0) - float(ramp_low)) * t / peak
        return float(lambda0) * 0.5 * (1.0 + math.cos(math.pi * (t - peak) / max(1, T - peak)))
    return float(lambda0) * 0.5 * (1.0 + math.cos(math.pi * t / T))
