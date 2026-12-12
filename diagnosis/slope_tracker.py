# Online error pricing (paper Appendix "Online Refits and Price Updates").
# Binary outcomes: exact conditional logit (same likelihood as statsmodels
# ConditionalLogit) with the Firth/Jeffreys term and ridge shrinkage toward the fixed
# anchor beta^(0) = min(beta_hat^(0), 0) (Eq. (14). Graded outcomes: within-group
# ridge (Eq. (16). Runs in the driver and never crashes training (refit failures
# are recorded in notes and leave the previous prices in force).
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class CondLogitExact:
    """Vectorised exact conditional logistic likelihood over GRPO-sized groups.
    Group g with rows X_g (n_g x K) and n1_g successes: P = exp(s_obs.b)/sum_{|S|=n1} exp(s_S.b),
    s_S = sum_{i in S} x_i. With p_S = softmax(s_S.b): loglik = s_obs.b - logsumexp;
    score = s_obs - E_p[s_S]; information = Cov_p[s_S]; third cumulant for Firth grad."""

    def __init__(self, X, y, groups, max_subsets: int = 5000):
        from itertools import combinations
        from math import comb
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        K = X.shape[1]
        gid: Dict[object, int] = {}
        for g in groups:
            gid.setdefault(g, len(gid))
        rows: List[List[int]] = [[] for _ in gid]
        for i, g in enumerate(groups):
            rows[gid[g]].append(i)
        S_list, obs_list, M = [], [], 0
        for idx in rows:
            yy = y[idx]
            n1 = int(round(yy.sum()))
            n = len(idx)
            if n1 == 0 or n1 == n:
                continue                       # no within-group variation -> no information
            m = comb(n, n1)
            if m > max_subsets:
                raise ValueError(f"group too large: C({n},{n1})={m}")
            Xg = X[np.asarray(idx)]
            subs = np.array(list(combinations(range(n), n1)))
            S_list.append(Xg[subs].sum(axis=1))
            obs_list.append(Xg[yy >= 0.5].sum(axis=0))
            M = max(M, m)
        self.G, self.K = len(S_list), K
        self.nobs = int(sum(len(r) for r in rows))
        self.S = np.zeros((self.G, M, K))
        self.mask = np.zeros((self.G, M), bool)
        for g, S in enumerate(S_list):
            self.S[g, :len(S)] = S
            self.mask[g, :len(S)] = True
        self.obs = np.stack(obs_list) if obs_list else np.zeros((0, K))
        self.n_groups = self.G

    def _softmax(self, b):
        lg = np.where(self.mask, np.einsum("gmk,k->gm", self.S, b), -np.inf)
        mx = lg.max(1, keepdims=True)
        ex = np.exp(lg - mx)
        Z = ex.sum(1, keepdims=True)
        return ex / Z, (mx + np.log(Z)).ravel()

    def loglike(self, b) -> float:
        if self.G == 0:
            return 0.0
        _, logZ = self._softmax(b)
        return float((self.obs @ b).sum() - logZ.sum())

    def score(self, b):
        p, _ = self._softmax(b)
        return (self.obs - np.einsum("gm,gmk->gk", p, self.S)).sum(0)

    def information(self, b):
        p, _ = self._softmax(b)
        C = self.S - np.einsum("gm,gmk->gk", p, self.S)[:, None, :]
        return np.einsum("gm,gmk,gml->kl", p, C, C)

    def info_and_third_cumulant(self, b):
        p, _ = self._softmax(b)
        C = self.S - np.einsum("gm,gmk->gk", p, self.S)[:, None, :]
        return (np.einsum("gm,gmk,gml->kl", p, C, C),
                np.einsum("gm,gmk,gml,gmj->klj", p, C, C, C))


def _statsmodels_model(X, y, groups):
    from statsmodels.discrete.conditional_models import ConditionalLogit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ConditionalLogit(np.asarray(y, float), np.asarray(X, float),
                                groups=np.asarray(groups))


def _information_numeric(model, b):
    from statsmodels.tools.numdiff import approx_fprime
    H = np.atleast_2d(approx_fprime(b, model.score, centered=True))
    return -0.5 * (H + H.T)


def fit_conditional_logit_map(X, y, groups, beta0, rho, firth=True, beta_clip=8.0,
                              max_iter=200, max_subsets=5000):
    """min_b  -loglik_cond(b) - 0.5*logdet I(b) [firth] + rho*||b - beta0||^2.
    Analytic gradient on the exact model; statsmodels fallback for oversized groups."""
    from scipy.optimize import minimize
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    beta0 = np.asarray(beta0, float).ravel()
    K = X.shape[1]
    try:
        model, exact = CondLogitExact(X, y, groups, max_subsets), True
    except ValueError:
        model, exact = _statsmodels_model(X, y, groups), False
    eyeK = np.eye(K)

    def f_and_g(beta):
        b = np.clip(beta, -beta_clip, beta_clip)
        val = -float(model.loglike(b))
        grad = -np.asarray(model.score(b), float)
        if firth:
            if exact:
                I, T = model.info_and_third_cumulant(b)
            else:
                I, T = _information_numeric(model, b), None
            I = I + 1e-8 * eyeK
            sign, logdet = np.linalg.slogdet(I)
            if sign <= 0 or not np.isfinite(logdet):
                val += 1e3
            else:
                val -= 0.5 * logdet
                Iinv = np.linalg.inv(I)
                if T is not None:
                    grad -= 0.5 * np.einsum("kl,klj->j", Iinv, T)
                else:
                    for j in range(K):
                        bp, bm = b.copy(), b.copy()
                        bp[j] += 1e-5
                        bm[j] -= 1e-5
                        dI = (_information_numeric(model, bp) - _information_numeric(model, bm)) / 2e-5
                        grad[j] -= 0.5 * float(np.trace(Iinv @ dI))
        val += rho * float(np.sum((b - beta0) ** 2))
        grad += 2.0 * rho * (b - beta0)
        return val, grad

    res = minimize(f_and_g, beta0.copy(), jac=True, method="L-BFGS-B",
                   bounds=[(-beta_clip, beta_clip)] * K, options={"maxiter": max_iter})
    info = {"converged": bool(res.success), "nit": int(res.nit), "fun": float(res.fun),
            "n_groups": int(getattr(model, "n_groups", 0) or getattr(model, "_n_groups", 0) or 0),
            "nobs": int(getattr(model, "nobs", len(y))), "exact": bool(exact)}
    return np.clip(res.x, -beta_clip, beta_clip), info


def fit_within_group_linear(X, y, groups, beta0, rho):
    """Graded outcomes (Eq. (16): centre features and rewards within each group
    (removes the group intercepts) and solve
        (Xc^T Xc + lam I) beta = Xc^T zc + lam beta_ref,   lam = rho * n_groups,
    i.e. a sum-of-squares loss with ridge shrinkage toward beta_ref. Not used on ALFWorld,
    whose outcomes are binary (the conditional-logit branch above is used instead)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    K = X.shape[1]
    Xd, yd, n_groups = np.empty_like(X), np.empty_like(y), 0
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        Xd[idx] = X[idx] - X[idx].mean(0, keepdims=True)
        yd[idx] = y[idx] - y[idx].mean()
        n_groups += 1
    lam = rho * max(n_groups, 1)
    beta = np.linalg.solve(Xd.T @ Xd + lam * np.eye(K), Xd.T @ yd + lam * np.asarray(beta0, float))
    return beta, {"n_groups": n_groups, "nobs": len(y)}


def kendall_tau_of_rankings(a, b) -> Optional[float]:
    from scipy.stats import kendalltau
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    tau, _ = kendalltau(a, b)
    return None if tau is None or (isinstance(tau, float) and math.isnan(tau)) else float(tau)


# ------------------------------------------------------------------ tracker
@dataclass
class SlopeConfig:
    refit_every: int = 10
    window_steps: int = 50
    min_steps_before_first_fit: int = 5
    min_informative_groups: int = 20
    min_events_per_param: int = 10
    min_count_active: int = 30
    ema_old: float = 0.7
    ema_new: float = 0.3
    rho_start: float = 1.0
    rho_end: float = 0.1
    rho_warm_steps: int = 20
    rho_decay_steps: int = 80
    firth: bool = True
    kendall_tau_thresh: float = 0.8
    kendall_consecutive: int = 3
    numeric_top_k: int = 5
    numeric_rel_thresh: float = 0.10
    numeric_consecutive: int = 3
    binary_tol: float = 1e-6
    sign_flip_policy: str = "freeze_prev"     # freeze_prev | zero | abs
    beta_clip: float = 8.0
    max_opt_iter: int = 200
    export_dir: Optional[str] = None


@dataclass
class SlopeRecord:
    global_step: int
    group_uid: str
    traj_uid: str
    x: np.ndarray
    y: float


class SlopeTracker:
    """Sliding window of the last W updates of verified (x, y) records; refit at
    u0, u0 + du, ... on informative groups; sign-gated EMA of the coefficients
    (Eq. (20) -> max-normalized prices with sigma_k = 1 (Eq. (17); classes
    without enough non-zero records are not fitted and keep their previous value.
    Kendall-tau / numeric convergence flags are monitoring only."""

    def __init__(self, l1_ids, beta0: Dict[str, float], cfg: SlopeConfig):
        self.cfg = cfg
        self.l1_ids = list(l1_ids)
        K = len(self.l1_ids)
        self.beta0 = np.minimum(np.array([float(beta0.get(g, -1.0)) for g in self.l1_ids]), 0.0)
        self.beta_ema = self.beta0.copy()
        self.active = np.ones(K, bool)
        self.sign_alarm = np.zeros(K, bool)
        self.version = 0
        self.last_refit_step = -1
        self._records: Deque[SlopeRecord] = deque()
        self._history: List[dict] = []
        self._tau_streak = 0
        self._numeric_streak = 0
        self.converged_rank = False
        self.converged_numeric = False
        self.frozen_since: Dict[str, int] = {}
        self._weights = self._weights_from_beta(self.beta_ema)

    # ------------------------------------------------------------ intake
    def add_batch(self, global_step: int, records) -> Dict[str, float]:
        for r in records:
            # float32, NOT int8: rate features (counts/T ~ 0.05) would be silently
            # truncated to 0 by an int8 cast, zeroing the design matrix and giving
            # no_fit at every refit; presence features are unaffected by the widening.
            x = np.asarray(r.x if hasattr(r, "x") else r["x"], np.float32).ravel()
            if x.shape[0] != len(self.l1_ids):
                # pad new-class columns with 0 (records built before a table grow)
                pad = len(self.l1_ids) - x.shape[0]
                if pad > 0:
                    x = np.concatenate([x, np.zeros(pad, np.float32)])
                else:
                    x = x[: len(self.l1_ids)]
            self._records.append(SlopeRecord(
                int(global_step),
                str(r.group_uid if hasattr(r, "group_uid") else r["uid"]),
                str(r.traj_uid if hasattr(r, "traj_uid") else r["traj_uid"]),
                x,
                float(r.y if hasattr(r, "y") else r["y"])))
        lo = global_step - self.cfg.window_steps
        while self._records and self._records[0].global_step <= lo:
            self._records.popleft()
        return {"slope/window_records": float(len(self._records)),
                "slope/window_groups": float(len({r.group_uid for r in self._records}))}

    def rho_at(self, s: int) -> float:
        c = self.cfg
        if s <= c.rho_warm_steps:
            return c.rho_start
        t = min(1.0, (s - c.rho_warm_steps) / max(1, c.rho_decay_steps))
        return c.rho_start + (c.rho_end - c.rho_start) * t

    def should_refit(self, s: int) -> bool:
        return (s >= self.cfg.min_steps_before_first_fit
                and s % self.cfg.refit_every == 0 and s != self.last_refit_step)

    def maybe_refit(self, s: int):
        return self.refit(s) if self.should_refit(s) else None

    # ------------------------------------------------------------- refit
    def refit(self, global_step: int) -> dict:
        t0 = time.time()
        c = self.cfg
        K = len(self.l1_ids)
        notes: List[str] = []
        recs = list(self._records)
        X = np.stack([r.x for r in recs]).astype(float) if recs else np.zeros((0, K))
        if X.shape[1] < K:   # records predate a table grow
            X = np.pad(X, ((0, 0), (0, K - X.shape[1])))
        y = np.array([r.y for r in recs], float)
        groups = np.array([r.group_uid for r in recs], dtype=object)
        # support = number of records with a non-zero value (NOT the sum of rates),
        # compared with min_count_active (Table 3: >= 30 non-zero records per class)
        counts = (np.abs(X) > 1e-9).sum(0).astype(int) if len(y) else np.zeros(K, int)
        rho = self.rho_at(global_step)
        binary = bool(np.all((np.abs(y) < c.binary_tol) | (np.abs(y - 1) < c.binary_tol))) if len(y) else True

        keep = np.zeros(len(y), bool)
        for g in (np.unique(groups) if len(y) else []):
            idx = np.where(groups == g)[0]
            yy = y[idx]
            keep[idx] = (yy.min() < 0.5 <= yy.max()) if binary else (float(np.var(yy)) > 1e-12)
        Xk, yk, gk = X[keep], y[keep], groups[keep]
        n_groups_used = len(np.unique(gk)) if len(yk) else 0
        n_success = int((yk >= 0.5).sum()) if len(yk) else 0

        active_now = counts >= c.min_count_active
        for i, g in enumerate(self.l1_ids):
            if not active_now[i] and self.active[i]:
                self.frozen_since[g] = global_step
                notes.append(f"freeze:{g}(count={int(counts[i])})")
            if active_now[i] and not self.active[i]:
                self.frozen_since.pop(g, None)
                notes.append(f"unfreeze:{g}")
        self.active = active_now
        act_idx = np.where(self.active)[0]

        beta_fit = np.full(K, np.nan)
        model_name = "no_fit"
        # Refit checks (Table 3): >= min_informative_groups informative groups, at least
        # one supported class (>= min_count_active non-zero records), and for binary
        # outcomes total successes in these groups >= min_events_per_param x the number
        # of supported classes. The fitted columns are the supported classes that vary
        # over the kept records. (This is the rule used by every reported run.)
        enough = (n_groups_used >= c.min_informative_groups and len(act_idx) > 0
                  and (not binary or n_success >= c.min_events_per_param * max(1, len(act_idx))))
        if enough:
            fit_idx = act_idx[Xk[:, act_idx].std(0) > 0] if len(yk) else np.array([], int)
            if len(fit_idx) == 0:
                notes.append("no_varying_columns")
            else:
                try:
                    if binary:
                        b, info = fit_conditional_logit_map(
                            Xk[:, fit_idx], yk, gk, self.beta0[fit_idx], rho,
                            firth=c.firth, beta_clip=c.beta_clip, max_iter=c.max_opt_iter)
                        model_name = "cond_logit_map"
                    else:
                        b, info = fit_within_group_linear(Xk[:, fit_idx], yk, gk,
                                                          self.beta0[fit_idx], rho)
                        model_name = "within_group_linear"
                    beta_fit[fit_idx] = b
                    notes.append(f"fit_info:{json.dumps(info)}")
                except Exception as exc:            # noqa: BLE001 (never crash training)
                    notes.append(f"fit_error:{type(exc).__name__}:{exc}")
                    logger.exception("slope refit failed at step %s", global_step)
        else:
            notes.append(f"insufficient_data(groups={n_groups_used},success={n_success},"
                         f"active={int(self.active.sum())})")

        prev_ema = self.beta_ema.copy()
        new_alarm = np.zeros(K, bool)
        for i in range(K):
            b = beta_fit[i]
            if not np.isfinite(b):
                continue
            if b > 0:
                new_alarm[i] = True
                if c.sign_flip_policy == "freeze_prev":
                    continue                        # keep previous EMA, don't fuse a positive slope
                if c.sign_flip_policy == "zero":
                    b = 0.0
            self.beta_ema[i] = c.ema_old * self.beta_ema[i] + c.ema_new * b
        self.sign_alarm = new_alarm

        self._weights = self._weights_from_beta(self.beta_ema)
        tau = kendall_tau_of_rankings(prev_ema, self.beta_ema) if self.version > 0 else None
        numeric_ok = self._numeric_stable(prev_ema, self.beta_ema) if self.version > 0 else None
        self._tau_streak = self._tau_streak + 1 if (tau is not None and tau > c.kendall_tau_thresh) else 0
        self._numeric_streak = self._numeric_streak + 1 if numeric_ok else 0
        self.converged_rank = self._tau_streak >= c.kendall_consecutive
        self.converged_numeric = self._numeric_streak >= c.numeric_consecutive
        self.last_fit_model = model_name       # loops.py: no_fit must NOT push weights
        self.version += 1
        self.last_refit_step = global_step

        ver = {"version": self.version, "global_step": int(global_step),
               "l1_ids": list(self.l1_ids),
               "beta_fit": {g: (None if not np.isfinite(beta_fit[i]) else float(beta_fit[i]))
                            for i, g in enumerate(self.l1_ids)},
               "beta_ema": self.current_beta(), "weights": self.current_weights(),
               "active": {g: bool(self.active[i]) for i, g in enumerate(self.l1_ids)},
               "sign_alarm": {g: bool(self.sign_alarm[i]) for i, g in enumerate(self.l1_ids)},
               "counts": {g: int(counts[i]) for i, g in enumerate(self.l1_ids)},
               "model": model_name, "n_records": len(y), "n_groups_used": n_groups_used,
               "n_success": n_success, "rho": rho, "kendall_tau": tau,
               "numeric_ok": numeric_ok, "converged_rank": self.converged_rank,
               "converged_numeric": self.converged_numeric,
               "fit_seconds": time.time() - t0, "notes": notes}
        self._history.append(ver)
        self.export(ver)
        return ver

    def _numeric_stable(self, prev, cur) -> bool:
        order = np.argsort(-np.abs(cur))[: self.cfg.numeric_top_k]
        return bool(np.all(np.abs(cur[order] - prev[order])
                           / np.maximum(np.abs(cur[order]), 1e-6) < self.cfg.numeric_rel_thresh))

    @staticmethod
    def _weights_from_beta(beta):
        mag = np.abs(np.minimum(beta, 0.0))       # positive betas carry no penalty weight
        m = mag.max() if mag.size else 0.0
        return mag / m if m > 0 else np.zeros_like(beta)

    def current_weights(self) -> Dict[str, float]:
        return {g: float(self._weights[i]) for i, g in enumerate(self.l1_ids)}

    def current_beta(self) -> Dict[str, float]:
        return {g: float(self.beta_ema[i]) for i, g in enumerate(self.l1_ids)}

    def metrics(self) -> Dict[str, float]:
        m = {"slope/version": float(self.version),
             "slope/converged_rank": float(self.converged_rank),
             "slope/converged_numeric": float(self.converged_numeric),
             "slope/n_active": float(self.active.sum()),
             "slope/n_sign_alarm": float(self.sign_alarm.sum()),
             "slope/tau_streak": float(self._tau_streak)}
        for i, g in enumerate(self.l1_ids):
            m[f"slope/beta/{g}"] = float(self.beta_ema[i])
            m[f"slope/w/{g}"] = float(self._weights[i])
        return m

    def add_class(self, l1_id: str, beta0_init: Optional[float] = None) -> None:
        if l1_id in self.l1_ids:
            return
        init = min(float(beta0_init) if beta0_init is not None else float(np.mean(self.beta0)), 0.0)
        self.l1_ids.append(l1_id)
        self.beta0 = np.append(self.beta0, init)
        self.beta_ema = np.append(self.beta_ema, init)
        self.active = np.append(self.active, False)   # frozen until >= min_count in window
        self.sign_alarm = np.append(self.sign_alarm, False)
        for r in self._records:
            r.x = np.append(r.x, np.int8(0))
        self._weights = self._weights_from_beta(self.beta_ema)

    def export(self, ver: Optional[dict] = None) -> None:
        if not self.cfg.export_dir:
            return
        os.makedirs(self.cfg.export_dir, exist_ok=True)
        payload = {"version": self.version, "l1_ids": self.l1_ids,
                   "weights": self.current_weights(), "beta_ema": self.current_beta(),
                   "active": {g: bool(self.active[i]) for i, g in enumerate(self.l1_ids)},
                   "sign_alarm": {g: bool(self.sign_alarm[i]) for i, g in enumerate(self.l1_ids)},
                   "last_refit_step": self.last_refit_step,
                   "converged_rank": self.converged_rank,
                   "converged_numeric": self.converged_numeric}
        _atomic_json(os.path.join(self.cfg.export_dir, "slope_latest.json"), payload)
        if ver is not None:
            _atomic_json(os.path.join(self.cfg.export_dir, f"slope_v{self.version:04d}.json"), ver)

    def state_dict(self) -> dict:
        return {"l1_ids": self.l1_ids, "beta0": self.beta0.tolist(),
                "beta_ema": self.beta_ema.tolist(), "active": self.active.tolist(),
                "sign_alarm": self.sign_alarm.tolist(), "version": self.version,
                "last_refit_step": self.last_refit_step,
                "tau_streak": self._tau_streak, "numeric_streak": self._numeric_streak,
                "converged_rank": self.converged_rank, "converged_numeric": self.converged_numeric,
                "frozen_since": self.frozen_since,
                "records": [{"s": r.global_step, "g": r.group_uid, "t": r.traj_uid,
                             "x": r.x.tolist(), "y": r.y} for r in self._records]}

    def load_state_dict(self, sd: dict) -> None:
        self.l1_ids = list(sd["l1_ids"])
        self.beta0 = np.asarray(sd["beta0"], float)
        self.beta_ema = np.asarray(sd["beta_ema"], float)
        self.active = np.asarray(sd["active"], bool)
        self.sign_alarm = np.asarray(sd["sign_alarm"], bool)
        self.version = int(sd["version"])
        self.last_refit_step = int(sd["last_refit_step"])
        self._tau_streak = int(sd.get("tau_streak", 0))
        self._numeric_streak = int(sd.get("numeric_streak", 0))
        self.converged_rank = bool(sd.get("converged_rank", False))
        self.converged_numeric = bool(sd.get("converged_numeric", False))
        self.frozen_since = dict(sd.get("frozen_since", {}))
        self._records = deque(SlopeRecord(r["s"], r["g"], r["t"], np.asarray(r["x"], np.float32), r["y"])
                              for r in sd.get("records", []))
        self._weights = self._weights_from_beta(self.beta_ema)


def records_from_engine(engine_records: List[dict], l1_ids: List[str],
                        outcome_max: float = 10.0, feature_key: str = "x",
                        rate_norm: bool = False) -> List[SlopeRecord]:
    """Engine record dicts -> SlopeRecords with x columns ordered by `l1_ids`
    (must be the tracker's own l1_ids -- dict-key order is NOT trusted).
    feature_key="x_l2" (level l2): columns are the soft counts n_{q,i,k} of the pricing
    classes; rate_norm divides by the executed length T, so the refit prices the SAME
    rate x_{q,i,k} = n_{q,i,k}/T that the score uses. feature_key="x" (level l1): L1 hit
    indicators. y = clip(R_out / outcome_max, 0, 1) (z_{q,i} for graded rewards with
    R_min = 0). Imputed / gate-failed diagnoses never enter."""
    out = []
    for r in engine_records:
        if r.get("s_imputed") or r.get("status") != "ok":
            continue
        if feature_key == "x_l2":
            T = max(1, int(r.get("T", 1)))
            src = r.get("x_l2", {}) or {}
            x = np.asarray([float(src.get(g, 0.0)) / (T if rate_norm else 1.0)
                            for g in l1_ids], np.float32)
        else:
            x = np.asarray([int(r["x"].get(g, 0)) for g in l1_ids], np.int8)
        out.append(SlopeRecord(int(r["step"]), str(r["uid"]), str(r["traj_uid"]), x,
                               float(np.clip(float(r["reward"]) / outcome_max, 0, 1))))
    return out


def _atomic_json(path: str, obj) -> None:
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
