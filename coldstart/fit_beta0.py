#!/usr/bin/env python3
"""Cold start: fit the initial error coefficients beta_hat^(0) and prices w^(1)
(paper Appendix B.3.4 "Cold-Start Fit and Initialization", Table 3).

Groups are (ckpt_tag, task_id): rollouts of one task from one checkpoint.

  --level l2  (ALFWorld, WebShop): pricing classes = L2 classes and L1 fallbacks with
              >= --min-hits verified occurrences and frequency rank in the top
              --top-frac; features x_k = n_k / T; a length covariate T / T_max is fitted
              but never priced; prices w_k = max(-beta_k, 0) sigma_k / max_j (.), with
              sigma_k the population std of x_k over ALL cold-start trajectories.
              binary outcomes: conditional logit + Firth + ridge rho ||beta||^2
              (Eq. (14), zero reference, bounds [-8, 8], starts at zero);
              --y-mode fractional (graded rewards): within-group ridge of Eq. (16)
              with fixed shrinkage --rho-graded.
  --level l1  (Search-based QA): L1 hit indicators, conditional logit + Firth + ridge,
              no length covariate, no feature scaling (sigma_k = 1).

The estimator is the one the online refit uses (diagnosis/slope_tracker.py), cross-checked
against statsmodels ConditionalLogit where it converges (level l1).

  python coldstart/fit_beta0.py --level l2 --rollouts ... --diagnoses .../diagnoses.jsonl \
      --table .../error_table_v1.json --out .../weights_l2_v0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coldstart.common import read_jsonl                                  # noqa: E402
from diagnosis.slope_tracker import (fit_conditional_logit_map,          # noqa: E402
                                     kendall_tau_of_rankings)


def frac_y(t: dict) -> float:
    """Graded outcome z in [0,1] (Appendix B.3.2). WebShop keeps the graded matching
    score in outcome.task_score (outcome.reward is the binarized 10/0 value), so
    task_score wins whenever present; otherwise reward / 10."""
    o = t.get("outcome", {})
    if o.get("task_score") is not None:
        return float(o["task_score"])
    return float(o.get("reward", 0.0)) / 10.0


def build_design(rollouts, diagnoses, l1_ids, y_mode="binary"):
    diag_by_uid = {d["traj_uid"]: d for d in diagnoses}
    X, y, g, T = [], [], [], []
    for t in rollouts:
        d = diag_by_uid.get(t["traj_uid"])
        if d is None:
            continue
        present = {e["l1"] for e in d["diag"]["errors"]}
        X.append([int(l1 in present) for l1 in l1_ids])
        if y_mode == "fractional":
            y.append(frac_y(t))
        else:
            y.append(int(bool(t["outcome"]["success"])))
        g.append(f'{t.get("ckpt_tag", "?")}:{t["task_id"]}')
        _n = len(t.get("steps") or []) or int(t.get("outcome", {}).get("num_steps", 0)) or 1
        T.append(_n / max(1, int(t.get("max_steps", 30))))
    return (np.asarray(X, float), np.asarray(y, float),
            np.asarray(g, dtype=object), np.asarray(T, float))


def informative_only(X, y, g, T, y_mode="binary"):
    keep = np.zeros(len(y), bool)
    for gg in np.unique(g):
        idx = np.where(g == gg)[0]
        if y_mode == "fractional":
            keep[idx] = y[idx].std() > 1e-9
        else:
            keep[idx] = (y[idx].min() < 0.5 <= y[idx].max())
    return X[keep], y[keep], g[keep], T[keep]


# ---------------- graded-outcome estimator (within-group ridge, Eq. (16)
def _demean_within(X, y, g):
    Xc, yc = X.copy(), y.copy()
    for gg in np.unique(g):
        m = g == gg
        Xc[m] -= Xc[m].mean(0)
        yc[m] -= yc[m].mean()
    return Xc, yc


def fit_within_ridge(X, y, g, rho):
    """Eq. (16) with a zero reference: (Xc^T Xc + rho I) beta = Xc^T zc."""
    Xc, yc = _demean_within(X, y, g)
    A = Xc.T @ Xc + rho * np.eye(X.shape[1])
    return np.linalg.solve(A, Xc.T @ yc)


def pairwise_acc_frac(eta, y, g, groups):
    corr = tot = 0
    for gg in groups:
        idx = np.where(g == gg)[0]
        for a_ in range(len(idx)):
            for b_ in range(a_ + 1, len(idx)):
                i, j = idx[a_], idx[b_]
                if abs(y[i] - y[j]) < 1e-9:
                    continue
                tot += 1
                corr += int((eta[i] - eta[j]) * (y[i] - y[j]) > 0)
    return corr / max(1, tot), tot


def fit_fractional(Xk, yk, gk, rhos=(0.003, 0.01, 0.03, 0.1, 0.3)):
    """(--rho-cv only; not the paper's configuration) 5-fold group CV over rho;
    returns (beta, rho*, oos_acc)."""
    rng = np.random.default_rng(0)
    groups = rng.permutation(np.unique(gk))
    folds = np.array_split(groups, 5)
    scores = {r: [] for r in rhos}
    for k in range(5):
        test_g = set(folds[k])
        tr = ~np.isin(gk, list(test_g))
        if tr.sum() < 8 or (~tr).sum() < 2:
            continue
        for r in rhos:
            b = fit_within_ridge(Xk[tr], yk[tr], gk[tr], r)
            acc, n = pairwise_acc_frac(Xk @ b, yk, gk, list(test_g))
            scores[r].append((acc, n))
    def wavg(r):
        s = scores[r]
        return np.average([a for a, n in s], weights=[n for a, n in s]) if s else 0.0
    rho_star = max(rhos, key=wavg)
    return fit_within_ridge(Xk, yk, gk, rho_star), rho_star, float(wavg(rho_star))


def build_design_l2(rollouts, diagnoses, y_mode, min_hits, top_frac):
    """Pricing classes and rate features. Class = 'E1/E1.slug' (or 'E1/_other' when the
    error has no L2, i.e. the L1 fallback). A class qualifies iff total occurrences
    >= min_hits AND its frequency rank is within the top `top_frac` of all classes with
    >= 1 hit. Feature value = occurrences / T (per-step rate, matching RL-time scoring)."""
    import math
    from collections import Counter
    diag_by_uid = {d["traj_uid"]: d for d in diagnoses}
    counts: Counter = Counter()
    per_traj = []
    for t in rollouts:
        d = diag_by_uid.get(t["traj_uid"])
        if d is None:
            continue
        cd: dict = {}
        for e in d["diag"]["errors"]:
            key = f'{e["l1"]}/{e["l2"]}' if e.get("l2") else f'{e["l1"]}/_other'
            cd[key] = cd.get(key, 0) + 1
        counts.update(cd)
        if y_mode == "fractional":
            yv = frac_y(t)
        else:
            yv = int(bool(t["outcome"]["success"]))
        _n = len(t.get("steps") or []) or int(t.get("outcome", {}).get("num_steps", 0)) or 1
        per_traj.append((cd, yv, f'{t.get("ckpt_tag", "?")}:{t["task_id"]}',
                         _n / max(1, int(t.get("max_steps", 30))), max(1, _n)))
    ranked = sorted(counts, key=lambda c: -counts[c])
    top_k = math.ceil(top_frac * len(ranked))
    top_set = set(ranked[:top_k])
    classes = [c for c in ranked if counts[c] >= min_hits and c in top_set]
    X = np.asarray([[cd.get(c, 0) / Tsteps for c in classes]
                    for cd, _, _, _, Tsteps in per_traj], float)
    y = np.asarray([v for _, v, _, _, _ in per_traj], float)
    g = np.asarray([gg for _, _, gg, _, _ in per_traj], dtype=object)
    T = np.asarray([tn for _, _, _, tn, _ in per_traj], float)
    n_support = np.asarray([counts[c] for c in classes], int)
    print(f"[beta0-l2] classes total={len(ranked)} qualified={len(classes)} "
          f"(min_hits={min_hits}, top_frac={top_frac} -> top_k={top_k})")
    return X, y, g, T, classes, n_support


def run_l2(a) -> None:
    """Fit prices over the qualified (frozen) pricing classes on RATE features with
    the length covariate T / T_max (fitted, never priced).
    binary     -> conditional logit + Firth + ridge rho (zero reference, bounds [-8, 8]);
    fractional -> within-group ridge with fixed rho_graded (Eq. (16).
    Prices w_k = max(-beta_k, 0) sigma_k / max_j (.) (Eq. (17)."""
    rollouts = [t for p in a.rollouts for t in read_jsonl(p)]
    diagnoses = read_jsonl(a.diagnoses)
    X, y, g, T, classes, n_support = build_design_l2(
        rollouts, diagnoses, a.y_mode, a.min_hits, a.top_frac)
    Xk, yk, gk, Tk = informative_only(X, y, g, T, a.y_mode)
    n_groups = len(np.unique(gk))
    print(f"[beta0-l2] y_mode={a.y_mode} n={len(y)} informative={len(yk)} groups={n_groups}")

    K = len(classes)
    beta = np.zeros(K)
    info: dict = {}
    beta_T = None
    fit_cols = np.where(Xk.std(0) > 0)[0] if len(yk) else np.array([], int)
    if len(fit_cols) and n_groups >= 10:
        Xf = np.column_stack([Xk[:, fit_cols], Tk])
        if a.y_mode == "fractional":
            if a.rho_cv:
                bf, rho_used, oos = fit_fractional(Xf, yk, gk)
                info.update({"rho_cv": rho_used, "oos_pairwise_acc": round(oos, 4)})
            else:
                rho_used = a.rho_graded
                bf = fit_within_ridge(Xf, yk, gk, rho_used)
            beta[fit_cols] = bf[:-1]
            beta_T = float(bf[-1])
            info.update({"rho": rho_used, "beta_T": beta_T,
                         "estimator": "within_group_ridge_l2_rate"})
            print(f"[beta0-l2] within-group ridge rho={rho_used} beta_T={beta_T:+.3f}")
        else:
            b, info = fit_conditional_logit_map(
                Xf, yk, gk, np.zeros(Xf.shape[1]), rho=a.rho, firth=True)
            beta[fit_cols] = b[:-1]
            beta_T = float(b[-1])
            info = {**(info or {}), "rho": a.rho, "beta_T": beta_T,
                    "estimator": "cond_logit_l2_rate"}
            print(f"[beta0-l2] cond-logit fit ok beta_T={beta_T:+.3f}")
    else:
        info["note"] = "underdetermined: too few informative groups; uniform fallback"

    neg = np.clip(-beta, 0, None) * np.maximum(X.std(0), 1e-9)   # max(-beta,0) * sigma_k
    wmax = neg.max() if neg.max() > 0 else 1.0
    w = neg / wmax
    flags: dict = {c: [] for c in classes}
    for k, c in enumerate(classes):
        if beta[k] > 0:
            flags[c].append("sign_positive")

    out = {"version": 0, "level": "l2", "y_mode": a.y_mode,
           "classes": classes,
           "fitted_on": {"n_traj": int(len(y)), "n_informative": int(len(yk)),
                         "n_groups": int(n_groups), "min_hits": a.min_hits,
                         "top_frac": a.top_frac, **info},
           "beta": {c: float(beta[k]) for k, c in enumerate(classes)},
           "w": {c: float(w[k]) for k, c in enumerate(classes)},
           "n": {c: int(n_support[k]) for k, c in enumerate(classes)},
           "flags": flags}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    order = sorted(classes, key=lambda c: -out["w"][c])
    print("[beta0-l2] top weights:", {c.split("/")[-1][:24]: round(out["w"][c], 3)
                                      for c in order[:8]})
    print(f"[beta0-l2] wrote {a.out} ({K} frozen classes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--diagnoses", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rho", type=float, default=0.5,
                    help="shrinkage of the binary (conditional-logit) fit (paper: 0.5)")
    ap.add_argument("--rho-graded", type=float, default=0.003,
                    help="shrinkage of the graded within-group ridge (paper: 0.003)")
    ap.add_argument("--rho-cv", action="store_true",
                    help="(graded, not the paper's configuration) pick rho by 5-fold group CV")
    ap.add_argument("--min-support", type=int, default=30,
                    help="(level l1) classes below this support are flagged low_support")
    ap.add_argument("--low-support-fallback", action="store_true",
                    help="(level l1, not the paper's configuration) replace the price of "
                         "low_support classes by the mean price of supported classes")
    ap.add_argument("--y-mode", choices=["binary", "fractional"], default="binary",
                    help="binary: y = success; fractional: graded z = task_score (WebShop)")
    ap.add_argument("--level", choices=["l1", "l2"], default="l1",
                    help="l2: pricing classes with rate features (ALFWorld/WebShop); "
                         "l1: L1 hit indicators (Search-based QA)")
    ap.add_argument("--min-hits", type=int, default=10)
    ap.add_argument("--top-frac", type=float, default=0.6)
    a = ap.parse_args()
    if a.level == "l2":
        return run_l2(a)

    table = json.loads(Path(a.table).read_text())
    l1_ids = [x["id"] for x in table["l1"]]
    rollouts = [t for p in a.rollouts for t in read_jsonl(p)]
    diagnoses = read_jsonl(a.diagnoses)
    X, y, g, T = build_design(rollouts, diagnoses, l1_ids, a.y_mode)
    n_support = X.sum(0).astype(int)
    Xk, yk, gk, Tk = informative_only(X, y, g, T, a.y_mode)
    n_groups = len(np.unique(gk))
    print(f"[beta0] y_mode={a.y_mode} n={len(y)} informative={len(yk)} groups={n_groups} "
          f"success_in_informative={float(yk.sum()):.1f}")

    fit_cols = np.where((n_support >= 1) & (Xk.std(0) > 0))[0] if len(yk) else np.array([], int)
    beta = np.zeros(len(l1_ids))
    info = {}
    beta_T = None
    if len(fit_cols) and n_groups >= 10:
        if a.y_mode == "fractional":
            # (not a paper configuration) graded L1 fit with a length covariate
            Xf = np.column_stack([Xk[:, fit_cols], Tk])
            if a.rho_cv:
                bf, rho_star, oos = fit_fractional(Xf, yk, gk)
                info.update({"rho_cv": rho_star, "oos_pairwise_acc": round(oos, 4)})
            else:
                rho_star = a.rho_graded
                bf = fit_within_ridge(Xf, yk, gk, rho_star)
            beta[fit_cols] = bf[:-1]
            beta_T = float(bf[-1])
            info.update({"rho": rho_star, "beta_T": beta_T,
                         "estimator": "within_group_ridge_linear"})
            print(f"[beta0] within-group ridge rho={rho_star} beta_T={beta_T:+.3f}")
            try:                                     # unpenalized OLS cross-check
                Xc, yc = _demean_within(Xf, yk, gk)
                bo, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
                tau = kendall_tau_of_rankings(bo[:-1], bf[:-1])
                info["kendall_tau_vs_ols"] = tau
                print(f"[beta0] OLS cross-check tau={tau}")
            except Exception as exc:                 # noqa: BLE001
                info["ols_error"] = str(exc)
        else:
            b, info = fit_conditional_logit_map(
                Xk[:, fit_cols], yk, gk, np.zeros(len(fit_cols)), rho=a.rho, firth=True)
            beta[fit_cols] = b
            try:
                from statsmodels.discrete.conditional_models import ConditionalLogit
                res = ConditionalLogit(yk, Xk[:, fit_cols], groups=gk).fit(disp=0)
                tau = kendall_tau_of_rankings(np.asarray(res.params), b)
                info["kendall_tau_vs_statsmodels"] = tau
                print(f"[beta0] statsmodels cross-check tau={tau}")
            except Exception as exc:                # noqa: BLE001 (separation etc.)
                info["statsmodels_error"] = str(exc)
    else:
        info["note"] = "underdetermined: too few informative groups; all weights fall back"

    neg = np.clip(-beta, 0, None)                   # Eq. (17) with sigma_k = 1 (level l1)
    if a.y_mode == "fractional" and len(yk):
        neg = neg * np.maximum(X.std(0), 1e-9)
    wmax = neg.max() if neg.max() > 0 else 1.0
    w = neg / wmax
    flags = {s: [] for s in l1_ids}
    supported = n_support >= a.min_support
    for k, s in enumerate(l1_ids):
        if beta[k] > 0:
            flags[s].append("sign_positive")
        if not supported[k]:
            flags[s].append("low_support")          # informational (Eq. (17) is kept)
            if a.low_support_fallback:
                good = w[supported]
                w[k] = float(good.mean()) if len(good) else 0.5

    out = {"version": 0, "y_mode": a.y_mode,
           "fitted_on": {"n_traj": int(len(y)), "n_informative": int(len(yk)),
                         "n_groups": int(n_groups), "rho": a.rho, **info},
           "beta": {s: float(beta[k]) for k, s in enumerate(l1_ids)},
           "w": {s: float(w[k]) for k, s in enumerate(l1_ids)},
           "n": {s: int(n_support[k]) for k, s in enumerate(l1_ids)},
           "flags": flags}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    order = sorted(l1_ids, key=lambda s: -out["w"][s])
    print("[beta0] weights:", {s: round(out["w"][s], 3) for s in order})
    print(f"[beta0] wrote {a.out}")


if __name__ == "__main__":
    main()
