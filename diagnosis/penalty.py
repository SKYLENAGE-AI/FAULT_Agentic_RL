# Budget and penalty application (mirrors the base trainer's apply_invalid_action_penalty).
# Hooked into ray_trainer.fit() right after apply_invalid_action_penalty and before
# the KL branch, so token_level_scores already carry the episode return.
#
# The paper's budget is P = min(lambda_u * S, eta * Delta R) (Eq. (23), redistributed over
# steps by potential_penalty.apply_potential (penalty.mode=potential).
#
# Switches that are NOT used in the paper (default OFF):
#   penalty.fail_only     successful trajectories are never penalized — removes
#                              the ramp-phase "dirty success" suppression.
#   penalty.rescue_scale  in zero-variance groups (all-fail / all-win) replace
#                              lam*S with a within-group z-score of S scaled to this
#                              amplitude, so the rescue signal is commensurate with the
#                              outcome signal instead of a negligible gradient share.
# The cap itself (penalty.enforce_max_ratio, default True) is part of the method; setting
# it to False only warns when lam*S exceeds eta*Delta R ("w/o online pricing" ablation,
# which also removes the cap).
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def compute_penalties(S: np.ndarray, ep: np.ndarray, uid: np.ndarray, traj: np.ndarray,
                      lam: float, fail_only: bool, rescue_scale: float,
                      rescue_clip: float = 2.0, pen_cap: float = 0.0):
    """Per-row penalty vector (subtracted from the last response token).

    Base: lam * S, capped at pen_cap when pen_cap > 0. fail_only zeroes it for
    successful trajectories. rescue_scale overrides it inside zero-variance groups
    with rescue_scale * clip(z(S), ±clip) (mean-zero within the group, so clean
    failures get a positive boost and dirty ones a deficit of the SAME magnitude
    class as the outcome signal).
    Ordering safety: with rescue_scale=1.5, max |pen| = 3.0 < outcome gap 10, so a
    boosted clean failure (max +3.0) still ranks below any success (min 10-3=7).
    The pen_cap route is the same guarantee for the lam*S term itself; the rescue
    override is deliberately NOT capped, since it is already bounded by
    rescue_scale*rescue_clip."""
    pen = lam * S.astype(np.float32).copy()
    if pen_cap > 0:
        pen = np.minimum(pen, np.float32(pen_cap))
    if fail_only:
        pen[ep > 0] = 0.0
    n_rescued_groups = 0
    if rescue_scale > 0:
        uniq_traj, first_idx = np.unique(traj, return_index=True)
        t_uid = uid[first_idx]
        t_S = S[first_idx].astype(np.float32)
        t_win = ep[first_idx] > 0
        pen_by_traj = {}
        for g in np.unique(t_uid):
            sel = t_uid == g
            if sel.sum() < 2:
                continue
            wins = t_win[sel]
            if wins.min() != wins.max():
                continue                      # mixed group: outcome signal handles it
            if fail_only and wins[0]:
                continue                      # all-win groups stay unpenalized
            Ss = t_S[sel]
            sd = float(Ss.std())
            if sd < 1e-6:
                continue                      # S flat: nothing to rescue with
            z = np.clip((Ss - Ss.mean()) / sd, -rescue_clip, rescue_clip)
            for tu, zi in zip(uniq_traj[sel], z):
                pen_by_traj[tu] = float(rescue_scale) * float(zi)
            n_rescued_groups += 1
        if pen_by_traj:
            for i in range(len(traj)):
                p = pen_by_traj.get(traj[i])
                if p is not None:
                    pen[i] = p
    return pen, n_rescued_groups


def apply_diagnosis_penalty(data, lam: float, cfg) -> Tuple[object, Dict[str, float]]:
    """Subtract the per-trajectory penalty at the last valid response token of EVERY
    step sample (EpisodeRewardManager copies the episode return to that token, so each
    step sample's GRPO score becomes R_out - pen). Also shifts GiGPO step_rewards
    when present and enabled."""
    if "diag_S" not in data.non_tensor_batch:
        return data, {"diag/penalty_applied": 0.0}
    S = data.non_tensor_batch["diag_S"].astype(np.float32)
    ep = data.non_tensor_batch["episode_rewards"].astype(np.float32)
    uid = data.non_tensor_batch["uid"]
    traj = data.non_tensor_batch["traj_uid"]
    pcfg = _g(cfg, "penalty", {})
    fail_only = bool(_g(pcfg, "fail_only", False))
    rescue_scale = float(_g(pcfg, "rescue_scale", 0.0))
    gap = float(_g(pcfg, "outcome_gap", 10.0))
    ratio = float(_g(pcfg, "max_ratio_to_outcome_gap", 0.9))
    pen_cap = ratio * gap if bool(_g(pcfg, "enforce_max_ratio", True)) else 0.0

    pen_row, n_rescued = compute_penalties(S, ep, uid, traj, float(lam),
                                           fail_only, rescue_scale, pen_cap=pen_cap)

    reward_tensor = data.batch["token_level_scores"]
    mode = str(_g(pcfg, "mode", "trajectory"))
    pot_metrics: Dict[str, float] = {}
    if mode == "potential" and "diag_step_w" in data.non_tensor_batch:
        # conserved step redistribution (the paper's method) lives in its own file
        # (diagnosis/potential_penalty.py); the legacy trajectory mode takes the else
        # branch below and charges the whole budget at every step sample.
        from .potential_penalty import apply_potential
        pot_metrics = apply_potential(data, pen_row, traj, pcfg, reward_tensor)
    else:
        apply_step = bool(_g(pcfg, "apply_to_step_rewards", False)) \
            and "step_rewards" in data.batch.keys()
        for i in range(len(data)):
            item = data[i]
            prompt_length = item.batch["prompts"].shape[-1]
            valid_response_length = item.batch["attention_mask"][prompt_length:].sum()
            reward_tensor[i, valid_response_length - 1] -= float(pen_row[i])
            if apply_step:
                data.batch["step_rewards"][i] -= float(pen_row[i])

    # metrics on unique trajectories
    _, uidx = np.unique(traj, return_index=True)
    S_u = S[uidx]
    P_u = pen_row[uidx]
    R_u = ep[uidx]
    st = data.non_tensor_batch["diag_status"][uidx] if "diag_status" in data.non_tensor_batch \
        else np.array(["?"] * len(uidx))
    m: Dict[str, float] = {
        "diag/lambda": float(lam),
        "diag/penalty_mean": float(np.abs(P_u).mean()) if len(P_u) else 0.0,
        "diag/penalty_max_abs": float(np.abs(P_u).max()) if len(P_u) else 0.0,
        "diag/lambda_S_max": float(lam * S_u.max()) if len(S_u) else 0.0,
        "diag/penalty_applied": 1.0,
        "diag/fail_only": float(fail_only),
        "diag/rescue_scale": float(rescue_scale),
        "diag/rescued_groups": float(n_rescued),
        # pen_cap>0 => how much of the raw lam*S tail the cap actually bit into.
        # Read it together with diag/penalty_max_abs: once the cap is on the latter
        # pins to pen_cap and stops reporting the underlying pressure.
        "diag/pen_cap": float(pen_cap),
        "diag/pen_capped_frac": (float(np.mean(float(lam) * S_u >= pen_cap))
                                 if (pen_cap > 0 and len(S_u)) else 0.0),
    }
    m.update(pot_metrics)
    if mode == "potential":
        # monitoring only: mean/std of the rate-form score S at termination
        m["diag/phi_terminal_mean"] = float(-S_u.mean()) if len(S_u) else 0.0
        m["diag/phi_terminal_std"] = float(S_u.std()) if len(S_u) else 0.0
        m["diag/errrate_at_stop"] = float(S_u.mean()) if len(S_u) else 0.0
    for k in np.unique(st):
        m[f"diag/status_frac_batch/{k}"] = float(np.mean(st == k))

    # zero-variance groups un-flattened by the penalty (the '0->1 gap' mechanism)
    uid_u = uid[uidx]
    zv = zv_var = 0
    for g in np.unique(uid_u):
        sel = uid_u == g
        if sel.sum() > 1 and np.ptp(R_u[sel]) == 0:
            zv += 1
            zv_var += int(np.ptp(P_u[sel]) > 1e-9)
    m["diag/zero_var_groups_frac"] = zv / max(1, len(np.unique(uid_u)))
    m["diag/zero_var_groups_unflattened_frac"] = zv_var / max(1, zv)

    # Warn on the RAW lam*S, not on the capped pen: with enforce_max_ratio on, |pen|
    # pins to exactly ratio*gap and a >= test on it would fire every single step.
    # diag/lambda_S_warn therefore keeps one meaning across arms — "the ordering
    # invariant is actually at risk" — while pen_capped_frac carries the raw pressure.
    raw_max = float(lam) * float(S_u.max()) if len(S_u) else 0.0
    if raw_max >= ratio * gap:
        if pen_cap > 0:
            print(f"[diag] max lam*S={raw_max:.2f} >= {ratio * gap:.2f}, capped "
                  f"(enforce_max_ratio=True); ordering invariant held")
        else:
            print(f"[diag] WARNING max|pen|={raw_max:.2f} approaches outcome gap {gap}; "
                  f"a dirty success could rank below a clean failure")
            m["diag/lambda_S_warn"] = 1.0
    return data, m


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
