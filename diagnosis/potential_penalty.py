# Conserved step redistribution of the trajectory budget (paper Eq. (25).
# Imported by penalty.py ONLY when algorithm.diag.penalty.mode == "potential" (the config
# name of this redistribution); the legacy trajectory-level mode never loads this module.
from __future__ import annotations

from typing import Dict

import numpy as np

from .detectors import _g


def apply_potential(data, pen_row: np.ndarray, traj: np.ndarray, pcfg,
                    reward_tensor) -> Dict[str, float]:
    """Split each trajectory's budget P = pen_row (constant within the trajectory)
    across its steps in proportion to the localization weights diag_step_w:
    delta_t = P * h_t / sum_r h_r, with sum_t delta_t = P exactly (hard assert). When no
    step has positive weight, the whole budget goes to the last active step. Per-step
    amounts that do not conserve P (e.g. delta_t = lambda * w_t) are deliberately not
    offered: they would couple the total to the number of flagged steps, hence to T.
    delta_t is subtracted from the episode score E = R_out - delta_t and from the
    step-channel return Z~ = Z_env - delta_t (Eq. (27)."""
    pot = _g(pcfg, "potential", {})
    sa = _g(pcfg, "step_attribution", {})
    write_ep = bool(_g(pot, "write_episode_channel", True))
    write_step = bool(_g(pot, "write_step_channel", True)) \
        and "step_rewards" in data.batch.keys()
    unloc = str(_g(sa, "unlocalizable", "trajectory_tail"))
    w_row = data.non_tensor_batch["diag_step_w"].astype(np.float32)
    sidx = data.non_tensor_batch["diag_step_idx"].astype(np.int64)
    delta = np.zeros(len(traj), np.float32)
    traj_rows: Dict[object, list] = {}
    for i in range(len(traj)):
        traj_rows.setdefault(traj[i], []).append(i)
    tail_cnt = 0
    loc_pen = tot_pen = 0.0
    steps_pen = []
    for tu, rows in traj_rows.items():
        P = float(pen_row[rows[0]])
        tot_pen += abs(P)
        if abs(P) < 1e-12:
            continue
        wsum = float(sum(w_row[r] for r in rows))
        if wsum > 1e-9:
            for r in rows:
                delta[r] = P * float(w_row[r]) / wsum
            loc_pen += abs(P)
            steps_pen.append(int(sum(1 for r in rows if w_row[r] > 0)))
        else:                                     # nothing localizable in this traj
            tail_cnt += 1
            if unloc == "trajectory_tail":
                r_last = max(rows, key=lambda r: int(sidx[r]))
                delta[r_last] = P
            # unloc == "drop": delta stays 0 for the whole trajectory
    if bool(_g(sa, "assert_sum_conserved", True)):
        for tu, rows in traj_rows.items():
            P = float(pen_row[rows[0]])
            wsum = float(sum(w_row[r] for r in rows))
            if wsum <= 1e-9 and unloc == "drop":
                continue                           # intentional zeroing
            s_delta = float(sum(delta[r] for r in rows))
            assert abs(s_delta - P) < 1e-4, \
                f"penalty not conserved traj={tu}: Σδ={s_delta:.6f} != P={P:.6f} (invariant P1 violated)"
    for i in range(len(data)):
        item = data[i]
        prompt_length = item.batch["prompts"].shape[-1]
        valid_response_length = item.batch["attention_mask"][prompt_length:].sum()
        if write_ep:
            reward_tensor[i, valid_response_length - 1] -= float(delta[i])
        if write_step:
            data.batch["step_rewards"][i] -= float(delta[i])
    n_traj = max(1, len(traj_rows))
    return {
        "diag/pen_mode_potential": 1.0,
        "diag/pen_localized_frac": loc_pen / tot_pen if tot_pen > 0 else 0.0,
        "diag/pen_tail_fallback_frac": tail_cnt / n_traj,
        "diag/pen_steps_per_traj": float(np.mean(steps_pen)) if steps_pen else 0.0,
    }
