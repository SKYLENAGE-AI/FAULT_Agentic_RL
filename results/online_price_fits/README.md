# Raw online price fits (ALFWorld, Qwen3-4B-Instruct-2507)

These are the raw refit snapshots behind Appendix E.3 ("Initial Prices and Online Price
Dynamics"), Figures 14, 15 and 16.
Each run has 14 refits, at updates 30, 40, ..., 160 (`slope_v0001.json` ... `slope_v0014.json`),
written by `diagnosis/slope_tracker.py` (`SlopeTracker.export`).

| Directory | Run in the paper | Prices deployed? |
|---|---|---|
| `fault/` | FAULT, the full method in Appendix E.3 | yes |
| `wo_online_pricing/` | w/o online pricing (frozen-price variant, Table 4) | no: refits are recorded, cold-start prices stay in force |
| `grpo_diag_sft/` | GRPO (diag-SFT) | no: monitoring only |
| `gigpo_diag_sft/` | GiGPO (diag-SFT) | no: monitoring only |
| `grpo_step_penalty/` | GRPO + step penalty (fifth reference in Figure 16) | yes |

All five runs start from the same cold-start fit, `assets/alfworld/4b/weights_l2_v0.json`,
whose non-positive part is the fixed anchor beta^(0) = min(beta_hat^(0), 0).

## Fields

| Field | Meaning |
|---|---|
| `global_step` | update u after which the refit ran; its prices take effect from update u + 1 |
| `l1_ids` | the 20 pricing classes (key `L1/L2`, or `L1/_other` for the L1 fallback) |
| `beta_fit` | raw coefficients of this refit (`null` = class not fitted) |
| `beta_ema` | sign-gated moving average of Eq. (20): 0.7 x previous + 0.3 x new fit, only when the new fit is <= 0 |
| `weights` | prices w_k = max(-beta_ema_k, 0) / max_j max(-beta_ema_j, 0) (Eq. (17) with sigma_k = 1) |
| `active`, `counts` | classes with >= 30 non-zero records in the 50-update window, and those record counts |
| `sign_alarm` | the new fit was positive, so the previous value was kept |
| `model` | `cond_logit_map` (accepted binary fit) or `no_fit` |
| `n_records`, `n_groups_used`, `n_success` | window size, informative groups and their successes |
| `rho` | shrinkage rho_u at this update |
| `kendall_tau`, `converged_rank`, `converged_numeric`, `numeric_ok` | monitoring statistics (not used by the method) |
| `notes` | solver information (`fit_info`) or the reason a class/fit was skipped |
