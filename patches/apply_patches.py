#!/usr/bin/env python3
"""Idempotent patcher: wires the FAULT diagnosis package into the base trainer (framework/).

Every insertion is tagged with a unique DIAG-PATCH marker, so re-running is a no-op;
--check reports the status of every hook without writing. To revert, restore the patched
files from an unpatched copy of framework/.

Core hooks (wire the method into the trainer):
  H1  agent_system/multi_turn_rollout/rollout_loop.py  diagnose_and_annotate after rollout
  H2  verl/trainer/ppo/ray_trainer.py  init_workers: build DiagnosisEngine + DiagnosisLoops
  H3  verl/trainer/ppo/ray_trainer.py  fit(): apply_diagnosis_penalty before the KL branch
  H4  verl/trainer/ppo/ray_trainer.py  fit(): online price refit + metrics + state save
  H5  verl/trainer/config/ppo_trainer.yaml  algorithm.diag config block (from diag_block.yaml)
  E3  agent_system/multi_turn_rollout/utils.py  dynamic-bsz micro-size fallback

ALFWorld hook:
  E1  agent_system/environments/env_package/alfworld/envs.py
      deterministic exact-once evaluation (every unseen task played once, in sorted order;
      gated by $ALFWORLD_EVAL_EXACT_ONCE=1, off by default)

Usage:
  python3 patches/apply_patches.py --framework-root framework [--check]
"""

import argparse
import sys
from pathlib import Path

MARK = "DIAG-PATCH"
HERE = Path(__file__).resolve().parent


def patch(path: Path, anchor: str, insert: str, where: str, check: bool, tag: str) -> str:
    """Anchor-based insert/replace. `tag`'s first token forms the idempotency marker,
    which MUST appear in `insert`. where in {before, after, replace}."""
    text = path.read_text()
    marker = f"{MARK} {tag.split()[0]}"
    assert marker in insert, f"insert for {tag} must contain its marker {marker!r}"
    if marker in text:
        return f"already applied: {tag}"
    n = text.count(anchor)
    if n != 1:
        return f"FAILED (anchor x{n}): {tag}"
    if check:
        return f"ready: {tag}"
    if where == "before":
        new = text.replace(anchor, insert + anchor)
    elif where == "after":
        new = text.replace(anchor, anchor + insert)
    else:  # replace
        new = text.replace(anchor, insert)
    path.write_text(new)
    return f"applied: {tag}"


def core_patches(root: Path, check: bool) -> list:
    results = []

    # ---------------- H1: rollout_loop hook ----------------
    rl = root / "agent_system/multi_turn_rollout/rollout_loop.py"
    h1_anchor = ("        return total_batch_list, episode_rewards, episode_lengths, "
                 "success, traj_uid, tool_callings\n")
    h1_insert = f"""        # {MARK} H1: diagnosis — annotate step dicts with the per-step severity S
        if getattr(self, "diag_engine", None) is not None and phase == "train":
            try:
                self.diag_engine.diagnose_and_annotate(
                    total_batch_list=total_batch_list, total_infos=total_infos,
                    episode_rewards=episode_rewards, episode_lengths=episode_lengths,
                    success=success, traj_uid=traj_uid, uid_batch=uid_batch, envs=envs,
                    actor_rollout_wg=actor_rollout_wg, collector=self,
                    global_step=int(global_step or 0),
                )
            except Exception:
                import logging as _logging
                _logging.getLogger(__name__).exception(
                    "diagnosis failed; this step continues without diag_S")
"""
    results.append(patch(rl, h1_anchor, h1_insert, "before", check, "H1 rollout hook"))

    # ---------------- H2: init_workers engine construction ----------------
    rt = root / "verl/trainer/ppo/ray_trainer.py"
    h2_anchor = ('        self.actor_rollout_wg = all_wg["actor_rollout"]\n'
                 "        self.actor_rollout_wg.init_model()\n")
    h2_insert = f"""
        # {MARK} H2: diagnosis engine + loops
        self.diag_engine = None
        self.diag_loops = None
        _diag_cfg = self.config.algorithm.get("diag", None)
        if _diag_cfg is not None and _diag_cfg.get("enable", False):
            from agent_system.diagnosis import DiagnosisEngine
            from agent_system.diagnosis.loops import DiagnosisLoops
            self.diag_engine = DiagnosisEngine(config=self.config, tokenizer=self.tokenizer)
            self.traj_collector.diag_engine = self.diag_engine
            self.diag_loops = DiagnosisLoops(self.config, self.diag_engine)
"""
    results.append(patch(rt, h2_anchor, h2_insert, "after", check, "H2 engine init"))

    # ---------------- H3: penalty before KL ----------------
    h3_anchor = "                        # compute rewards. apply_kl_penalty if available\n"
    h3_insert = f"""                        # {MARK} H3: diagnosis penalty  R = R_out - lambda_t * S
                        if getattr(self, "diag_engine", None) is not None \\
                                and self.config.algorithm.diag.penalty.get("enable", True):
                            from agent_system.diagnosis import apply_diagnosis_penalty as _adp
                            _lam = self.diag_engine.lambda_at(self.global_steps, self.total_training_steps)
                            if getattr(self, "diag_loops", None) is not None and self.diag_loops.penalty_paused:
                                _lam = 0.0
                            batch, _diag_pen_m = _adp(batch, lam=_lam, cfg=self.config.algorithm.diag)
                            metrics.update(_diag_pen_m)
                            self._diag_lambda_t = _lam

"""
    results.append(patch(rt, h3_anchor, h3_insert, "before", check, "H3 penalty"))

    # ---------------- H4: loops.on_step_end ----------------
    h4_anchor = "                # training metrics\n"
    h4_insert = f"""                # {MARK} H4: diagnosis loops (slope refit, table growth, monitors)
                if getattr(self, "diag_loops", None) is not None:
                    if not getattr(self, "_diag_state_load_attempted", False):
                        self._diag_state_load_attempted = True
                        if int(self.global_steps) > 1:
                            import glob as _glob
                            _c = sorted(
                                _glob.glob(os.path.join(self.config.trainer.default_local_dir,
                                                        "global_step_*", "diagnosis")),
                                key=lambda p: int(p.split("global_step_")[-1].split(os.sep)[0]))
                            if _c:
                                self.diag_loops.load(os.path.dirname(_c[-1]))
                    metrics.update(self.diag_loops.on_step_end(
                        int(self.global_steps),
                        val_success_rate=metrics.get("val/success_rate"),
                        lambda_t=float(getattr(self, "_diag_lambda_t", 0.0))))
                    metrics.update(self.diag_engine.pop_step_metrics())
                    if self.config.trainer.save_freq > 0 and (
                            is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        self.diag_loops.save(os.path.join(
                            self.config.trainer.default_local_dir,
                            f"global_step_{{self.global_steps}}"))

"""
    results.append(patch(rt, h4_anchor, h4_insert, "before", check, "H4 loops"))

    # ---------------- H5: yaml diag block (from fragment) ----------------
    yml = root / "verl/trainer/config/ppo_trainer.yaml"
    h5_anchor = "  norm_adv_by_std_in_grpo: True\n"
    h5_insert = (HERE / "diag_block.yaml").read_text()
    assert f"{MARK} H5" in h5_insert, "diag_block.yaml must carry its H5 marker"
    results.append(patch(yml, h5_anchor, h5_insert, "after", check, "H5 yaml"))

    # ---------------- E3: dynamic-bsz micro-size fallback ----------------
    ut = root / "agent_system/multi_turn_rollout/utils.py"
    e3_anchor = ("        size_divisor_actor = config.actor_rollout_ref.actor."
                 "ppo_micro_batch_size_per_gpu * world_size\n")
    e3_insert = (
        "        _mb = config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu\n"
        f"        # {MARK} E3: with use_dynamic_bsz=True the micro size is None -> divisor\n"
        "        # falls back to the mini batch size (same rule as the multimodal branch)\n"
        "        size_divisor_actor = (_mb * world_size) if _mb else "
        "config.actor_rollout_ref.actor.ppo_mini_batch_size\n")
    results.append(patch(ut, e3_anchor, e3_insert, "replace", check, "E3 dynamic-bsz"))

    return results


def alfworld_patches(root: Path, check: bool) -> list:
    results = []
    af = root / "agent_system/environments/env_package/alfworld/envs.py"

    # E1A: AlfworldWorker.__init__ gains game_override
    e1a_anchor = ("    def __init__(self, config, seed, base_env):\n"
                  "        self.env = base_env.init_env(batch_size=1)  "
                  "# Each worker holds only one sub-environment\n")
    e1a_insert = (
        "    def __init__(self, config, seed, base_env, game_override=None):\n"
        f"        # {MARK} E1A: when set, restrict this worker to exactly one game.\n"
        "        if game_override is not None:\n"
        "            base_env.game_files = [game_override]\n"
        "        self.env = base_env.init_env(batch_size=1)  "
        "# Each worker holds only one sub-environment\n")
    results.append(patch(af, e1a_anchor, e1a_insert, "replace", check, "E1A worker signature"))

    # E1B: exact-once assignment block (inserted before the Ray-actor loop)
    e1b_anchor = "        # Create Ray remote actors instead of processes\n"
    e1b_insert = (
        f"        # {MARK} E1B: deterministic exact-once eval assignment.\n"
        "        # Default OFF -- with ALFWORLD_EVAL_EXACT_ONCE unset, behaviour is byte-identical\n"
        "        # (game_override stays None for every worker). When \"1\" and this is an eval env,\n"
        "        # worker i plays sorted(game_files)[i] exactly once; path-sorting makes the exam\n"
        "        # independent of filesystem order / machine. The upstream default is sample-with-\n"
        "        # replacement (each worker shuffles the pool and takes the head).\n"
        "        exact_once = (not is_train) and os.environ.get(\"ALFWORLD_EVAL_EXACT_ONCE\") == \"1\"\n"
        "        gf_sorted = None\n"
        "        if exact_once:\n"
        "            gf_sorted = sorted(base_env.game_files)\n"
        "            assert self.group_n == 1, \\\n"
        "                f\"exact-once eval requires group_n=1, got {self.group_n}\"\n"
        "            assert self.num_processes == len(gf_sorted), \\\n"
        "                f\"exact-once eval requires val_batch == pool size: "
        "{self.num_processes} != {len(gf_sorted)}\"\n\n")
    results.append(patch(af, e1b_anchor, e1b_insert, "before", check, "E1B exact-once block"))

    # E1C: pass game_override into the worker
    e1c_anchor = ("            worker = env_worker.remote(config, seed + (i // self.group_n), "
                  "base_env)\n")
    e1c_insert = (
        f"            override = gf_sorted[i] if exact_once else None  # {MARK} E1C\n"
        "            worker = env_worker.remote(config, seed + (i // self.group_n), base_env,\n"
        "                                       game_override=override)\n")
    results.append(patch(af, e1c_anchor, e1c_insert, "replace", check, "E1C worker spawn"))

    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework-root", required=True)
    ap.add_argument("--benchmark", choices=["alfworld"], default="alfworld",
                    help="kept for compatibility; only ALFWorld is shipped in this release")
    ap.add_argument("--check", action="store_true", help="report status without writing")
    a = ap.parse_args()
    root = Path(a.framework_root).expanduser()

    ok = True
    for patch_set in (core_patches, alfworld_patches):
        for r in patch_set(root, a.check):
            print(r, flush=True)      # print as we go, so a failure still shows what was applied
            if r.startswith("FAILED"):
                ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
