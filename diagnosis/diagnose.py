# The diagnosis engine (online self-diagnosis, verification, gate, trajectory score).
# Runs in the driver process, called from TrajectoryCollector.vanilla_multi_turn_loop
# right after success_evaluator (see patches/apply_patches.py). Never adds samples to
# the training batch: diagnosis generations are decoded and discarded.
from __future__ import annotations

import json
import os
import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np

from .prompts import (Episode, StepRecord, ErrorTable, build_diag_messages,
                      _cfg_get as cfg_get, cfg_as_dict)
from .verify import (extract_json_object, normalize_diag, verify_diag, vote_l1,
                     votes_needed, vote_dominant, outcome_agreement)
from .detectors import run_detectors, is_failure_feedback, think_ratio
from .score import (WeightTable, FallbackState, s_llm, s_prog, combine, lambda_at,
                    s_llm_l2, load_frozen_classes)


def flatten_messages(messages: List[Dict[str, str]]) -> str:
    """Deterministic single-text form of (system, user) for the policy-vLLM path.
    Cold-start SFT MUST use this same function so RL-time prompts are byte-identical."""
    parts = []
    for m in messages:
        if m["role"] == "system":
            parts.append(m["content"])
        else:
            parts.append(m["content"])
    return "\n\n".join(parts)


class DiagnosisEngine:
    """Per-step: build episodes -> rule detectors -> self-diagnosis (policy vLLM; a
    frontier/judge endpoint, prog-only or dry are non-paper backends) -> verify + gate ->
    trajectory score S (Eq. (21); the paper configs use score.prog_weight=0, so
    S = S_llm) -> write diag_* scalars into every step dict -> keep records for the online
    price refit (loop B) and off_table entries for monitoring (loop C, frozen in the paper)."""

    PROG_KEYS = ("verbatim_retry", "invalid_action", "ping_pong_loop", "timeout_no_commit")

    def __init__(self, config, tokenizer):
        self.config = config
        self.cfg = config.algorithm.diag
        self.tok = tokenizer
        self.env = self._resolve_env()
        self.table = ErrorTable(str(self.cfg.table_path))
        sc = cfg_get(self.cfg, "score", {})
        # level=l2 (ALFWorld/WebShop): the price table is keyed by the FROZEN pricing
        # classes C = {c_1..c_K} carried in the weights file ("classes"); level=l1
        # (Search-based QA): L1 hit indicators, keyed by the table's L1 ids.
        self.score_level = str(cfg_get(sc, "level", "l1"))
        _wpath = cfg_get(self.cfg, "weights_path", None)
        _keys = self.table.l1_ids
        if self.score_level == "l2" and _wpath:
            _frozen = load_frozen_classes(str(_wpath))
            if not _frozen:
                # Fail loudly: silently falling back to L1 scoring would run a different
                # method (no rates, no first-error boost) than the one configured.
                raise ValueError(
                    f"score.level=l2 needs a pricing-class weights file with a 'classes' list "
                    f"(coldstart/fit_beta0.py --level l2); got {_wpath}")
            _keys = _frozen
        self.weights = WeightTable(_keys, _wpath,
                                   mode=str(cfg_get(cfg_get(self.cfg, "weights", {}), "mode", "table")))
        self.fallback = FallbackState(ema=float(cfg_get(sc, "fallback_ema", 0.9)),
                                      default_fail=float(cfg_get(sc, "default_fail_S_llm", 0.5)))
        # penalty.mode=potential (the conserved step redistribution of the paper) is the
        # ONLY mode that activates step localization (diagnosis/step_attrib.py); the legacy
        # trajectory mode broadcasts the budget and never computes step weights.
        self._step_attrib_on = str(cfg_get(cfg_get(self.cfg, "penalty", {}),
                                           "mode", "trajectory")) == "potential"
        self.records: deque = deque(maxlen=512)        # (global_step, [record dicts]) for loop B
        self.offtable_hist: deque = deque(maxlen=64)   # (global_step, rate)
        self._offtable_pool: deque = deque(maxlen=2000)
        self._metrics: Dict[str, float] = {}
        self.last_step_stats: Optional[dict] = None    # consumed by loops/monitors
        dump = cfg_get(self.cfg, "dump_dir", None)
        self.dump_dir = str(dump) if dump else os.path.join(
            str(config.trainer.default_local_dir), "diag")
        os.makedirs(os.path.join(self.dump_dir, "records"), exist_ok=True)
        os.makedirs(os.path.join(self.dump_dir, "offtable"), exist_ok=True)
        pl = cfg_get(self.cfg, "placebo", {})
        self._placebo_kind = str(cfg_get(pl, "kind", "none"))
        self._placebo_seed = int(cfg_get(pl, "seed", 0))
        self._frontier = None
        if str(self.cfg.backend) == "frontier":
            self._frontier = _FrontierClient(cfg_get(self.cfg, "frontier", {}))

    # ------------------------------------------------------------------ env
    def _resolve_env(self) -> str:
        adapter = str(cfg_get(self.cfg, "env_adapter", "auto"))
        if adapter != "auto":
            return adapter
        name = str(self.config.env.env_name).lower()
        if "appworld" in name:
            return "appworld"
        if "webshop" in name:
            return "webshop"
        return "alfworld"

    def _max_steps_effective(self) -> int:
        return int(self.config.env.max_steps)

    # ------------------------------------------------ (a) episode construction
    def build_episodes(self, total_batch_list, total_infos, episode_rewards,
                       episode_lengths, success, traj_uid, uid_batch, envs) -> List[Episode]:
        memory = getattr(envs, "memory", None)   # SimpleMemory: memory[i][k] = {'text_obs','action'}
        tasks = getattr(envs, "tasks", None)
        max_steps = self._max_steps_effective()
        eps: List[Episode] = []
        for i, steps_i in enumerate(total_batch_list):
            recs: List[StepRecord] = []
            k_active = 0
            for k, st in enumerate(steps_i):
                if not bool(st["active_masks"]):
                    continue
                resp = self.tok.decode(st["responses"], skip_special_tokens=True)
                info = total_infos[i][k] if k < len(total_infos[i]) else {}
                if memory is not None and i < len(memory) and k < len(memory[i]):
                    if self.env == "search_qa":
                        # SearchMemory stores {'search','information'} (not
                        # {'text_obs','action'}); the issued query is the action.
                        action = _as_text(memory[i][k].get("search"))
                    else:
                        action = _as_text(memory[i][k].get("action"))
                else:
                    action = ""
                if self.env == "alfworld":
                    obs_after = _as_text(info.get("observation_text", ""))
                elif self.env == "webshop":
                    # webshop SimpleMemory stores the PRE-decision observation per
                    # step, so the post-action page is the NEXT active step's
                    # anchor_obs; the final step has no recorded successor page.
                    nxt = steps_i[k + 1] if k + 1 < len(steps_i) else None
                    if nxt is not None and bool(nxt.get("active_masks")):
                        obs_after = _as_text(nxt.get("anchor_obs", ""))
                    else:
                        obs_after = ""
                elif self.env == "search_qa":
                    # SearchMemory stores the retrieved passages under 'information'
                    # as the post-action observation.
                    if memory is not None and i < len(memory) and k < len(memory[i]):
                        obs_after = _as_text(memory[i][k].get("information"))
                    else:
                        obs_after = ""
                else:  # appworld: memory stores the post-execution result
                    if memory is not None and i < len(memory) and k < len(memory[i]):
                        obs_after = _as_text(memory[i][k].get("text_obs"))
                    elif k + 1 < len(steps_i):
                        obs_after = _as_text(steps_i[k + 1].get("anchor_obs", ""))
                    else:
                        obs_after = ""
                # webshop env_invalid == unchanged page, so is_failure_feedback needs
                # obs_before (this step's pre-decision page); alfworld/appworld ignore it.
                obs_before = _as_text(st.get("anchor_obs", ""))
                recs.append(StepRecord(
                    idx=k_active + 1, obs_before=obs_before,
                    response=resp, action=action, obs_after=obs_after,
                    is_valid=bool(st.get("is_action_valid", True)),
                    env_invalid=is_failure_feedback(self.env, obs_after, obs_before),
                    reward=float(st.get("rewards", 0.0))))
                k_active += 1
            if k_active != int(episode_lengths[i]):
                # tolerate but record: memory/step bookkeeping drift is a data bug upstream
                self._metrics["diag/episode_len_mismatch"] = \
                    self._metrics.get("diag/episode_len_mismatch", 0.0) + 1.0
            won = float(success["success_rate"][i]) if success and "success_rate" in success \
                else float(episode_rewards[i] > 0)
            eps.append(Episode(
                traj_uid=str(traj_uid[i]), uid=str(uid_batch[i]), env=self.env,
                task=str(tasks[i]) if tasks is not None and i < len(tasks) else "",
                steps=recs, outcome=int(won >= 1.0), reward=float(episode_rewards[i]),
                length=k_active, max_steps=max_steps))
        return eps

    # -------------------------------------------- (b) generation, per backend
    def _generate_with_policy(self, collector, actor_rollout_wg, messages_list):
        from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
        n = int(cfg_get(self.cfg, "n_samples", 3))
        texts_flat = [flatten_messages(m) for m in messages_list]
        rep = [t for t in texts_flat for _ in range(n)]   # sample j of traj i at i*n+j
        meta = {
            "eos_token_id": self.tok.eos_token_id, "pad_token_id": self.tok.pad_token_id,
            "recompute_log_prob": False, "do_sample": True, "validate": False,
            "sampling_params": {
                "n": 1,
                "temperature": float(cfg_get(self.cfg, "temperature", 0.7)),
                "top_p": float(cfg_get(self.cfg, "top_p", 1.0)),
                "top_k": -1,
                "max_tokens": int(cfg_get(self.cfg, "max_completion_tokens", 1024)),
            },
        }
        prompt_batch = collector.build_prompt_batch(
            obs_contents=rep, data_sources=[None] * len(rep), meta_info=meta,
            max_prompt_length=int(cfg_get(self.cfg, "context_length", 16384)))
        gen_meta = dict(prompt_batch.meta_info or {})
        gen_in = prompt_batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"],
                                  non_tensor_batch_keys=["raw_prompt_ids"])
        gen_in.meta_info = gen_meta
        padded, pad = pad_dataproto_to_divisor(gen_in, actor_rollout_wg.world_size)
        out = unpad_dataproto(actor_rollout_wg.generate_sequences(padded), pad_size=pad)
        resp = out.batch["responses"].detach().cpu()
        L = resp.size(1)
        rmask = out.batch["attention_mask"][:, -L:].detach().cpu()
        texts, lens = [], []
        for r in range(resp.size(0)):
            vl = int(rmask[r].sum().item())
            lens.append(vl)
            texts.append(self.tok.decode(resp[r][:vl], skip_special_tokens=True))
        del out, padded, gen_in, prompt_batch   # never unioned into the rollout batch
        max_tok = int(cfg_get(self.cfg, "max_completion_tokens", 1024))
        clip_rate = float(np.mean([l >= max_tok - 1 for l in lens])) if lens else 0.0
        grouped = [texts[i * n:(i + 1) * n] for i in range(len(messages_list))]
        return grouped, (float(np.mean(lens)) if lens else 0.0), clip_rate

    def _generate_with_frontier(self, messages_list):
        n = int(cfg_get(self.cfg, "n_samples", 3))
        if bool(cfg_get(cfg_get(self.cfg, "frontier", {}), "flatten_prompt", True)):
            # same single-user-turn prompt as diagnosis SFT, acceptance and the policy path
            # (required when the endpoint serves a frozen diagnosis-SFT checkpoint)
            messages_list = [[{"role": "user", "content": flatten_messages(m)}]
                             for m in messages_list]
        grouped = self._frontier.chat_many(messages_list, n_samples=n)
        lens = [len(t) // 4 for g in grouped for t in g]   # rough token estimate for metrics
        return grouped, (float(np.mean(lens)) if lens else 0.0), 0.0

    # ---------------------------------------------------- (c) main entry point
    def diagnose_and_annotate(self, *, total_batch_list, total_infos, episode_rewards,
                              episode_lengths, success, traj_uid, uid_batch, envs,
                              actor_rollout_wg, collector, global_step) -> None:
        t0 = time.time()
        backend = str(self.cfg.backend)
        eps = self.build_episodes(total_batch_list, total_infos, episode_rewards,
                                  episode_lengths, success, traj_uid, uid_batch, envs)
        prog_hits = [run_detectors(ep, cfg_get(self.cfg, "prog", {})) for ep in eps]

        if backend in ("policy_vllm", "frontier"):
            msgs = [build_diag_messages(ep, self.table, self.cfg, self.tok) for ep in eps]
            if backend == "policy_vllm":
                sample_texts, resp_len_mean, clip_rate = self._generate_with_policy(
                    collector, actor_rollout_wg, msgs)
            else:
                sample_texts, resp_len_mean, clip_rate = self._generate_with_frontier(msgs)
        else:
            sample_texts, resp_len_mean, clip_rate = [[] for _ in eps], 0.0, 0.0

        n_samples = int(cfg_get(self.cfg, "n_samples", 3))
        need = votes_needed(n_samples, float(cfg_get(self.cfg, "vote_ratio", 0.667)),
                            cfg_get(self.cfg, "min_votes", None))
        prog_w = cfg_as_dict(cfg_get(cfg_get(self.cfg, "prog", {}), "weights", None),
                             {k: 1.0 for k in self.PROG_KEYS})
        sc = cfg_get(self.cfg, "score", {})
        w_prog = float(cfg_get(sc, "prog_weight", 0.5))
        w_llm = float(cfg_get(sc, "llm_weight", 0.5))
        if backend == "prog_only":
            w_prog, w_llm = 1.0, 0.0

        results = []
        for i, ep in enumerate(eps):
            step_texts = {s.idx: s.rendered for s in ep.steps}   # verify truth = rendered blocks
            diags, n_json_fail = [], 0
            for txt in (sample_texts[i] if i < len(sample_texts) else []):
                try:
                    obj = extract_json_object(txt)
                    if obj is None:
                        diags.append(None)
                        n_json_fail += 1
                    else:
                        diags.append(verify_diag(
                            normalize_diag(obj, self.table, int(cfg_get(self.cfg, "max_errors", 5))),
                            step_texts, cfg_get(self.cfg, "verify", {})))
                except Exception:            # per-SAMPLE blast radius: one malformed
                    diags.append(None)       # schema must never abort the whole step
                    n_json_fail += 1
                    self._metrics["diag/sample_aborted"] =                         self._metrics.get("diag/sample_aborted", 0.0) + 1.0
            l1_hits, n_valid = vote_l1(diags, self.table.l1_ids, need)
            # Eq. (9): verified entries mapped to pricing classes, counted per
            # parsable diagnosis and averaged over the M_{q,i} parsable diagnoses; plus
            # k*, the class of the earliest (min-step) verified error, for the score boost.
            l2_counts: Dict[str, float] = {}
            first_l2 = None
            if self.score_level == "l2":
                frozen = set(self.weights.l1_ids)
                valid = [d for d in diags if d is not None]
                first_step = None
                for d in valid:
                    per_sample: Dict[str, int] = {}
                    for e in d.get("verified", []):
                        key = f'{e.get("l1")}/{e.get("l2")}' if e.get("l2") else \
                              f'{e.get("l1")}/_other'
                        if key not in frozen:
                            key = f'{e.get("l1")}/_other'
                            if key not in frozen:
                                continue                    # outside the frozen universe
                        per_sample[key] = per_sample.get(key, 0) + 1
                        st_ = e.get("step")
                        if st_ is not None and (first_step is None or st_ < first_step):
                            first_step, first_l2 = st_, key
                    for k_, v_ in per_sample.items():
                        l2_counts[k_] = l2_counts.get(k_, 0.0) + v_
                if valid:
                    l2_counts = {k_: v_ / len(valid) for k_, v_ in l2_counts.items()}
            # Trajectory gate (Appendix "Trajectory selection"): the diagnosis FAILS when
            # fewer than `need` (=2) samples are parsable JSON, or when the parsable samples
            # do not report the true outcome by majority (outcome_seen). With exactly two
            # parsable samples a 1:1 tie passes (implementation note in the paper). Failed
            # trajectories are imputed (FallbackState) and never enter the price refit.
            # require_outcome_agreement defaults to True for every benchmark; it only makes
            # sense with a diagnoser trained on the full target schema (outcome_seen
            # included), which coldstart/export_sft.py produces by default.
            _require_oa = bool(cfg_get(self.cfg, "require_outcome_agreement", True))
            if backend in ("prog_only", "dry"):
                status = backend
            elif n_valid < need or (_require_oa and not outcome_agreement(diags, ep.outcome)):
                status = "diag_fail"
            else:
                status = "ok"
            if status in ("prog_only", "dry"):
                sl = 0.0
            elif self.score_level == "l2":
                sl = s_llm_l2(l2_counts, first_l2, ep.length, self.weights,
                              first_error_boost=float(cfg_get(sc, "first_error_boost", 1.5)),
                              rate_norm=bool(cfg_get(sc, "rate_norm", True)))
            else:
                sl = s_llm(l1_hits, self.weights)
            sp = s_prog(prog_hits[i], prog_w)
            valid_diags = [d for d in diags if d is not None]
            n_verified = sum(len(d["verified"]) for d in valid_diags)
            n_rejected = sum(len(d["rejected"]) for d in valid_diags)
            reject_reasons: Dict[str, int] = {}
            off_entries = []
            for d in valid_diags:
                for e in d["rejected"]:
                    reject_reasons[e["verify"]] = reject_reasons.get(e["verify"], 0) + 1
                for e in d.get("off_table_verified", []):
                    off_entries.append({**e, "traj_uid": ep.traj_uid, "outcome": ep.outcome})
                for e in d.get("unknown_id", []):
                    off_entries.append({"label": f'{e.get("raw_l1")}/{e.get("raw_l2")}',
                                        "step": e.get("step"), "quote": e.get("quote", ""),
                                        "mechanism": "", "traj_uid": ep.traj_uid,
                                        "outcome": ep.outcome, "source": "unknown_id"})
            results.append({
                "i": i, "ep": ep, "l1_hits": l1_hits, "n_l1": int(sum(l1_hits.values())),
                "x_l2": {k_: round(v_, 3) for k_, v_ in l2_counts.items()},
                "first_l2": first_l2,
                "_valid_diags": (valid_diags if self._step_attrib_on else None),
                "prog": prog_hits[i], "S_prog": sp, "S_llm": sl, "status": status,
                "outcome": ep.outcome, "n_valid": n_valid, "n_json_fail": n_json_fail,
                "s_imputed": False, "dominant": vote_dominant(diags, need),
                "off_table": off_entries, "n_verified": n_verified, "n_rejected": n_rejected,
                "reject_reasons": reject_reasons,
            })

        self.fallback.resolve(results)
        for r in results:
            r["S"] = combine(r["S_prog"], r["S_llm"], w_prog, w_llm)
        if self._placebo_kind != "none":
            self._apply_placebo(results, global_step)

        # write back into every step dict (gather_rollout_data collates active ones)
        for r in results:
            i = r["i"]
            compact = json.dumps({
                "x": r["l1_hits"], "prog": r["prog"], "dom": r["dominant"],
                "nv": r["n_verified"], "nr": r["n_rejected"]}, ensure_ascii=False)
            for st in total_batch_list[i]:
                st["diag_S"] = float(r["S"])
                st["diag_S_prog"] = float(r["S_prog"])
                st["diag_S_llm"] = float(r["S_llm"])
                st["diag_status"] = str(r["status"])
                st["diag_json"] = compact
        if self._step_attrib_on:
            # conserved redistribution (penalty.mode=potential): second pass adds the
            # localization weights diag_step_w / diag_step_idx via diagnosis/step_attrib.py.
            from .step_attrib import annotate_step_attribution
            annotate_step_attribution(results, total_batch_list,
                                      cfg_get(self.cfg, "prog", {}), self.weights, prog_w,
                                      self.score_level,
                                      float(cfg_get(sc, "first_error_boost", 1.5)))

        self._record_and_metrics(results, global_step, time.time() - t0,
                                 resp_len_mean, clip_rate, eps)

    # ------------------------------------------------------------- placebo
    def _apply_placebo(self, results, global_step: int) -> None:
        rng = np.random.default_rng(self._placebo_seed + int(global_step))
        kind = self._placebo_kind
        if kind in ("permute_within_group", "shuffle_within_group"):
            groups: Dict[str, list] = {}
            for r in results:
                groups.setdefault(r["ep"].uid, []).append(r)
            for g in groups.values():
                vals = [(r["S"], r["S_prog"], r["S_llm"]) for r in g]
                rng.shuffle(vals)
                for r, v in zip(g, vals):
                    r["S"], r["S_prog"], r["S_llm"], r["status"] = v[0], v[1], v[2], "placebo"
        elif kind == "permute_batch":
            vals = [(r["S"], r["S_prog"], r["S_llm"]) for r in results]
            rng.shuffle(vals)
            for r, v in zip(results, vals):
                r["S"], r["S_prog"], r["S_llm"], r["status"] = v[0], v[1], v[2], "placebo"
        elif kind == "uniform":
            hi = float(cfg_get(cfg_get(self.cfg, "placebo", {}), "uniform_max", 0.5))
            for r in results:
                r["S"] = float(rng.uniform(0.0, hi))
                r["status"] = "placebo"

    # --------------------------------------------------------- records/metrics
    def _record_and_metrics(self, results, global_step, seconds, resp_len_mean,
                            clip_rate, eps) -> None:
        step_records = []
        for r in results:
            ep: Episode = r["ep"]
            step_records.append({
                "step": int(global_step), "uid": ep.uid, "traj_uid": ep.traj_uid,
                "env": ep.env, "outcome": ep.outcome, "reward": ep.reward, "T": ep.length,
                "x": r["l1_hits"], "prog": r["prog"], "S_prog": r["S_prog"],
                "x_l2": r.get("x_l2", {}), "first_l2": r.get("first_l2"),
                "S_llm": r["S_llm"], "S": r["S"], "status": r["status"],
                "s_imputed": bool(r["s_imputed"]), "n_valid_samples": r["n_valid"],
                "dominant": r["dominant"], "n_verified": r["n_verified"],
                "n_rejected": r["n_rejected"], "reject_reasons": r["reject_reasons"],
                "off_table_n": len(r["off_table"]), "weights_version": self.weights.version,
            })
        self.records.append((int(global_step), step_records))
        if bool(cfg_get(self.cfg, "dump_records", True)):
            path = os.path.join(self.dump_dir, "records", f"step_{int(global_step):05d}.jsonl")
            with open(path, "w") as f:
                for rec in step_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # loop C bookkeeping: off-table rate over verified entries
        n_in = sum(r["n_verified"] for r in results)
        n_off = sum(len(r["off_table"]) for r in results)
        rate = n_off / max(1, n_in + n_off)
        self.offtable_hist.append((int(global_step), rate))
        for r in results:
            for e in r["off_table"]:
                self._offtable_pool.append({**e, "global_step": int(global_step)})
        if n_off:
            path = os.path.join(self.dump_dir, "offtable", f"step_{int(global_step):05d}.jsonl")
            with open(path, "w") as f:
                for r in results:
                    for e in r["off_table"]:
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")

        S = np.array([r["S"] for r in results], dtype=np.float32)
        out = np.array([r["outcome"] for r in results], dtype=np.float32)
        st_names, st_counts = np.unique([r["status"] for r in results], return_counts=True)
        n_failed = int((out == 0).sum())
        n_failed_empty = sum(1 for r in results
                             if r["outcome"] == 0 and r["status"] == "ok" and r["n_l1"] == 0)
        m = {
            "diag/S_mean": float(S.mean()) if len(S) else 0.0,
            "diag/S_prog_mean": float(np.mean([r["S_prog"] for r in results])) if results else 0.0,
            "diag/S_llm_mean": float(np.mean([r["S_llm"] for r in results])) if results else 0.0,
            "diag/S_mean_success": float(S[out == 1].mean()) if (out == 1).any() else 0.0,
            "diag/S_mean_fail": float(S[out == 0].mean()) if (out == 0).any() else 0.0,
            "diag/json_fail_rate": float(np.mean([r["status"] == "diag_fail" for r in results])) if results else 0.0,
            "diag/sample_json_fail_rate": float(sum(r["n_json_fail"] for r in results)
                                                / max(1, sum(r["n_valid"] + r["n_json_fail"] for r in results))),
            "diag/empty_fail_rate": (n_failed_empty / n_failed) if n_failed else 0.0,
            "diag/verify_pass_rate": float(sum(r["n_verified"] for r in results)
                                           / max(1, sum(r["n_verified"] + r["n_rejected"] for r in results))),
            "diag/off_table_rate": rate,
            "diag/diag_response_tokens_mean": resp_len_mean,
            "diag/diag_response_clip_rate": clip_rate,
            "diag/timing_s": seconds,
            "diag/n_prompts": float(len(results)),
            "diag/weights_version": float(self.weights.version),
            "diag/policy_think_ratio_mean": float(np.mean(
                [think_ratio(s.response) for ep in eps for s in ep.steps])) if eps else 0.0,
            "diag/policy_response_chars_mean": float(np.mean(
                [len(s.response) for ep in eps for s in ep.steps])) if eps else 0.0,
        }
        for name, cnt in zip(st_names, st_counts):
            m[f"diag/status_frac/{name}"] = float(cnt) / max(1, len(results))
        for g in self.table.l1_ids:
            hit = [r["l1_hits"].get(g, 0) for r in results if r["status"] == "ok"]
            m[f"diag/l1_rate/{g}"] = float(np.mean(hit)) if hit else 0.0
            # the price table may be keyed by pricing classes (level=l2) -- guard the read
            if g in self.weights.w:
                m[f"diag/w/{g}"] = float(self.weights.w[g])
        if self.score_level == "l2":
            for g in self.weights.l1_ids:
                m[f"diag/w_l2/{g}"] = float(self.weights.w[g])
        for k in self.PROG_KEYS:
            m[f"diag/prog_rate/{k}"] = float(np.mean([r["prog"].get(k, 0) for r in results])) if results else 0.0
        self._metrics.update(m)

        # stats consumed by loops.on_step_end (monitors)
        self.last_step_stats = {
            "global_step": int(global_step),
            "success_rate": float(out.mean()) if len(out) else 0.0,
            "s_mean": m["diag/S_mean"], "s_llm_mean": m["diag/S_llm_mean"],
            "s_prog_mean": m["diag/S_prog_mean"],
            "n_traj": len(results), "n_failed": n_failed, "n_failed_empty": n_failed_empty,
            "n_json_samples": sum(r["n_valid"] + r["n_json_fail"] for r in results),
            "n_json_fail": sum(r["n_json_fail"] for r in results),
            "reasoning_chars_mean": float(np.mean(
                [len(s.response) * think_ratio(s.response) for ep in eps for s in ep.steps])) if eps else 0.0,
            "response_chars_mean": m["diag/policy_response_chars_mean"],
        }

    # -------------------------------------------------------------- interfaces
    def lambda_at(self, global_step: int, total_steps: int) -> float:
        p = cfg_get(self.cfg, "penalty", {})
        return lambda_at(int(global_step), int(total_steps),
                         enable=bool(cfg_get(p, "enable", True)),
                         lambda0=float(cfg_get(p, "lambda0", 3.0)),
                         lambda_warmup=float(cfg_get(p, "lambda_warmup", 1.0)),
                         warmup_steps=int(cfg_get(p, "warmup_steps", 10)),
                         schedule=str(cfg_get(p, "schedule", "cosine")),
                         ramp_low=float(cfg_get(p, "ramp_low", 0.5)),
                         ramp_peak_frac=float(cfg_get(p, "ramp_peak_frac", 0.5)))

    def pop_step_metrics(self) -> Dict[str, float]:
        m, self._metrics = self._metrics, {}
        return m

    # loop B interface
    def records_window(self, last_n_steps: int = 50) -> List[dict]:
        if not self.records:
            return []
        hi = self.records[-1][0]
        lo = hi - int(last_n_steps)
        out: List[dict] = []
        for step, recs in self.records:
            if step > lo:
                out.extend(recs)
        return out

    def set_weights(self, w: Dict[str, float], version: int, frozen=None) -> None:
        self.weights.set(w, version, frozen)

    # loop C interface
    def offtable_flag(self, thresh: float = 0.15, consecutive: int = 3) -> bool:
        if len(self.offtable_hist) < consecutive:
            return False
        return all(r > thresh for _, r in list(self.offtable_hist)[-consecutive:])

    def offtable_entries_window(self, max_items: int = 200) -> List[dict]:
        items = list(self._offtable_pool)[-max_items:]
        return items

    def consume_offtable(self, n: int) -> None:
        for _ in range(min(n, len(self._offtable_pool))):
            self._offtable_pool.popleft()

    def reload_table(self, table_path: Optional[str] = None, raw: Optional[dict] = None) -> None:
        if raw is not None:
            self.table.reload(raw)
        elif table_path:
            self.table = ErrorTable(table_path)
        if getattr(self, "score_level", "l1") == "l1":   # l2 pricing classes are frozen --
            for g in self.table.l1_ids:                  # never inject L1 ids into them
                self.weights.add_l1(g)


class _FrontierClient:
    """backend=frontier: an OpenAI-compatible diagnoser endpoint (used for the
    "shared diagnoser -> fixed judge" ablation, where a frozen diagnosis-SFT checkpoint is
    served separately). Config keys: model, base_url, api_key (fall back to OPENAI_* env
    vars), num_workers, retries, timeout, temperature, max_tokens."""

    def __init__(self, fcfg):
        from openai import OpenAI
        self.model = str(cfg_get(fcfg, "model", None) or os.environ.get("OPENAI_MODEL", ""))
        self.num_workers = int(cfg_get(fcfg, "num_workers", 16))
        self.retries = int(cfg_get(fcfg, "retries", 5))
        self.temperature = float(cfg_get(fcfg, "temperature", 0.7))
        self.max_tokens = int(cfg_get(fcfg, "max_tokens", 1024))
        self.client = OpenAI(
            api_key=cfg_get(fcfg, "api_key", None) or os.environ.get("OPENAI_API_KEY"),
            base_url=cfg_get(fcfg, "base_url", None) or os.environ.get("OPENAI_BASE_URL"),
            timeout=float(cfg_get(fcfg, "timeout", 120.0)), max_retries=0)

    def _one(self, messages) -> str:
        last = None
        for attempt in range(self.retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    max_completion_tokens=self.max_tokens, n=1)
                return resp.choices[0].message.content or ""
            except Exception as exc:                    # noqa: BLE001 (retry any API error)
                last = exc
                time.sleep(min(30.0, 2 ** attempt))
        return ""   # empty -> JSON fail path handles it; never crash training

    def chat_many(self, messages_list, n_samples: int) -> List[List[str]]:
        from concurrent.futures import ThreadPoolExecutor
        jobs = [(i, j) for i in range(len(messages_list)) for j in range(n_samples)]
        out: List[List[str]] = [["" for _ in range(n_samples)] for _ in messages_list]
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futs = {pool.submit(self._one, messages_list[i]): (i, j) for i, j in jobs}
            for fut, (i, j) in futs.items():
                out[i][j] = fut.result()
        return out


def _as_text(v) -> str:
    if isinstance(v, (list, tuple, np.ndarray)):
        return str(v[0]) if len(v) else ""
    return str(v) if v is not None else ""
