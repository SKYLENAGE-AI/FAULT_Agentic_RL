#!/usr/bin/env python3
"""Cold start: collect on-policy rollouts (180 tasks x 8 per checkpoint) on the ALFWorld
train split with a given checkpoint, into the unified trajectory jsonl.

Reuses the base trainer's scripts/sft/_common/pipeline.py collector wholesale and fixes its
known task-id mislabeling (TextWorld batch env shuffles game order at reset; the
true game is in initial_info['extra.gamefile']).

Run (policy served by vLLM, see README.md):
  python coldstart/collect_rollouts.py --ckpt-tag base \
      --policy-base-url http://127.0.0.1:60001/v1 --policy-model policy \
      --output-dir ./outputs/coldstart/alfworld
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = Path(os.environ.get(
    "FRAMEWORK_ROOT", REPO_ROOT / "framework"))
sys.path.insert(0, str(FRAMEWORK_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from coldstart.common import append_jsonl, read_jsonl, prog_flags   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["alfworld"], default="alfworld")
    p.add_argument("--ckpt-tag", required=True,
                   help="collection-source tag; becomes the traj_uid prefix (e.g. base)")
    p.add_argument("--policy-base-url", required=True)
    p.add_argument("--policy-model", required=True)
    p.add_argument("--policy-api-key", default="EMPTY")
    # 1.0 == RL rollout temperature (ppo_trainer.yaml), NOT the base trainer's collection default 0.4
    p.add_argument("--policy-temperature", type=float, default=1.0)
    p.add_argument("--policy-top-p", type=float, default=1.0)
    p.add_argument("--policy-max-completion-tokens", type=int, default=512)
    p.add_argument("--tasks-file", default=None,
                   help="reuse sampled_tasks.jsonl from the base run so ckpts share tasks")
    p.add_argument("--tasks-per-type", type=int, default=30)     # 30 x 6 = 180
    p.add_argument("--rollouts-per-task", type=int, default=8)
    p.add_argument("--task-batch-size", type=int, default=12,
                   help="tasks per wave; 12x8=96 TextWorld subprocesses")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--history-length", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--alf-config", default=str(
        FRAMEWORK_ROOT / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="1 task/type, 2 rollouts, 5 steps")
    return p.parse_args()


def pipeline_namespace(a) -> argparse.Namespace:
    """Namespace with the field names the base trainer's helpers read (names are load-bearing)."""
    return argparse.Namespace(
        alf_config=a.alf_config, seed=a.seed, resume=a.resume, max_tasks=None,
        tasks_per_type=a.tasks_per_type, rollouts_per_task=a.rollouts_per_task,
        task_batch_size=a.task_batch_size, max_steps=a.max_steps,
        history_length=a.history_length,
        request_workers=a.task_batch_size * a.rollouts_per_task, fallback_action="look")


def relabel_by_gamefile(records: list, tasks: list) -> list:
    """TextWorld's batch env shuffles game order at reset, but the base trainer labels
    trajectories[env_idx] with specs[env_idx] -> labels are a permutation inside a
    wave. Relabel from initial_info['extra.gamefile'] and assert per-task counts."""
    by_game = {t["game_file"]: t for t in tasks}
    n_fixed = 0
    for r in records:
        gf = (r.get("initial_info") or {}).get("extra.gamefile")
        if gf and gf in by_game and gf != r["game_file"]:
            t = by_game[gf]
            r.update(task_id=t["task_id"], task_type=t["task_type"], game_file=gf)
            r["relabeled_from_spec"] = True
            n_fixed += 1
        else:
            r["relabeled_from_spec"] = False
    c = Counter(r["task_id"] for r in records)
    if len(set(c.values())) > 1:
        bad = {k: v for k, v in c.items() if v != max(c.values())}
        raise AssertionError(f"per-task rollout count mismatch after relabel: {bad}")
    print(f"[relabel] fixed {n_fixed}/{len(records)} records")
    return records


def to_unified(r: dict, *, ckpt_tag: str, env: str, max_steps: int, k: int) -> dict:
    steps = []
    prev_adm = list((r.get("initial_info") or {}).get("admissible_commands", []) or [])
    for s in r["steps"]:
        steps.append({
            "step": int(s["step_idx"]), "observation": s["observation"],
            "observation_prompt": s["observation_prompt"], "response": s["model_response"],
            "action": s["executed_action"], "action_valid": bool(s["action_valid"]),
            "admissible_before": prev_adm, "reward": float(s["reward"] or 0.0),
            "done": bool(s["done"]), "next_observation": s.get("next_observation", "")})
        prev_adm = list((s.get("info") or {}).get("admissible_commands", []) or [])
    traj = {"traj_uid": f"{ckpt_tag}:{r['task_id']}:{k}", "ckpt_tag": ckpt_tag, "env": env,
            "task_id": r["task_id"], "task_type": r["task_type"], "game_file": r["game_file"],
            "task_description": r["task_description"], "seed": r["seed"], "max_steps": max_steps,
            "steps": steps,
            "outcome": {"success": bool(r["success"]),
                        "reward": float(r["final_reward"] or 0.0),
                        "num_steps": int(r["num_steps"]), "completed": bool(r["completed"])},
            "relabeled_from_spec": r.get("relabeled_from_spec", False)}
    traj["prog"] = prog_flags(traj)
    return traj


def main() -> None:
    a = parse_args()
    from scripts.sft._common.pipeline import (            # noqa: E402 (needs FRAMEWORK_ROOT on path)
        ChatEndpoint, collect_baseline_rollouts, sample_tasks, setup_logging)
    if a.smoke:
        a.tasks_per_type, a.rollouts_per_task, a.max_steps = 1, 2, 5
    out = Path(a.output_dir)
    work = out / f"collect_{a.ckpt_tag}"
    work.mkdir(parents=True, exist_ok=True)
    setup_logging(work, "INFO")
    ns = pipeline_namespace(a)
    endpoint = ChatEndpoint(
        base_url=a.policy_base_url, api_key=a.policy_api_key, model=a.policy_model,
        temperature=a.policy_temperature, max_completion_tokens=a.policy_max_completion_tokens,
        timeout=120.0, retries=2, retry_delay=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_p": a.policy_top_p})
    if a.tasks_file:
        tasks = read_jsonl(Path(a.tasks_file))
        dst_tasks = work / "sampled_tasks.jsonl"
        if not dst_tasks.exists():
            for t in tasks:
                append_jsonl(dst_tasks, t)
    else:
        tasks = sample_tasks(ns, work)
    raw = collect_baseline_rollouts(tasks=tasks, args=ns, output_dir=work,
                                    policy_endpoint=endpoint)
    raw = relabel_by_gamefile(raw, tasks)
    per_task: dict = {}
    dst = out / f"rollouts_{a.ckpt_tag}.jsonl"
    dst.unlink(missing_ok=True)
    for r in sorted(raw, key=lambda x: (x["task_id"], x["seed"])):
        k = per_task.get(r["task_id"], 0)
        per_task[r["task_id"]] = k + 1
        append_jsonl(dst, to_unified(r, ckpt_tag=a.ckpt_tag, env=a.env,
                                     max_steps=a.max_steps, k=k))
    sr = sum(r["success"] for r in raw) / max(1, len(raw))
    print(f"wrote {dst} n={len(raw)} success_rate={sr:.3f}")


if __name__ == "__main__":
    main()
