#!/usr/bin/env python3
"""Stage-0 sanity check: environment, GPUs, trainer/FAULT imports, ALFWorld data, one game step.

  python scripts/check_setup.py            # every line must end in OK
"""
import glob
import importlib
import importlib.metadata
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILED = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")
    if not ok:
        FAILED.append(name)


# 1. Python and key packages (versions of the validated environment)
check("python 3.12", sys.version_info[:2] == (3, 12), sys.version.split()[0])
EXPECT = {"torch": "2.8.0", "vllm": "0.11.0", "transformers": "4.55.2", "ray": "2.50.0",
          "textworld": "1.6.2", "alfworld": "0.4.2"}
for mod, want in EXPECT.items():
    try:
        importlib.import_module(mod)
        have = importlib.metadata.version(mod)
        check(f"{mod} {want}", have.split("+")[0] == want, f"installed {have}")
    except Exception as e:  # noqa: BLE001
        check(f"{mod} {want}", False, f"import failed: {e}")

# 2. GPUs
try:
    import torch
    n = torch.cuda.device_count()
    check("8 visible GPUs", n == 8, f"found {n}")
except Exception as e:  # noqa: BLE001
    check("CUDA", False, str(e))

# 3. the trainer and the FAULT package come from this repository
for mod in ("verl", "agent_system", "agent_system.diagnosis"):
    try:
        m = importlib.import_module(mod)
        path = os.path.realpath(m.__file__ if getattr(m, "__file__", None) else list(m.__path__)[0])
        check(f"import {mod} from this repository", path.startswith(ROOT), path)
    except Exception as e:  # noqa: BLE001
        check(f"import {mod}", False, f"{e} (did you run `bash setup.sh` and `pip install -e framework --no-deps`?)")

# 4. ALFWorld data
data = os.environ.get("ALFWORLD_DATA", os.path.join(ROOT, "runtime", "data", "alfworld"))
EXPECT_GAMES = {"train": 3553, "valid_seen": 140, "valid_unseen": 134}
for split, want in EXPECT_GAMES.items():
    n = len(glob.glob(os.path.join(data, "json_2.1.1", split, "*", "*", "game.tw-pddl")))
    check(f"ALFWorld {split}: {want} games", n == want, f"found {n} under {data}")
for f in ("logic/alfred.pddl", "logic/alfred.twl2"):
    check(f"ALFWorld {f}", os.path.isfile(os.path.join(data, f)))

# 5. play one step of one unseen game with the trainer's own environment code
if not FAILED:
    try:
        import yaml
        os.environ["ALFWORLD_DATA"] = data
        from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment
        cfg_path = os.path.join(ROOT, "framework", "agent_system", "environments", "env_package",
                                "alfworld", "configs", "config_tw.yaml")
        cfg = yaml.safe_load(open(cfg_path))
        base = get_environment(cfg["env"]["type"])(cfg, train_eval="eval_out_of_distribution")
        env = base.init_env(batch_size=1)
        obs, info = env.reset()
        obs2, _, _, _ = env.step(["look"])
        check("ALFWorld reset + one step", bool(obs[0]) and bool(obs2[0]),
              obs[0].strip().splitlines()[-1][:80])
    except Exception as e:  # noqa: BLE001
        check("ALFWorld reset + one step", False, repr(e))

print("\nALL CHECKS PASSED" if not FAILED else f"\n{len(FAILED)} check(s) failed: {FAILED}")
sys.exit(1 if FAILED else 0)
