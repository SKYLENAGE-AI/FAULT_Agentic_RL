# Base trainer (anonymized copy for review)

This directory is the agentic-RL trainer that FAULT attaches to (`../setup.sh`). It is
third-party code: [verl](https://github.com/volcengine/verl) (Apache-2.0), extended for
multi-turn agents by [verl-agent](https://github.com/langfengQ/verl-agent) (GiGPO, Apache-2.0),
with further modifications by the authors of an upstream agentic-RL framework (MIT). That
framework's name is withheld during anonymous review and will be restored, with its
attribution and a link, in the public release. Licenses: `LICENSE-APACHE-2.0` (verl,
verl-agent), `LICENSE` (upstream framework, MIT), `Notice.txt` (attributions); the vendored
ALFWorld package keeps its own `LICENSE` (MIT) in
`agent_system/environments/env_package/alfworld/alfworld/`.

## What was changed for this release

* **Trimmed** to the parts FAULT uses on ALFWorld:
  * `verl/`: the PPO trainer and workers.
  * `agent_system/`: the multi-turn rollout loop, memory and environment managers, and the
    ALFWorld environment package (with a vendored copy of ALFWorld's TextWorld interface).
  * `gigpo/`: the GiGPO advantage estimator.
  * `scripts/sft/_common/pipeline.py`: the rollout collector used by Stage 1.
  * `scripts/model_merger.py`: FSDP checkpoint -> Hugging Face model.
  * `examples/data_preprocess/`, `examples/prompt_agent/` (two helpers that the collector
    imports) and `examples/{gigpo,grpo}_trainer/run_alfworld*.sh` (upstream recipes).

  Documentation, tests, Dockerfiles, figures, other recipes and the environment packages of
  other benchmarks (WebShop, Search, Sokoban, ...) were removed, so selecting one of those in
  `env.env_name` fails. The ALFWorld planner sources for generating new games with the 3-D
  simulator (`alfworld/gen/ff_planner`, unused by the text games) were removed as well.
* **Renamed.** Identifiers of an auxiliary upstream component that carried the upstream
  project's name now use the neutral name `hsd`: the package `hsd/`, the config block
  `algorithm.hsd`, the estimator `algorithm.adv_estimator=hsd` and the metrics `hsd/*`. A few
  other upstream code names and comments were neutralized in the same way (files touched:
  `verl/trainer/ppo/ray_trainer.py`, `verl/trainer/config/ppo_trainer.yaml`,
  `verl/trainer/config/ppo_megatron_trainer.yaml`, `gigpo/core_gigpo.py`,
  `verl/workers/actor/dp_actor.py`, `agent_system/environments/{base,env_manager}.py`,
  `agent_system/multi_turn_rollout/rollout_loop.py`, `hsd/*`). Only names and comments
  changed. FAULT never enables this component: its runs use `algorithm.adv_estimator=grpo`
  or `gigpo`, and the auxiliary losses stay at their default of 0.
* **Fixed** a line break that made `verl/workers/critic/dp_critic.py` unparsable (critic path,
  never used by GRPO or GiGPO).
* `agent_system/environments/prompts/__init__.py` no longer imports the WebShop and Search
  prompt modules (removed with those benchmarks).

FAULT's own changes are inserted by `../setup.sh` (`../patches/apply_patches.py`); every
insertion is tagged `DIAG-PATCH` (files: `agent_system/multi_turn_rollout/rollout_loop.py`,
`agent_system/multi_turn_rollout/utils.py`, `agent_system/environments/env_package/alfworld/envs.py`,
`verl/trainer/ppo/ray_trainer.py`, `verl/trainer/config/ppo_trainer.yaml`).

## Install

See the top-level `README.md` (Stage 0): create the environment from `../envs/`, run
`../setup.sh`, then install this directory in editable mode with `pip install -e . --no-deps`.
