# Prompts

Where every prompt used by FAULT on ALFWorld is defined (paper Appendix C.5 shows the
diagnosis prompt).

| Prompt | Used in | Location |
|---|---|---|
| Diagnosis prompt (`DIAG_SYSTEM`, `DIAG_SCHEMA_TEXT`, `DIAG_USER`) | diagnosis SFT, online self-diagnosis, acceptance, fixed judge | `diagnosis/prompts.py` |
| One-line environment description (`ENV_DESC`) | `{env_desc}` slot of `DIAG_USER` | `diagnosis/prompts.py` |
| Teacher (analyst) prompt (`ANALYST_SYSTEM`) | cold-start teacher diagnosis, no taxonomy | `coldstart/frontier_diagnose.py` |
| Induction prompts: growth pass (`INDUCTOR_SYSTEM`), assignment pass (`ASSIGN_SYSTEM`) | taxonomy construction | `diagnosis/table_manager.py`, `coldstart/converge_table.py` |
| Actor prompt | policy rollouts | `framework/agent_system/environments/prompts/alfworld.py` (below) |

The diagnosis prompt is rendered by one function (`diagnosis.prompts.build_diag_messages`
followed by `diagnosis.diagnose.flatten_messages`, one user turn) for diagnosis SFT, online
self-diagnosis and the acceptance test. Two details of the paper runs:

* The trajectory rendering budget was 12,288 tokens for the diagnosis-SFT data and the
  acceptance test, and 16,000 tokens during RL; trajectories longer than the budget are
  shown with their middle steps abbreviated (first 4 and last 6 steps in full).
* The fixed-judge ablation sent the prompt as two chat messages (system + user) to the judge
  (`algorithm.diag.frontier.flatten_prompt=False`, the default).

## Actor prompt (ALFWorld)

The base trainer's actor prompt, unchanged (`ALFWORLD_TEMPLATE`; at the first step the
history-free `ALFWORLD_TEMPLATE_NO_HIS` drops the step count, history and current-step fields).
The model runs with `enable_thinking=False`; the prompt still asks for the reasoning in
`<think>` tags and the action in `<action>` tags.

```text
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
```
