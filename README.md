<div align="center">

# FAULT

**Let the agent find its own mistakes — and pay for them, step by step.**

*My FAULT: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning*

Yihua Zhu et al. · arXiv preprint (2026)

[![arXiv](https://img.shields.io/badge/arXiv-2610.01161-b31b1b.svg)](https://arxiv.org/abs/2610.01161)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GitHub](https://img.shields.io/badge/GitHub-FAULT__Agentic__RL-181717?logo=github&logoColor=white)](https://github.com/SKYLENAGE-AI/FAULT_Agentic_RL)

[Paper](https://arxiv.org/abs/2610.01161) · [Code](https://github.com/SKYLENAGE-AI/FAULT_Agentic_RL)

<img src="assets/figures/frontpage_hero_fault_v2.svg" alt="FAULT teaser" width="100%">

*95% signal coverage · 0.494 decisive-step MRR · 91.0% ALFWorld unseen (122/134)*

</div>

---

**FAULT** (*Self-Diagnosis-guided Terminal Credit Redistribution*) turns an agent's own
verified self-diagnoses into step-level credit for reinforcement learning. This repository
reproduces the paper's **ALFWorld** experiments with **Qwen3-4B-Instruct-2507** in four
resumable stages, each a single command.

**Contents:**
[Highlights](#highlights) ·
[Method](#method) ·
[Key Results](#key-results) ·
[Ablations](#ablations-table-2) ·
[Quick Start](#quick-start) ·
[Installation](#installation) ·
[Reproduction Guide](#reproduction-guide)
([Stage 1](#stage-1-cold-start) · [Stage 2](#stage-2-fault-reinforcement-learning) · [Stage 3](#stage-3-evaluation) · [Released artifacts](#released-artifacts)) ·
[Hyper-parameters](#hyper-parameters) ·
[Baselines](#baselines-and-ablations) ·
[Implementation notes](#implementation-notes) ·
[Troubleshooting](#troubleshooting) ·
[Paper-to-code map](#paper-to-code-map) ·
[Repository Structure](#repository-structure) ·
[Citation](#citation) ·
[License](#license)

---

## Highlights

- **Verifiable self-diagnosis creates learning signal where outcome-only RL has none.**
  Diagnoses must quote the exact step they cite; mismatched entries are discarded. This turns
  same-outcome rollout groups into usable learning signal: **95% signal coverage**, vs 41% for
  GRPO and 72% for GiGPO.
- **Decisive-error-step localization**: MRR **0.494** for finding the step that caused a failure.
- **Error "prices" are learned online from terminal outcomes.** The penalty budget is capped
  below the reward gap and redistributed inside the episode — the terminal reward remains the
  only ground truth. Policy and diagnoser **co-evolve**, with **zero teacher calls during RL**.
- **91.0% success on ALFWorld unseen** (122/134 tasks, Qwen3-4B-Instruct-2507), vs 84.3 for the
  strongest baseline, SEED.

## Method

<div align="center">
<img src="assets/figures/method_overview_fault_v2.png" alt="FAULT method overview" width="90%">
</div>

After every episode, the same policy model reads the trajectory and writes a short diagnosis
(e.g. *"step 7: tried to cool the apple without holding it, error class E1.3"*). Every entry
must quote the text of the step it cites; entries whose quote does not match are discarded.
Error classes that predict failure carry a higher **price**, estimated from outcomes and
re-fitted online during training. The prices turn verified diagnoses into a penalty **budget**,
which is moved onto the diagnosed steps, so the steps that caused a failure receive less credit
than the others. A **cold start** (Stage 1) first teaches the model to diagnose via a teacher
model; **RL** (Stage 2) then runs 160 updates with the policy diagnosing itself — no teacher is
used during RL.

<details>
<summary><b>The idea in plain words (full introduction and glossary)</b></summary>

**ALFWorld** is a text game. The agent is placed in a simulated house and receives a task such
as *"put a clean apple in the fridge"*. At every step it reads a text observation ("You arrive
at countertop 1. On the countertop 1, you see an apple 1 ...") and writes one command ("take
apple 1 from countertop 1"). An episode ends when the task is solved or after 30 steps. The
agent receives a reward of 10 if it solved the task and 0 otherwise. The test set consists of
134 *unseen* tasks in six families: Pick, Look, Clean, Heat, Cool and Pick2.

**The agent is a language model** (Qwen3-4B-Instruct-2507). It is improved with
**reinforcement learning (RL)**: it plays many episodes, and the commands it wrote in
successful episodes are made more likely. The difficulty is *credit assignment*: the only
reward arrives at the end of an episode of up to 30 steps, so the learner does not know
*which* step was the mistake.

**FAULT lets the agent find its own mistakes.** After every episode, the same model reads the
episode and writes a short *diagnosis*, for example "step 7: tried to cool the apple without
holding it, error class E1.3". Every diagnosed error must quote the text of the step it cites;
entries whose quote does not match are discarded. Error classes that predict failure carry a
higher *price*. The prices turn the verified diagnoses into a penalty *budget*, which is
moved onto the diagnosed steps, so the steps that caused a failure receive less credit than
the others. The terminal reward remains the only ground truth: the budget is capped below
the reward gap and is redistributed inside the episode rather than added.

To diagnose itself, the model first has to learn *how* to write diagnoses. That is the job of
the **cold start** (Stage 1): a strong external *teacher* model (GPT-5.6 Sol) diagnoses
trajectories of the untrained agent; the verified labels are organised into a fixed two-level
error taxonomy; the initial prices are estimated from how strongly each error predicts
failure; and the agent is fine-tuned to reproduce the teacher's diagnoses (*diagnosis SFT*).
Then **RL** (Stage 2) runs for 160 updates: the agent diagnoses each of its trajectories three
times in every update, and the prices are re-estimated every 10 updates. No teacher is used
during RL.

| Term | Meaning |
|---|---|
| trajectory / episode | one game, from the start to success or to the 30-step limit |
| update | one RL step: 16 tasks x 8 trajectories = 128 trajectories, then one policy update |
| GRPO / GiGPO | RL algorithms that score a trajectory relative to the other trajectories of the same task; GiGPO also compares individual steps that start from the same game state |
| diagnosis SFT | supervised fine-tuning that teaches the model to write diagnoses in a fixed JSON format |
| error table (taxonomy) | the fixed list of error classes the diagnoser may cite (`error_table_v1.json`) |
| prices | one non-negative number per error class: how strongly that error predicts failure (`weights_l2_v0.json`) |
| checkpoint | a saved model. Training saves sharded FSDP checkpoints; evaluation converts them to a normal Hugging Face model folder automatically |

</details>

## Key Results

<p align="center"><img src="assets/figures/table1_from_pdf.png" alt="Table 1 from the paper (original PDF)" width="100%"></p>

*Table 1 from the paper (original PDF): main results on ALFWorld, Search-QA and WebShop for Qwen3-1.7B and Qwen3-4B-Instruct-2507.*

ALFWorld results are reproducible in this repository
([baselines and ablations](#baselines-and-ablations)); WebShop / Search-QA numbers are from
the paper (environments not included in this release).

FAULT's ALFWorld 91.0 corresponds to **122/134** solved tasks
(Pick 22/24 · Look 18/18 · Clean 29/31 · Heat 20/23 · Cool 18/21 · Pick2 15/17).
The [calibration run](#quick-start) checks this exact split against the released checkpoint.

<details>
<summary><b>Text version of Table 1 (for copying / search)</b></summary>

<br>

**Table 1 from the paper**: performance on ALFWorld, Search-based QA and WebShop.
ALFWorld reports success rate (%) by task family and over all 134 unseen tasks (All);
Search-based QA reports exact-match accuracy (%) by dataset and its unweighted average (Avg);
WebShop reports mean task score and strict purchase success (%) over 256 episodes.
Rows marked (diag-SFT) start RL from our Stage 1 cold-start model. Column groups:
ALFWorld (Pick–All), Search-based QA (NQ–Avg: NQ, TriviaQA, PopQA, HotpotQA,
2WikiMultiHopQA, MuSiQue, Bamboogle), WebShop (Score, Succ.). Bold marks the highest
value per column within each backbone, as in the paper.

**Qwen3-4B-Instruct-2507** (the backbone reproduced in this repository):

| Method | Pick | Look | Clean | Heat | Cool | Pick2 | All | NQ | Triv | Pop | Hotp | 2Wk | MuS | Bam | Avg | Score | Succ. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla | 50.0 | 11.1 | 16.1 | 13.0 | 19.0 | 0.0 | 19.4 | 4.0 | 11.0 | 4.3 | 5.9 | 6.9 | 1.9 | 8.8 | 6.1 | 20.5 | 1.6 |
| GRPO | 75.0 | 16.7 | 32.3 | 69.6 | 57.1 | 41.2 | 49.3 | 43.7 | 60.6 | 44.8 | 40.7 | 35.0 | 18.7 | 34.4 | 39.7 | 67.8 | 55.1 |
| GiGPO | 75.0 | 66.7 | 83.9 | 78.3 | 81.0 | 47.1 | 73.9 | 42.6 | 62.3 | 44.6 | 39.6 | 42.0 | 16.9 | 37.6 | 40.8 | 68.5 | 50.4 |
| GRPO (diag-SFT) | 79.2 | 61.1 | 77.4 | 82.6 | 76.2 | 41.2 | 71.6 | **50.4** | 65.5 | **49.4** | **48.1** | 42.3 | 18.5 | 45.6 | 45.7 | 82.2 | 66.4 |
| GiGPO (diag-SFT) | 79.2 | **100.0** | 80.6 | 78.3 | 76.2 | 70.6 | 80.6 | 47.6 | **65.6** | 48.8 | 45.7 | **47.0** | **21.7** | **48.8** | **46.5** | 83.5 | 68.0 |
| SEED | 83.3 | **100.0** | 83.9 | 73.9 | **95.2** | 70.6 | 84.3 | 48.7 | 63.5 | 47.3 | 43.7 | 43.6 | 20.1 | 44.0 | 44.4 | 86.2 | **74.2** |
| **FAULT (Ours)** | **91.7** | **100.0** | **93.5** | **87.0** | 85.7 | **88.2** | **91.0** | 47.9 | 64.1 | 46.8 | 44.3 | 41.8 | 20.4 | 41.6 | 43.8 | **88.5** | 71.5 |

<details>
<summary><b>Table 1, Qwen3-1.7B (full results)</b></summary>

<br>

| Method | Pick | Look | Clean | Heat | Cool | Pick2 | All | NQ | Triv | Pop | Hotp | 2Wk | MuS | Bam | Avg | Score | Succ. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla | 8.3 | 22.2 | 6.5 | 0.0 | 0.0 | 0.0 | 6.0 | 29.7 | 48.2 | 35.0 | 23.7 | 19.6 | 6.4 | 17.6 | 25.7 | 51.0 | 2.3 |
| GRPO | 66.7 | 38.9 | 35.5 | 43.5 | 52.4 | 17.6 | 43.3 | 39.3 | 57.1 | 43.3 | 35.7 | 33.9 | 11.7 | 28.0 | 35.6 | 66.5 | 39.1 |
| GiGPO | 58.3 | 27.8 | 29.0 | 65.2 | 38.1 | 29.4 | 41.8 | 39.1 | 56.6 | 44.4 | 33.2 | 29.2 | 11.2 | 23.2 | 33.8 | 78.8 | 49.2 |
| SEED | **79.2** | **61.1** | 71.0 | 65.2 | 61.9 | **47.1** | 65.7 | 42.3 | 58.5 | 44.8 | 38.4 | **36.9** | **15.4** | **36.0** | **38.9** | 86.8 | **73.4** |
| **FAULT (Ours)** | 70.8 | 44.4 | **74.2** | **78.3** | **85.7** | **47.1** | **68.7** | **44.6** | **59.7** | **46.5** | **39.8** | 35.4 | 13.7 | 32.8 | **38.9** | **87.5** | 69.5 |

</details>

</details>

<a id="ablations-table-2"></a>
<details>
<summary><b>Ablations (Table 2)</b></summary>

<br>

Ablations and design variants on ALFWorld with Qwen3-4B-Instruct-2507: success rate (%) on
the 134 unseen tasks, evaluated as in Table 1. Bold marks the highest value per column,
as in the paper. Commands for each variant: [baselines and ablations](#baselines-and-ablations).

| Variant | Pick | Look | Clean | Heat | Cool | Pick2 | All |
|---|---|---|---|---|---|---|---|
| FAULT | **91.7** | **100.0** | **93.5** | 87.0 | 85.7 | 88.2 | **91.0** |
| w/o online pricing | 79.2 | **100.0** | 83.9 | **95.7** | **90.5** | **94.1** | 89.6 |
| Cosine λ → constant λ | 70.8 | **100.0** | 77.4 | 73.9 | 85.7 | 70.6 | 79.1 |
| Shared diagnoser → fixed judge | **91.7** | 94.4 | 77.4 | 78.3 | 81.0 | 76.5 | 82.8 |
| GRPO + diagnostic penalty | 79.2 | **100.0** | 71.0 | 87.0 | 85.7 | 41.2 | 77.6 |

</details>

<details>
<summary><b>Qualitative analysis: step-level credit and localization (paper Figures 18 and 4)</b></summary>

<br>

GRPO vs FAULT, step-by-step credit on the same failed trajectory (paper Figure 18):

<div align="center">
<img src="assets/figures/analysis_case_transcripts_v3.svg" alt="GRPO vs FAULT case transcripts" width="100%">
</div>

Decisive-step localization (paper Figure 4):

<div align="center">
<img src="assets/figures/analysis_localization_row_fault.svg" alt="Localization histogram" width="100%">
</div>

</details>

## Quick Start

Already set up the machine ([Installation](#installation))? Verify the paper's number in about
10 minutes with the released final checkpoint:

```bash
bash scripts/fetch_artifacts.sh rl
bash run.sh calibrate models/FAULT-ALFWorld-Qwen3-4B    # must print PASS: 122/134 with the paper's split
```

Full reproduction is organised in **four stages** that you run one after another. Every stage
is a single command. Every step inside a stage is skipped when its output already exists, so
you can stop and resume at any time, and every stage ends with a check that tells you whether
it worked.

| Stage | Command | What it does | Time (8 GPUs) |
|---|---|---|---|
| 0. Setup | see [Installation](#installation), then `bash run.sh check` | software, model weights, ALFWorld game files | ~1 h |
| 1. Cold start | `bash run.sh stage1` | teaches the model to diagnose its own mistakes; builds the error taxonomy and the initial error prices | several hours + teacher API calls |
| 2. FAULT RL | `bash run.sh stage2` | 160 updates of reinforcement learning with self-diagnosis | ~20 h |
| 3. Evaluation | `bash run.sh evaluation <checkpoint>` | success rate on the 134 unseen ALFWorld tasks | ~10 min |

**Released artifacts.** The paper run's diagnosis-SFT model, its final RL model and all
cold-start data are released on Hugging Face ([Released artifacts](#released-artifacts)). With
them you can check the evaluation against the paper's model, start Stage 2 from the paper run's
starting point without running Stage 1, or run Stage 1 without any teacher-API call.

## Installation

> [!WARNING]
> One Linux machine with **8 NVIDIA GPUs with at least 96 GB of memory each** and a driver
> that supports CUDA 12.8 is required. Smaller or fewer GPUs are not supported by the shipped
> settings.

| Resource | Recommended | Why |
|---|---|---|
| CPU cores | 64 or more | 128 ALFWorld game processes run in parallel during training |
| RAM | 256 GB or more | game processes, Ray, optimizer state offloading |
| Free disk | 400 GB or more | each RL checkpoint (model + optimizer state) is about 47 GB and the last two are kept; Stage 1 adds GRPO checkpoints, rollouts and the SFT model |

**Software.** `conda` (Step 1 below); everything else is installed in the steps below.

**Internet and accounts.** Internet access for the downloads of Stage 0, and an API key for the
teacher model GPT-5.6 Sol (OpenAI API, or any OpenAI-compatible endpoint that serves it) for
Stage 1. RL and evaluation run offline and never call an external model.

### Stage 0: set up the machine

All commands are run from the repository root (the folder that contains this README).

**Step 1 — Install conda** (skip if `conda --version` already works):

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/bin/activate
```

**Step 2 — Create the Python environment** (Python 3.12, PyTorch 2.8 with CUDA 12.8, vLLM 0.11,
ALFWorld 0.4.2; about 20-30 minutes):

```bash
conda env create -f envs/environment.yml
conda activate fault
```

**Step 3 — Install flash-attention.** It is compiled from source and needs the CUDA compiler
`nvcc` (CUDA 12.x). Check with `nvcc --version`; if it is missing, install it into the
environment first, for example `conda install -c nvidia cuda-nvcc=12.8 cuda-cudart-dev=12.8`.
Compiling takes from a few minutes to about an hour depending on `MAX_JOBS`:

```bash
MAX_JOBS=16 pip install flash-attn==2.7.4.post1 --no-build-isolation
```

`envs/requirements-lock.txt` lists every package version of the environment used for the
reproduction runs, if you need to match it exactly.

**Step 4 — Connect FAULT to the trainer and install the trainer.** The RL trainer is shipped in
`framework/`. `setup.sh` links the FAULT package (`diagnosis/`) into it and applies FAULT's
labelled hooks (safe to re-run; `bash setup.sh --check` only verifies):

```bash
bash setup.sh
pip install -e framework --no-deps
```

**Step 5 — Download the base model** (about 8 GB):

```bash
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/Qwen3-4B-Instruct-2507
```

**Step 6 — Download the ALFWorld game files** (about 2 GB):

```bash
export ALFWORLD_DATA=$PWD/runtime/data/alfworld
alfworld-download
```

**Step 7 — Check everything:**

```bash
bash run.sh check
```

It checks the versions of the key packages, the GPUs, that the trainer and the FAULT package
are imported from this repository, the number of games per split (`train` 3553,
`valid_seen` 140, `valid_unseen` **134**), and plays one step of an ALFWorld game. Every line
must start with `[OK]` and the last line must read `ALL CHECKS PASSED`.

> [!IMPORTANT]
> **`MODEL_PATH`, `TABLE` and `WEIGHTS` must come from the same Stage-1 run.** The fine-tuned
> model writes the class ids of the error table it was trained on; mixing artifacts from
> different runs breaks the diagnosis gate (see [Troubleshooting](#troubleshooting)). The
> Stage-2 launcher picks up the matching table and prices automatically.

**Paths.** All locations can be changed with environment variables (defaults in
`scripts/common.sh`; relative paths are relative to the directory you launch from):

| Variable | Default | Meaning |
|---|---|---|
| `FAULT_WORK` | `runtime/` | everything the stages write: data, checkpoints, logs, outputs |
| `FAULT_MODELS` | `models/` | base and fine-tuned models |
| `ALFWORLD_DATA` | `$FAULT_WORK/data/alfworld` | ALFWorld game files |

## Reproduction Guide

### Stage 1: Cold Start

To skip this stage, or to run it without any teacher-API call, use the released artifacts
([Released artifacts](#released-artifacts)).

```bash
export OPENAI_API_KEY=...            # GPT-5.6 Sol; OPENAI_MODEL (default gpt-5.6-sol) and
                                     # OPENAI_BASE_URL (default https://api.openai.com/v1) are optional
bash run.sh stage1
```

The command runs eight steps. If it stops (for example because of an API error), run the same
command again: finished steps are skipped and teacher calls that already succeeded are read
from a local cache, so they are not paid twice.

| Step | What happens | Output (in `runtime/outputs/coldstart/alfworld_4b/` unless noted) |
|---|---|---|
| 1 | The base model plays 180 training tasks (30 per task family) x 8 times | `rollouts_base.jsonl` (1,440 trajectories) |
| 2 | Outcome-only GRPO for 20 updates from the base model; the checkpoint plays the same 180 tasks x 8 | `models/Qwen3-4B-Instruct-2507-alfworld-grpo-s20/`, `rollouts_grpo_s20.jsonl` |
| 3 | The teacher (GPT-5.6 Sol, temperature 0) diagnoses every trajectory once; entries whose quote does not match the cited step are discarded | `fd/cards.jsonl` |
| 4 | Taxonomy construction by the teacher: a growth pass builds error classes (starting from six generic families) and an assignment pass maps every label to a class; rare classes are merged back into their family | `error_table_v1.json`, `diagnoses.jsonl` |
| 5 | Pricing classes (>= 10 verified hits, top 60% by frequency) and initial prices (conditional logit with Firth correction and ridge shrinkage) | `weights_l2_v0.json` |
| 6 | Diagnosis-SFT data: 200 trajectories are held out for step 8; the others give (diagnosis prompt, teacher diagnosis) pairs, plus a few action-replay examples from successful trajectories | `sft/sft_diag_{train,val}.parquet`, `sft/export_stats.json` |
| 7 | Full-parameter SFT of the base model (2 epochs, global batch 32, lr 1e-5) | `models/Qwen3-4B-Instruct-2507-alfworld-diag-sft/` |
| 8 | Acceptance test: the fine-tuned model diagnoses the 200 held-out trajectories, scored against the teacher | `acceptance_report.json` |

Teacher usage: about 2,900 diagnosis calls in step 3 (in the paper run, about 30.0M input and
6.4M output tokens) and a few hundred taxonomy calls in step 4.
GPU time is dominated by the 20 GRPO updates of step 2 and the SFT of step 7.

**How to check Stage 1.**
* `sft/export_stats.json`: with all 2,880 trajectories diagnosed, `n_diag` is 2,680
  (2,880 minus the 200 held out) and `n_task` (action-replay rows) is small (21 in the paper run).
* `weights_l2_v0.json`: `classes` lists the pricing classes (20 in the paper run).
* `acceptance_report.json`: compare with the paper run's report,
  `assets/alfworld/4b/acceptance_report.json`. As stated in the paper (App. D.5), the paper's
  diagnoser met the precision and recall criteria, but not the dominant-step and off-table
  criteria; Stage 2 starts regardless.

The teacher's outputs vary between calls, so your error table and prices will differ in detail
from the paper's (`assets/alfworld/4b/`: 8 error families, 20 pricing classes). That is
expected. **Stage 2 must use the table and prices of the same Stage-1 run as the fine-tuned
model**, because the model writes the class ids of the table it was trained on; the Stage-2
launcher picks them up automatically.

### Stage 2: FAULT Reinforcement Learning

```bash
bash run.sh stage2
```

* **Input**: the Stage-1 model, error table and prices (defaults as above; override with
  `MODEL_PATH=`, `TABLE=`, `WEIGHTS=`). To start from the paper run's diagnosis-SFT model,
  table and prices instead, run `bash scripts/fetch_artifacts.sh diag-sft` first
  ([Released artifacts](#released-artifacts)).
* **Duration**: about 20 hours on 8 GPUs (160 updates).
* **Output**: `runtime/ckpt/fault_alfworld_4b_s0/global_step_<N>/`, saved every 10 updates; the
  last two are kept, so after the run you have `global_step_150` and `global_step_160`. Each
  checkpoint folder also stores the diagnosis state (prices and refit window).
* **Resume**: if the run stops, run the same command again. It continues from the latest
  checkpoint of the same run name (`EXP`, default `fault_alfworld_4b_s0`). Use a different
  `EXP=...` (or `RUN_SEED=...`) to start a separate run.

**What to watch in the log.** One line per update lists the metrics (`step:N - key:value - ...`):

| Metric | Expected behaviour |
|---|---|
| `diag/lambda` | 26.5 for updates 1-10, then a cosine decay from 79.5 to 0 at update 160 |
| `diag/status_frac/ok` | close to 1: almost every trajectory passes the diagnosis gate |
| `diag/json_fail_rate` | close to 0: the diagnoses are valid JSON |
| `diag/verify_pass_rate` | the fraction of diagnosis entries whose quote matches the cited step (about 0.85-0.92 early in training) |
| `diag/penalty_applied` | 1 |
| `diag/penalty_mean` | mean budget P per trajectory; it follows `diag/lambda` (P is capped at 9) |
| `diag/weights_version` | 0 for updates 1-30, then +1 every 10 updates: the prices are re-estimated after updates 30, 40, ... and used from the next update on |
| `episode/success_rate` | training success rate; it rises during training |
| `val/success_rate` | in-training validation every 5 updates on 32 sampled *seen* tasks at temperature 0.4. Only for monitoring; the reported number comes from Stage 3 |

If `diag/status_frac/ok` stays far below 1 or `diag/json_fail_rate` is high, the model, table
and prices probably come from different Stage-1 runs ([Troubleshooting](#troubleshooting)).

### Stage 3: Evaluation

```bash
bash run.sh evaluation runtime/ckpt/fault_alfworld_4b_s0/global_step_160/actor
```

The checkpoint is converted to a Hugging Face model next to it
(`.../global_step_160/actor_merged_hf`), then every one of the 134 unseen tasks is played
exactly once with greedy decoding (temperature 0, at most 30 steps, self-diagnosis off). The
result is written to `runtime/outputs/eval/alfworld/fault_alfworld_4b_s0_step160_unseen.json`
and summarised on the last line, for example:

```text
[aggregate] solved 122.0/134  (Pick 22.0/24 Look 18.0/18 Clean 29.0/31 Heat 20.0/23 Cool 18.0/21 Pick2 15.0/17)
```

The paper reports (Table 1, FAULT, Qwen3-4B-Instruct-2507): Pick 91.7, Look 100.0, Clean 93.5,
Heat 87.0, Cool 85.7, Pick2 88.2, All 91.0 (= 122/134 tasks).

Greedy decoding is deterministic in this setup, so repeated evaluations of the same checkpoint
give identical results (`EVAL_REPEATS=3` runs three passes and averages them). `evaluation.sh`
also accepts a Hugging Face model folder instead of an FSDP checkpoint, and `seen` as a second
argument for the 140 in-distribution tasks.

**Calibration (optional).** With the paper's FAULT-4B checkpoint (released,
[Released artifacts](#released-artifacts)):

```bash
bash scripts/fetch_artifacts.sh rl
bash run.sh calibrate models/FAULT-ALFWorld-Qwen3-4B
```

It must print `PASS`: exactly 122/134 with the family split above. A different total or split
means that your evaluation protocol differs ([Troubleshooting](#troubleshooting)), not noise.

### Released Artifacts

*Skip Stage 1, no teacher-API cost.*

The intermediate results of the paper run are released on Hugging Face:

<!-- TODO(authors): add the Hugging Face namespace/links for the three repositories below before release (scripts currently default to ANONYMOUS). -->

| Repository | Content | Size |
|---|---|---|
| `FAULT-ALFWorld-Qwen3-4B-diag-sft` (model) | the Stage-1 diagnosis-SFT model that the paper's RL run started from (float32, as loaded by that run), with its error table and initial prices | 17 GB |
| `FAULT-ALFWorld-Qwen3-4B` (model) | the final RL checkpoint of the paper run (update 160; Table 1: 91.0) | 8.3 GB |
| `FAULT-ALFWorld-coldstart` (dataset) | the Stage-1 data: 2,880 rollouts, teacher diagnoses, taxonomy, prices, diagnosis-SFT data, acceptance report, and the task-by-task evaluation of the final model | 380 MB |

`scripts/fetch_artifacts.sh` downloads them, checks every file against the repository's
checksums, and puts each file where the stages expect it. It never overwrites a different
existing file (to keep your own Stage-1 outputs, use a separate `FAULT_WORK`). Three ways to
use them:

**A. Check the evaluation against the paper's model** (about 10 minutes):

```bash
bash scripts/fetch_artifacts.sh rl
bash run.sh calibrate models/FAULT-ALFWorld-Qwen3-4B    # must print PASS: 122/134 with the paper's split
```

**B. Train FAULT from the paper run's starting point** (skips Stage 1 entirely):

```bash
bash scripts/fetch_artifacts.sh diag-sft
bash run.sh stage2
```

**C. Run Stage 1 without the teacher API:**

```bash
bash scripts/fetch_artifacts.sh coldstart
bash run.sh stage1     # no OPENAI_API_KEY needed: steps 1-6 reuse the released files,
                       # step 7 (diagnosis SFT) and step 8 (acceptance test) run locally
```

In C the diagnosis-SFT data are the paper run's own files (the release code rebuilds them byte
for byte from the released rollouts and taxonomy); the SFT training itself is not bit-for-bit
deterministic, so the resulting model differs slightly from the released one. Stage 1 still
needs the base model ([Installation](#installation), Step 5). The paper run's acceptance report
is placed next to yours as `reference_acceptance_report.json` for comparison.

---

<a id="hyper-parameters"></a>
<details>
<summary><b>Hyper-parameters (paper Table 3)</b></summary>

All values below are set by the launchers (`scripts/alfworld/_base.sh`,
`scripts/alfworld/stage2_train.sh`, `scripts/alfworld/stage1_coldstart.sh`) or are the defaults
of the FAULT config block (`patches/diag_block.yaml`, inserted into the trainer's config as
`algorithm.diag`). Any trainer setting can be overridden by appending Hydra overrides to the
command, e.g. `bash run.sh stage2 trainer.save_freq=20`.

**RL optimisation (Stage 2)**

| Setting | Value | Config key |
|---|---|---|
| Learning rate; warm-up | 1e-6; none (constant) | `actor_rollout_ref.actor.optim.lr`, `...lr_warmup_steps_ratio=0` |
| Updates; PPO epochs per update | 160; 1 | `trainer.total_epochs` (one batch per epoch), `actor_rollout_ref.actor.ppo_epochs` |
| PPO mini-batch (in step samples) | 256 | `actor_rollout_ref.actor.ppo_mini_batch_size` |
| Clipping; dual clip | 0.2 / 0.2; 3.0 | `actor_rollout_ref.actor.clip_ratio_{low,high}`, `clip_ratio_c` |
| KL loss (low-variance estimator); entropy bonus | 0.01; 0.001 | `actor_rollout_ref.actor.kl_loss_coef`, `entropy_coeff` |
| Loss aggregation | token mean | `actor_rollout_ref.actor.loss_agg_mode` |

**Rollouts and environment**

| Setting | Value | Config key |
|---|---|---|
| Tasks per update; trajectories per task (G) | 16; 8 | `data.train_batch_size`, `env.rollout.n` |
| Sampling | temperature 1.0, top-p 1, no top-k | `actor_rollout_ref.rollout.{temperature,top_p,top_k}` |
| Thinking mode | off | `+data.apply_chat_template_kwargs.enable_thinking=False` |
| Response / prompt length | 512 / 2048 tokens (prompt truncated on the left) | `data.max_response_length`, `data.max_prompt_length` |
| Step limit; history in the prompt | 30; 5 previous steps | `env.max_steps`, `env.history_length` |
| Reward | 10 for success, 0 otherwise | ALFWorld environment |
| Invalid-action penalty | 0.1 | `actor_rollout_ref.actor.invalid_action_penalty_coef` |
| Discount gamma | 0.95 | `algorithm.gamma` |

**Advantage (GiGPO)**

| Setting | Value | Config key |
|---|---|---|
| Estimator | GiGPO (episode channel + omega x step channel) | `algorithm.adv_estimator=gigpo` |
| omega | 0.8 | `algorithm.gigpo.step_advantage_w` |
| Normalisation | mean centring (no division by the standard deviation) | `algorithm.gigpo.mode=mean_norm` |
| Anchor-state similarity | 0.95 | `algorithm.gigpo.similarity_thresh` |

**Self-diagnosis (Stage 2)**

| Setting | Value | Config key |
|---|---|---|
| Diagnoser | the policy itself, served by the rollout engine | `algorithm.diag.backend=policy_vllm` |
| Diagnoses per trajectory M; temperature | 3; 0.7 (top-p 1) | `algorithm.diag.n_samples`, `temperature` |
| Max new tokens; max errors per diagnosis | 1024; 5 | `algorithm.diag.max_completion_tokens`, `max_errors` |
| Trajectory rendering budget | 16,000 tokens (longer trajectories keep the first 4 and last 6 steps in full) | `algorithm.diag.max_prompt_tokens`, `keep_head_steps`, `keep_tail_steps` |
| Quote verification | at least 8 characters, case-sensitive, at the cited step | `algorithm.diag.verify.*` |
| Trajectory gate | >= 2 of 3 diagnoses parsable, and a majority reports the true outcome | `algorithm.diag.vote_ratio`, `require_outcome_agreement` |

**Score, budget and allocation**

| Setting | Value | Config key |
|---|---|---|
| Score features | rates of the pricing classes (count / trajectory length) | `algorithm.diag.score.level=l2`, `rate_norm=True` |
| First-error boost b (score) and b_loc (allocation) | 1.5 (one key sets both) | `algorithm.diag.score.first_error_boost` |
| Rule detectors in the allocation weights | repeated failed action 1, invalid action 0.5, action cycle 1 (never in the score) | `algorithm.diag.prog.weights`, `score.prog_weight=0` |
| Penalty strength lambda | 26.5 for the first 10 updates, then cosine decay from 79.5 to 0 at update 160 | `algorithm.diag.penalty.{lambda_warmup,lambda0,warmup_steps,schedule}` |
| Budget cap | P = min(lambda x S, 0.9 x 10 = 9) | `algorithm.diag.penalty.{max_ratio_to_outcome_gap,outcome_gap,enforce_max_ratio}` |
| Redistribution | conserved over the diagnosed steps, into both advantage channels | `algorithm.diag.penalty.mode=potential` |

The two lambda values are 1 x and 3 x T̄ = 26.5, the mean trajectory length in the first
update of the paper's diagnosis-SFT model (logged as `episode/length/mean` at update 1). They
are fixed constants in the launcher (`LAMBDA_WARM`, `LAMBDA_PEAK`).

**Online price refits**

| Setting | Value | Config key |
|---|---|---|
| First refit; interval; window | update 30; every 10 updates; last 50 updates | `algorithm.diag.slope.{min_steps_before_first_fit,refit_every,window_steps}` |
| Support required | >= 30 non-zero records per class; >= 20 informative task groups; successes >= 10 x number of classes | `algorithm.diag.slope.{min_count_active,min_informative_groups,min_events_per_param}` |
| Estimator | conditional logit with Firth correction, coefficients bounded to [-8, 8] | `algorithm.diag.slope.{firth,beta_clip}` |
| Ridge shrinkage rho_u | 1 through update 20, then linear to 0.1 at update 100 | `algorithm.diag.slope.rho_*` |
| Moving average nu (sign-gated) | 0.7 x previous + 0.3 x new fit, only when the new fit is <= 0 | `algorithm.diag.slope.{ema_old,ema_new,sign_flip_policy}` |

**Cold start (Stage 1)**

| Setting | Value | Where |
|---|---|---|
| Collection | 180 training tasks x 8 rollouts, from the base model and from the GRPO checkpoint after 20 updates (mean-centred GRPO) | `stage1_coldstart.sh` steps 1-2 |
| Teacher | GPT-5.6 Sol, temperature 0, one diagnosis per trajectory | `configs/coldstart.yaml` |
| Taxonomy | growth pass (chunks of 25 labels) then assignment pass; classes with fewer than 5 labels merged back into their family | `coldstart/converge_table.py` |
| Pricing classes; initial prices | >= 10 verified hits, top 60% by frequency; conditional logit + Firth + ridge (rho = 0.5), length covariate T / T_max | `coldstart/fit_beta0.py` |
| Diagnosis-SFT data | 200 held-out trajectories (round robin over checkpoint x outcome x task type); teacher diagnosis JSON as target; prompts rendered with a 12,288-token budget | `coldstart/export_sft.py` (defaults) |
| Diagnosis SFT | full-parameter, lr 1e-5, 10% warm-up then cosine, 2 epochs, global batch 32 | `coldstart/train_sft.sh` |
| Acceptance test | 3 diagnoses per held-out trajectory, >= 2 votes; thresholds precision >= 0.75, recall >= 0.50, dominant step within +-2 >= 0.60, off-table rate <= 0.10 | `coldstart/acceptance.py` |

**Evaluation**: 134 unseen tasks, each played once, greedy decoding, at most 30 steps
(`scripts/alfworld/evaluation.sh`).

</details>

<a id="baselines-and-ablations"></a>
<details>
<summary><b>Baselines and ablations</b></summary>

Each row trains from the Stage-1 model with one change; give every run its own `ARM` (the
run name, and therefore the checkpoint folder, is derived from it), then evaluate its
`global_step_160` as in Stage 3. Extra Hydra overrides go after `stage2`.

| Paper row | Command |
|---|---|
| FAULT | `bash run.sh stage2` |
| GiGPO (diag-SFT): diagnosis monitored, no penalty | `ARM=gigpo_dsft bash run.sh stage2 algorithm.diag.penalty.enable=False` |
| GRPO (diag-SFT) | `ARM=grpo_dsft bash run.sh stage2 algorithm.diag.penalty.enable=False algorithm.adv_estimator=grpo` |
| w/o online pricing (fixed prices, no cap) | `ARM=no_online_pricing bash run.sh stage2 algorithm.diag.weights.online_update=False algorithm.diag.penalty.enforce_max_ratio=False` |
| Cosine lambda -> constant lambda | `ARM=constant_lambda bash run.sh stage2 algorithm.diag.penalty.schedule=constant` (26.5 for the first 10 updates, then 79.5) |
| Shared diagnoser -> fixed judge | serve the Stage-1 model as a frozen judge on separate GPUs, e.g. `vllm serve models/Qwen3-4B-Instruct-2507-alfworld-diag-sft --served-model-name judge --port 8000`, then `OPENAI_BASE_URL=http://<judge host>:8000/v1 OPENAI_MODEL=judge OPENAI_API_KEY=EMPTY ARM=fixed_judge bash run.sh stage2 algorithm.diag.backend=frontier algorithm.diag.penalty.schedule=constant` |
| GRPO + diagnostic penalty (earlier trajectory-level design) | `ARM=grpo_traj_penalty bash run.sh stage2 algorithm.adv_estimator=grpo algorithm.diag.penalty.mode=trajectory` (the other score and scale settings of that design, App. D.6, are not reproduced by this override) |
| GRPO / GiGPO from the base model | `MODEL_PATH=models/Qwen3-4B-Instruct-2507 ARM=grpo bash run.sh stage2 algorithm.diag.enable=False algorithm.adv_estimator=grpo` and `MODEL_PATH=models/Qwen3-4B-Instruct-2507 ARM=gigpo bash run.sh stage2 algorithm.diag.enable=False` (shared settings of this repository) |

</details>

<a id="implementation-notes"></a>
<details>
<summary><b>Implementation notes</b></summary>

Details that the equations leave open, as implemented:

* **Quote verification** compares whitespace- and Unicode-normalised text (curly quotes folded,
  leading and trailing punctuation of the quote ignored), case-sensitive, at least 8
  characters, at the cited step only. The teacher's entries in Stage 1 use the same check
  case-insensitively and also accept the neighbouring steps (+-1).
* **Trajectory gate and imputation.** With exactly two parsable diagnoses, a one-to-one tie on
  the outcome passes the gate. Trajectories that fail the gate get the batch mean score of
  same-outcome trajectories that passed; if there is none, a moving average of earlier batch
  means; before any such mean exists, 0.5 (failures) or 0 (successes). Imputed trajectories
  never enter the price refit.
* **First-error boost.** One config key (`score.first_error_boost`) sets both b in the score
  and b_loc in the allocation. In the allocation, the boost multiplies the weight of the
  earliest step that carries a verified diagnosis entry or a rule-detector hit; if that step's
  weight is 0 (e.g. its only entry is a zero-priced class), no step is boosted.
* **Rule detectors** (repeated failed action, invalid action, action cycle) add their weights
  to the allocation weights only; they never enter the score S. When no step has a positive
  weight, the whole budget goes to the last step.
* **Invalid-action penalty** (0.1) is subtracted from the episode score and from the step
  returns, before the diagnostic share.
* **Rendering budget.** The diagnosis prompt shows the whole trajectory up to 16,000 tokens
  during RL; the diagnosis-SFT data and the acceptance test were rendered with 12,288 tokens.
  Longer trajectories keep their first 4 and last 6 steps in full.
* **Resume.** The diagnosis state (prices, refit window, moving averages) is saved with every
  checkpoint and reloaded when a run is resumed; it is reloaded at the end of the first update
  after the resume, so that one update uses the initial prices.
* **Reproducibility.** Evaluation is deterministic. Training is not bit-for-bit reproducible:
  the trainer pads every batch to a multiple of 256 step samples with randomly chosen
  duplicates (an unseeded random choice in the base trainer), and the order in which training
  games are drawn depends on `env.seed` and on the file system's directory order. Two runs
  with the same seed on the same machine collect identical trajectories and diagnoses in their
  first update; the batch padding, and from then on the training, differ.

</details>

<a id="troubleshooting"></a>
<details>
<summary><b>Troubleshooting</b></summary>

| Symptom | Cause and fix |
|---|---|
| `bash run.sh check` fails on a package version | the environment differs from `envs/environment.yml`; recreate it, or install `envs/requirements-lock.txt` |
| `valid_unseen` does not have 134 games | `ALFWORLD_DATA` points to the wrong folder, or `alfworld-download` did not finish; run it again with `ALFWORLD_DATA` exported |
| `ModuleNotFoundError: textworld / alfworld / gymnasium` | the environment was not created from `envs/environment.yml` |
| `run.sh: the trainer is not set up yet` | run `bash setup.sh` (after moving or copying the repository, run it again; it repairs the link) |
| flash-attn build fails | `nvcc` missing or not CUDA 12.x ([Installation](#installation), Step 3); lower `MAX_JOBS` if the build runs out of memory |
| Ray error about a socket path being too long | set `RAY_TMPDIR` to a short path, e.g. `export RAY_TMPDIR=/tmp/ray` |
| `GPUs still busy` or CUDA out of memory at start | another process uses the GPUs; check `nvidia-smi` |
| Stage 2 starts from update 0 although a run existed | the run name changed; relaunch with the same `EXP` / `ARM` / `RUN_SEED` |
| `diag/status_frac/ok` low or `diag/json_fail_rate` high | `MODEL_PATH`, `TABLE` and `WEIGHTS` must come from the same Stage-1 run |
| Stage 1 stops at step 3 | teacher API error or missing `OPENAI_API_KEY`; run `bash run.sh stage1` again (finished calls are cached) |
| Calibration prints `FAIL` | the evaluation protocol differs: check `bash run.sh check`, the package versions, and that `setup.sh` was run (exact-once evaluation hook) |
| A model cannot be loaded "from the Hub" | the launchers run offline (`HF_HUB_OFFLINE=1`): pass local model folders |

</details>

<a id="paper-to-code-map"></a>
<details>
<summary><b>Paper-to-code map</b></summary>

| Paper | Code |
|---|---|
| Diagnosis prompt (Figure 6), trajectory rendering | `diagnosis/prompts.py` (`DIAG_SYSTEM`, `DIAG_SCHEMA_TEXT`, `DIAG_USER`, `render_trajectory`) |
| Entry verification and trajectory gate (App. B.2) | `diagnosis/verify.py`, `diagnosis/diagnose.py` |
| Soft counts, rates, earliest class (Eq. 9) | `diagnosis/diagnose.py` (`DiagnosisEngine.diagnose_and_annotate`) |
| Score S (Eqs. 4, 21) | `diagnosis/score.py` (`s_llm_l2`) |
| Schedule lambda_u (Eq. 22) | `diagnosis/score.py` (`lambda_at`) |
| Budget and cap (Eq. 23) | `diagnosis/penalty.py` (`compute_penalties`) |
| Localization weights with b_loc (Eq. 24) | `diagnosis/step_attrib.py` (`per_step_weight`) |
| Conserved redistribution (Eqs. 25, 27) | `diagnosis/potential_penalty.py` (`apply_potential`) |
| Dual-channel advantage and actor loss (Eqs. 6-8, 28) | `framework/gigpo/core_gigpo.py`, PPO loss in `framework/verl/` |
| Conditional logit + Firth + ridge (Eqs. 3, 14) | `diagnosis/slope_tracker.py` (`fit_conditional_logit_map`) |
| Prices, anchor, sign-gated moving average (Eqs. 17, 19, 20) | `coldstart/fit_beta0.py`, `diagnosis/slope_tracker.py` (`SlopeTracker`) |
| Online refit schedule and support checks (App. B.3.5) | `diagnosis/slope_tracker.py`, `diagnosis/loops.py` |
| Teacher diagnosis and taxonomy construction (Sec. 2.2, App. B.1) | `coldstart/frontier_diagnose.py`, `coldstart/converge_table.py`, `configs/coldstart.yaml` |
| Pricing classes and initial fit (App. B.3.4) | `coldstart/fit_beta0.py` |
| Diagnosis SFT (Eq. 2) and acceptance (App. D.5) | `coldstart/export_sft.py`, `coldstart/train_sft.sh`, `coldstart/acceptance.py` |
| Hooks into the trainer | `patches/apply_patches.py`, `patches/diag_block.yaml` |

</details>

---

## Repository Structure

```text
.
├── README.md
├── run.sh                    # single entry point: bash run.sh <check|stage1|stage2|evaluation|calibrate>
├── setup.sh                  # connects diagnosis/ to the trainer and applies FAULT's hooks (Stage 0)
├── diagnosis/                # FAULT during RL: self-diagnosis, verification, score, budget,
│                             #   step redistribution, online price refits
├── coldstart/                # Stage 1: rollout collection, teacher diagnosis, taxonomy, initial
│                             #   prices, diagnosis-SFT data, SFT training, acceptance test
├── patches/                  # FAULT's hooks into the trainer (apply_patches.py) + config block
├── configs/coldstart.yaml    # teacher model settings (Stage 1)
├── scripts/
│   ├── common.sh             # paths and runtime environment shared by all launchers
│   ├── check_setup.py        # Stage 0 check
│   ├── fetch_artifacts.sh    # downloads the released models and cold-start data (Released Artifacts)
│   └── alfworld/             # stage1_coldstart.sh, stage2_train.sh, evaluation.sh, calibrate_eval.sh, ...
├── envs/                     # environment.yml (conda) and requirements-lock.txt (exact versions)
├── assets/alfworld/4b/       # the paper run's error table, initial prices and acceptance report
├── assets/figures/           # paper figures used in this README (downloaded from arXiv)
├── results/online_price_fits/  # raw online price refits behind Appendix E.3
├── prompts/README.md         # where every prompt is defined
└── framework/                # the base RL trainer (third-party: verl / verl-agent; see framework/README.md)
```

Everything the stages produce goes to `runtime/` (data, checkpoints, logs, outputs) and
`models/` (base and fine-tuned models), both inside the repository by default.

## Citation

If you find FAULT useful in your research, please cite:

```bibtex
@article{zhu2026fault,
  title   = {My FAULT: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning},
  author  = {Zhu, Yihua and Liu, Qianying and Qiao, Weixu and Ren, Xuan and Xu, Weiwei and Li, Wenbo and Wang, Wei and Chen, Ruijia and Luan, Xinmiao and Luo, Yin and Huang, Hao and Zheng, Xiang and Shimodaira, Hidetoshi},
  journal = {arXiv preprint arXiv:2610.01161},
  year    = {2026}
}
```

## Acknowledgements

FAULT is built on the shoulders of open-source projects:
[verl](https://github.com/volcengine/verl) and [verl-agent](https://github.com/langfengQ/verl-agent)
(the RL trainer shipped in `framework/`), [ALFWorld](https://github.com/alfworld/alfworld)
(the text-game environment), and [Qwen](https://github.com/QwenLM/Qwen3) (the base model).
We thank the authors of these projects for releasing their code and models.

## License

* `framework/`: third-party trainer code under the Apache License 2.0 (verl, verl-agent;
  `framework/LICENSE-APACHE-2.0`, attributions in `framework/Notice.txt`) and the MIT License
  (upstream agentic-RL framework, `framework/LICENSE`); the vendored ALFWorld interface keeps
  ALFWorld's MIT License (`framework/agent_system/environments/env_package/alfworld/alfworld/LICENSE`).
* Model weights (Qwen3) and the teacher API are subject to their own terms.
<!-- TODO(authors): add the license of FAULT's own code (diagnosis/, coldstart/, patches/, scripts/, configs/) before release. -->