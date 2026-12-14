# Neo-SMPA

Neo-SMPA is a robot controller built on the classical sense-model-plan-act design. A language model writes one task program (a step table, a small state machine) per task before the robot moves. At run time a fixed interpreter runs the table and no language model is called.

The system has four parts.

| Part | SMPA step | What it does | Code |
| --- | --- | --- | --- |
| Planning | plan | Step tables written by Claude Opus 5.5, and the interpreter that runs them | [`arbiter_kb/memmod/programs/rci/`](arbiter_kb/memmod/programs/rci/), [`arbiter_kb/memmod/primitives.py`](arbiter_kb/memmod/primitives.py), prompt: [`experiments/recipe_design/prompt_r0_rci.txt`](experiments/recipe_design/prompt_r0_rci.txt) |
| Perception | sense | Reimplementation of the HODOR pipeline (Grounding DINO, SAM, Cutie) | [`stress/`](stress/) |
| Memory | model | Three layers: L1 record, L2 facts, L3 queries | [`arbiter_kb/memmod/`](arbiter_kb/memmod/) ([README](arbiter_kb/memmod/README.md)) |
| Action | act | Translator and pi0.5 policy; RoboMME's menu executor when the other parts are tested alone | [`stress/pi05_subgoal.py`](stress/pi05_subgoal.py) |

Results on five RoboMME tasks (50 test episodes each):

| Stage | Perception | Action | Result |
| --- | --- | --- | --- |
| 1 | from the simulator | menu executor | 247 of 250 |
| 2 | HODOR | menu executor | 216 of 250 |
| 3 | HODOR | pi0.5 policy, one seed, four tasks | 146 of 200 (73.0%) |

These results cover five tasks with a fixed structure. Stage 3 uses one policy seed.

This branch is a snapshot of the research code in one commit. The code was developed under the working name ArbiterKB, which is why the Python package is called `arbiter_kb`. Some documents refer to internal working notes (`ai/`) that are not part of this repository.

## Earlier study: ArbiterKB

ArbiterKB is a structured memory module for robot manipulation. It builds a knowledge base from perception and robot state, records the evidence behind its beliefs, and renders a view for a language-model controller. The completed **Memory or policy?** study asks how much task-specific instructions help when the executor stays fixed and the controller is given different forms of memory.

This research branch contains the experiment history. The [study publication branch](https://github.com/vinzppp/neo-smpa/tree/codex/research-publication) is the maintained starting point for readers.

## Start here

| If you want to… | Open |
| --- | --- |
| Read the completed experiment and its limitations | [Confirmation report](paper/CONFIRMATION_MEMORY_OR_POLICY_REPORT_ZH.md) |
| Inspect the results or the frozen protocol | [Evidence index](https://github.com/vinzppp/neo-smpa/blob/codex/research-publication/docs/RESEARCH_INDEX.md), [aggregate JSON](results/robomme_common/memory_or_policy_confirmation/confirmation_20261102T170540Z/confirmation_report.json), [frozen manifest](experiments/memory_or_policy_confirmation_v1.json) |
| See the memory module work on saved examples | [Executed midpoint notebook](https://github.com/vinzppp/neo-smpa/blob/codex/research-publication/paper/notebook/arbiterkb_midpoint.ipynb) |
| Understand the environment and which files are needed to reproduce the analysis | [Reproducibility guide](https://github.com/vinzppp/neo-smpa/blob/codex/research-publication/docs/REPRODUCIBILITY.md) |

The midpoint notebook covers the earlier offline prototype. The confirmation report covers the later closed-loop RoboMME comparison.

## How to navigate the repository

The reading order is **confirmation report → executed notebook → implementation**. Start with the report to see the question, comparison, and results. Open the midpoint notebook to inspect saved examples of the earlier memory prototype. Then follow the code links below to see how the observations, memory, and controller fit together.

| Folder | What you will find |
| --- | --- |
| [`paper/`](https://github.com/vinzppp/neo-smpa/tree/codex/research-publication/paper) | The completed study report and the executed midpoint notebook |
| [`arbiter_kb/`](arbiter_kb/) | The memory implementation, belief updates, and the views sent to the controller |
| [`experiments/`](experiments/) | Frozen run configurations, including the model, tasks, and comparison conditions |
| [`results/robomme_common/`](results/robomme_common/) | Saved aggregate results and recorded environment for the closed-loop study |
| [`results/latest/`](results/latest/) | Earlier prototype and perception results |
| [`stress/`](stress/) and [`scripts/`](scripts/) | Experiment execution and analysis |
| [`tests/`](tests/) | Small examples and regression checks for the implementation |

### Reading the labels

- **`M0`, `M1`, …** are early development milestones. The milestone walkthroughs document prototype behavior.
- **`G`** is the earlier perception study that measured when the tracker mixed up container identities. The midpoint notebook uses its saved observations.
- **`_g` and `_m`** identify generic and matched task instructions in the confirmation results. For example, `fh_g` and `fh_m` use the same Full History memory with different instructions.

## How ArbiterKB works

1. **Observe.** The observation bridge converts simulator or perception records into named objects and events.
2. **Update memory.** The KB records object state and relations, including containment hypotheses when an object is hidden. Beliefs carry supporting evidence, and later observations can revise them.
3. **Present context.** The controller view turns relevant facts, uncertainty, and event history into text that the model can use to choose its next action.
4. **Execute and score.** In the confirmation study, the shared RoboMME `multi_choice` executor carries out the selected action. The study harness records the outcome, timeouts, and infrastructure retries.

| Component | Where to look |
| --- | --- |
| Beliefs, evidence, and memory updates | [KB](arbiter_kb/kb.py) and [belief types](arbiter_kb/beliefs.py) |
| How memory reaches the model | [Views](arbiter_kb/views.py) and [controller](arbiter_kb/controller.py) |
| Memory variants used in the completed study | [Memory implementations](arbiter_kb/mop_memory.py) |
| Execution, pairing, and retries | [Common harness](stress/common_harness_pod.py) |
| Analysis and report generation | [Confirmation analysis](scripts/confirmation_report.py) |

## What the completed study found

The experiment compared four memory variants with generic and matched task instructions, plus stock MEMI. It used GPT-6 Luna and a common executor across 250 paired task–episode blocks, for **2,250 scored attempts**. The five tasks were RouteStick, SwingXtimes, VideoUnmaskSwap, StopCube, and VideoRepick.

| Memory | Generic instructions | Matched task instructions |
| --- | ---: | ---: |
| Full History | 30.4% | 49.2% |
| Event Ledger | 41.6% | 47.2% |
| Learned Memory Fields | 37.6% | 80.0% |
| Relational KB | 22.4% | 34.0% |

Stock MEMI achieved **85.2%**. Across the four memories, matched instructions improved success by **19.6 percentage points** on average (95% CI **16.1–23.1**). Transferring those instructions to Full History recovered about **34%** of the stock MEMI advantage over generic Full History, below the preregistered half-gain threshold. The evidence does not establish equivalence among the memory variants. MEMI's learned fields can also carry action guidance, which limits attribution to memory structure alone. See the [confirmation report](paper/CONFIRMATION_MEMORY_OR_POLICY_REPORT_ZH.md) for task-level counts and uncertainty.

## Run the offline checks

Use Python 3.10 or newer. To start from the branch with the completed study:

```sh
git clone --branch codex/research-publication https://github.com/vinzppp/neo-smpa.git
cd arbiterkb
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -rs tests
python scripts/quality.py
```

The standard tests run on a CPU without model calls. The MEMI integration tests require the pinned external MEMI environment. The G perception test requires the saved perception files under `data/g_perceived/`. See the [reproducibility guide](https://github.com/vinzppp/neo-smpa/blob/codex/research-publication/docs/REPRODUCIBILITY.md) for those dependencies.

## Inspect or reproduce the experiment

- **Inspect the results.** Use the saved [aggregate JSON](results/robomme_common/memory_or_policy_confirmation/confirmation_20261102T170540Z/confirmation_report.json) and [confirmation report](paper/CONFIRMATION_MEMORY_OR_POLICY_REPORT_ZH.md).
- **Recompute the paired statistics.** Use the frozen manifest, the analysis script, and the original per-attempt records. Contact the maintainer for those records. The published aggregate cannot reconstruct the paired intervals by itself.
- **Rerun the closed loop.** Use the [recorded environment and source revisions](https://github.com/vinzppp/neo-smpa/blob/codex/research-publication/docs/RESEARCH_INDEX.md), including the pinned MEMI and RoboMME/ManiSkill code, simulator data, and access to the recorded model. The manifest records the original run configuration and provenance.
