# E2 leakage audit

Question: did information from earlier results reach the E2 evaluation (validation 35-49 and test 0-49)? This audit uses only git history and saved files. Nothing was run. Branch `research/e2-test-confirm`. Times are Pacific (-0800) unless marked Z.

## Summary

| Arm | What its designer saw before E2 | Verdict |
|---|---|---|
| `bsg2_m` | Post hoc analysis of the confirmation study (test 0-49, Nov 2-3); debug runs on val 0-4. Frozen before E1, never changed after. | **Not blind.** Test 0-49 is a replication on seen episodes. Val 35-49 is clean for bsg2's design, with two small exceptions (section 2). |
| `opus_code_m` | Opus saw no logs or results, but the prompt was written by a Claude session that knew E1, bsg2 and the confirmation analysis. Several prompt sentences carry design knowledge (section 3). | **Blind in data, not blind in prompt.** |
| `gen_iter` | Train episodes 0-9 only, by mechanical feedback. | **Clean** (section 4). |
| `mm_m` | MEMI's released fields and subgoal prompts (optimized by MEMI's authors on train), split by a script on Nov 1. | **Clean** with respect to our val/test results (section 5). |
| `ld_m`, `kb_m` | Our ledger and KB code, last changed Nov 1, before the confirmation run. | **Clean** with respect to our val/test results (section 5). |

## 1. bsg2: freeze and run times

| Event | Commit / file | Time |
|---|---|---|
| Confirmation study reads test 0-49 (9 arms) | ledger READ `67df681ec8d4ee4d` | 2026-11-02 17:05Z |
| bsg2 written and frozen; E1 manifest frozen | `79434cf`, `arbiter_kb/bsg2_memory.py` | 2026-12-08 09:35 |
| E1 report (val 5-34 results) | `e7251ae` | 2026-12-08 17:09 |
| E2 prereg | `a795682`, amended `3adb9ba` | 17:58, 18:00 |
| Val 35-49 manifest frozen | `454217f` | 18:54 |
| Val 35-49 report written | `results/e2/val_heldout_report.json` (mtime) | 20:30 |
| Test 0-49 manifest frozen, ledger FREEZE | `d0589b2`, `7b035dc5f3927fef` | 19:05 (03:05Z Dec 9) |
| Test report written | `results/e2/test_report.json` (mtime) | 21:21 |

- `bsg2_memory.py` has exactly one commit, `79434cf`. It did not change after E1 or after any E2 result.
- Between `79434cf` and `d0589b2` the only code changes are `arbiter_kb/opus_code_memory.py` (new), `stress/mop_policy.py` and `stress/common_policy.py` (the diff only adds the `opus_code_m` and `gen_iter` arms; nothing on the bsg2, mm, ld or kb paths), and `scripts/e2_report.py`, `e3_gen_iter.py`, `e4_opus_code.py`. `params.json`, the KB, the detectors and the bridge are unchanged.
- The matched policy files (`results/memory_or_policy/g0/memi_split/<Task>/policy_matched.txt`) still hash to the sha256 values frozen in the G1 manifest on Nov 1 (checked for all five tasks).
- The E2 report states that each set ran from one commit with a clean tree (val `454217f`, test `d0589b2`). The per-row run directories are on the pod, not on this Mac, so I could not re-check the row provenance here.

**What bsg2's design saw.** The E1 manifest states it: "post hoc design after confirmation_20261102T170540Z" and "developed on val 0-4 only (bsg2_debug1: 22/25; bsg2_debug2 re-ran the 3 failures: StopCube ep1, VideoRepick ep2/ep3)". The gen smoke used val 0-1. So the design used the confirmation's test 0-49 failure analysis plus val 0-4. E1's val 5-34 results came after the freeze and could not shape bsg2.

## 2. Was validation 35-49 used before E2?

The E2 prereg and report say "no study has run these episodes". That is **not exactly true**. `results/memory_or_policy/g0/episode_supply.json` (G0, Nov 1) records:

- **VideoUnmaskSwap val 35, 37, 39, 40, 41, 43, 44, 45: run before** (October, main NOTES "GPT-6-Astra VideoUnmaskSwap val pilot" and the pod's "Astra K on two-pick goals"; a different system, before the memory-or-policy study). Val 36, 38, 42, 46-49: goal text read only.
- **RouteStick, SwingXtimes and StopCube val 49:** run in the G0 executor preflight (scripted fixed commands, no model call; `results/memory_or_policy/g0/preflight*/<Task>_val49`) and rendered in the G1 prompt probe (`results/memory_or_policy/g1_prep/probe/*_val49.json`). All three were scripted failures.
- RouteStick, SwingXtimes, StopCube 35-48 and VideoRepick 35-49: no earlier use found.

I found no sign that these October or G0 outputs were used to design bsg2 (bsg2's stated dev set is val 0-4, and the October VideoUnmaskSwap runs predate the BSG line). But the claim "never touched" should be corrected to "never used for design; 8 VideoUnmaskSwap episodes were run by an earlier, unrelated system, and val 49 of three tasks ran a scripted preflight". A free sensitivity check: recompute the val 35-49 contrasts without these 11 pairs (needs the row files from the pod).

## 3. opus_code_m: the prompt

- **Who and when.** The Claude session working in this branch wrote `scripts/e4_opus_code.py` and `experiments/e4_opus_code/task_info.json` at `dcf74fb` (18:41), after the E1 report (17:09) and after the gen_iter rounds. The author therefore knew E1's results, the bsg2 code and the confirmation analysis. Opus itself received one user message and no logs.
- **Exact prompt.** `experiments/e4_opus_code/log/write.json`, field `prompt` (10,593 characters), system "You are an expert robotics software engineer. Answer with one Python module in a single ```python block." Its sections: HOW THE CONTROLLER WORKS; THE TASKS (example goals and menus); THE INPUT YOUR MODULE RECEIVES (dataclasses); BUILDING BLOCKS (KB API); THE INTERFACE; REQUIREMENTS.
- **Example goals.** All 13 goal strings in `task_info.json` appear verbatim in the gen_iter train-episode logs (train 0-9). No val or test goal is in the prompt.

**Sentences that may carry knowledge from E1, bsg2 or the confirmation analysis:**

| Prompt text | Risk | Why |
|---|---|---|
| "Track ids are assigned by geometric continuity, not by the simulator, so a track can occasionally follow the wrong object after objects pass close to each other." | Medium | A hint to prefer identity reasoning over raw tracks; it is a true property of the bridge, but the author knew identity errors mattered. |
| "It never sees earlier steps again. ... Your module is the controller's only memory" | Low | A true description of the fresh-call harness; it is needed to state the task. |
| "Note uv is (column, row), while the controller's points are [row, col]." | Low | Interface fact. |
| The whole BUILDING BLOCKS section (added in v2) | **High** | It offers exactly the blocks bsg2 uses (KB, `believe_inside`, `Detectors`, action evidence `pick_up / release / press / hold_above`). |
| "build the KB ... (meta restricted to CORE_CLASSES objects ...) ... A separate Detectors instance per phase (demonstration / execution) gives the robot's own action evidence." | **High** | This is bsg2's construction (`bsg2_memory.py` lines 86-89: core = CORE_CLASSES objects, one `Detectors` for video and one for execution), told as a usage note. |
| "text() returns a compact view, at most about 60 lines, specific to the task, with what the controller needs for its next choice and its point." | Medium | "Specific to the task" is the central lesson of E1 (task-specific view beats a generic table). |

Not found in the prompt: counting only while holding, "move to the top of the target" counts as a swing, identity over location, the highest-lifted cube, StopCube arrival timing, the RouteStick path, or "no world coordinates".

- **v1 versus v2.** v1 (`log/write_v1.json`) had no BUILDING BLOCKS section and asked for numpy-only code; its answer was cut off at 32,000 tokens. The v2 prompt differs only by the added BUILDING BLOCKS section, `params` in `__init__`, and the requirements line; the v1 answer was not sent to Opus. The truncation influenced the author's decision to add the KB API (commit `700cdae`: "add the KB/BSG building-block API"), so the second prompt was shaped by the author, not by Opus's v1 content.
- **Smoke test.** `smoke()` uses synthetic frames (sine-wave positions, fixed objects `cube_red`, `bin_0`, ...) and the first train example goal per task. No real episode data. v2 passed without a fix call.

## 4. gen_iter

- Designs `gi_r1`-`gi_r3` were revised from train episodes 0-9 of each task; every round log records `train_episodes: [0..9]`. Round 0 used train episode 0.
- The feedback logs (`experiments/e3_gen_iter/log/r*_*.json`) contain no `val`, `test`, `validation`, `bsg2`, `E1`, `kb_m` or `mm_m`. The word "confirmation" appears only inside the model's own text ("confirmation rules", "pending confirmation").
- The revision prompt is fixed in `scripts/e3_gen_iter.py` and is generic ("Write general rules, not rules for these particular episodes").

## 5. mm_m, ld_m, kb_m and the matched policy

- **MEMI fields and subgoal prompt.** Source: MEMI's released `artifacts/gpt/policy_prompts/optimized_luna.json` at MEMI commit `bb6c37ce6c14bd1a204c86a91cc0cb36f565a1f0`. MEMI's authors optimized it on their own decision data (RoboMME train 0-99 per task; G0 counted a MEMI train 90 / dev 10 split within 0-99). Our only edit is the section-level split into fields and policy by `scripts/memi_prompt_split.py` (G0, `368f054`, 2026-11-01 04:34), with field-name substitution. This happened before the confirmation run (Nov 2) and before E1/E2. The files were later moved but not changed (hashes match).
- **Ledger (`ld_m`) and KB view (`kb_m`).** `arbiter_kb/mop_memory.py` (`PreregLedger`, `KBMemory`), written by our Claude sessions on Nov 1 (`0ce4de1`, review fixes `bec54dd`, `aa16b00` at 07:50). No change since, so nothing after the confirmation study or E1. The ArbiterKB rules and `params.json` were last changed on Oct 30 (`6ee63b8`).
- **Tuning on our results.** None of these files changed after any val or test result of the memory-or-policy line. They are not "blind" in the sense of never seeing data: MEMI was optimized on train by its authors, and the ledger and KB were developed on earlier validation work in October. But none saw val 35-49 or test 0-49 results.
- **Matched policy.** In the "m" setting every arm (`mm_m`, `ld_m`, `kb_m`, `bsg2_m`, `opus_code_m`) gets the same system text: MEMI's FullHist `SYSTEM` + a memory note + "TASK POLICY" + MEMI's subgoal text for the task (`policy_matched.txt`). The memory note is `MM_NOTE` for `mm_m` (it asks the model to write field updates) and `MEMORY_NOTE` for the others. `gen_iter` writes its own policy.

## 6. Seeds, episodes and controller settings

- Both E2 manifests extend `e2_base_v1.json` → `e1_task_view_v1.json` → G1. Within each set every arm has the same split, episode list, observation seed `73301`, bridge `memi_named`, clean mode, model `openai/gpt-6-luna`, low effort, 50-decision cap and executor. The diff of the three manifests shows only arms, episodes, notes, cost stops and the host.
- Host: E1 ran on the Mac (Docker, CPU rendering); E2 ran all arms on the RunPod 4090 pod. Within a set, all arms share the host.

## 7. Corrections to make in the E2 report

1. Replace "No study had run these episodes" with the exact exceptions in section 2.
2. Describe `opus_code_m` as "blind to data, but its prompt was written after E1 and includes the bsg2 building blocks and their usage pattern", not "without failure data" alone.
