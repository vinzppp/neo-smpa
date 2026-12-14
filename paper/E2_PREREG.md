# E2 pre-registration: test-split confirmation of the task view (bsg2), plus the E3' gen_iter arm

Written and committed before any E2 or E3' run. Branch `research/e2-test-confirm`, from `e7251ae` (E1 report).

## 1. What is being tested

E1 (exploratory, validation episodes 5-34) found that the task-specific belief view `bsg2_m` succeeded in 128 of 150 episodes. The paired gains were +0.57 over `kb_m`, +0.44 over `ld_m` and +0.09 over `mm_m`. E2 runs the same frozen design on the RoboMME test split to check whether these gains hold on other episodes.

## 2. Episodes, and an honest statement about them

- RoboMME has 100 train, 50 validation and 50 test episodes for each of the five tasks (counted on the pod with `BenchmarkEnvBuilder.get_episode_num()`).
- There are no test episodes beyond 0-49. The confirmation study (`confirmation_20261102T170540Z`, manifest `67df681ec8d4ee4d`) already read test 0-49 of all five tasks once, and the `bsg2` design was informed by the post hoc analysis of that study.
- E2 therefore uses **test episodes 0-49 of each task (250 pairs)**. This is a **frozen-design replication on episodes that were already seen once**, not a clean held-out test. Nobody tuned `bsg2` on individual test episodes, but the failure analysis of that study shaped the design.
- The E1 validation episodes 5-34 are not used.
- **Second evaluation set (clean held-out): validation episodes 35-49 of each task (75 pairs).** No study has run these episodes, and the `bsg2` design never saw them. They are analysed separately from the test set, with the same arms, primary contrasts and criteria (section 4). Because there are only 75 pairs, its CIs will be wide; it is the only set on which the result is a clean held-out test.
- gen_iter's design rounds use train episodes only, never validation 35-49 or test.
- In the confirmation study, `mm_m`, `ld_m` and `kb_m` already ran on these test episodes (200, 118 and 85 of 250 successes). E2 runs them again so that every arm has the same code, pod and date, and the pairs are exact.

## 3. Arms

All arms use the E1 harness without change: the matched action policy (MEMI `policy_prompt_for_subgoal`), the same executor, model `openai/gpt-6-luna` at low effort, at most 50 decisions, the clean observation (`seed 73301`, bridge `memi_named`). Only the memory text differs, except for `gen_iter`.

| Arm | Memory |
|---|---|
| `bsg2_m` | E1's task view, unchanged (`arbiter_kb/bsg2_memory.py` at `e7251ae`) |
| `mm_m` | MEMI fields |
| `ld_m` | Ledger |
| `kb_m` | ArbiterKB table |
| `gen_iter` | Fifth arm, from E3' (section 6). Its design is frozen before the E2 run. It is added to this file in a dated amendment before the E2 evaluation run. |

## 4. Analysis, fixed now

- The analysis below is run twice, once per evaluation set (test 0-49: 250 pairs; validation 35-49: 75 pairs). The two sets are never pooled.
- Unit: a (task, episode) pair; every arm runs on it with the same seed. 0/1 success.
- **Primary contrasts (two):** `bsg2_m − kb_m` and `bsg2_m − mm_m`, the paired difference in success rate over the pairs of the set. The 95% CI is a task-stratified bootstrap with 10,000 resamples and seed 0 (`scripts/confirmation_report.stratified_ci`, as in E1).
- **Success criteria:**
  - "bsg2 beats the KB table on test" is confirmed if the 95% CI of `bsg2_m − kb_m` lies above 0.
  - "bsg2 beats MEMI fields on test" is confirmed if the 95% CI of `bsg2_m − mm_m` lies above 0. If the CI includes 0, the E1 gain over `mm_m` is not confirmed. A CI that lies below 0 means `mm_m` is better.
  - As a robustness check for two contrasts, I also report 97.5% CIs (Bonferroni). A claim that holds at 95% but not at 97.5% is reported as weak.
- **My expectation (from E1, written before the run):** the `kb_m` contrast is confirmed with a large gain. The `mm_m` contrast is uncertain: E1 gave +0.09 [+0.01, +0.17], and nearly all of it came from RouteStick.
- **Secondary (descriptive, no claims):** `bsg2_m − ld_m`; `gen_iter − mm_m`, `gen_iter − bsg2_m`, `gen_iter − kb_m`; all contrasts by task; calls, tokens and cost per arm.
- **Missing and failed rows:** task failures, the 50-decision cap and episode timeouts are scored as failures. A row with an infrastructure error (API failure after retries, crash, reset timeout) is re-run once with identical configuration. If it fails again, that pair is dropped from every arm, and the drop is reported.
- **Cost stop:** the test-set run stops if its own recorded API cost reaches $2.6, the validation 35-49 run at $0.9. E2 and E3' together stop before $4 of new spend. The validation 35-49 run goes first, because it is the clean set.

## 5. Outputs

`paper/E2_TEST_CONFIRM_REPORT.md`: successes per task and arm for each set, the paired differences with CIs, the gen_iter train-round curve, spend, and this statement about the episodes. Results stay in `results/e2/` and `results/e3/` (git-ignored).

## 6. E3' gen_iter design (train split only)

- **Round 0:** the existing one-shot `gen` prompt (E1) is called once per task, on train episode 0, by the same model. Its fields and action policy become design `gi_r0`, one per task.
- **Each round k:** design `gi_rk` runs on train episodes 0-9 of each task (50 episodes). Then the same model receives, per task: the current design, the menu, one example goal and demonstration, the goals and outcomes of the 10 episodes, and the logs of up to 5 failed episodes (for each decision: the newest observation lines, the command, the memory written). It writes the revised fields and action policy (`gi_r{k+1}`). Code: `scripts/e3_gen_iter.py`.
- **Rounds:** `gi_r0`, `gi_r1`, `gi_r2` are run on train. A third revision (`gi_r3`) is run only if the design phase has spent less than $0.5 by then.
- **Selection:** per task, the round with the most train successes of 10; a tie goes to the earlier round. The selected designs are frozen as `experiments/e3_gen_iter/gen_iter.json`.
- All round prompts, answers and train successes are kept in `experiments/e3_gen_iter/` (committed).
- Budget for the design phase: under $1.

## 7. Amendment, 2026-12-09, before any evaluation run on validation 35-49 or test 0-49

**gen_iter is frozen.** Train successes of 10 per task:

| Round | RouteStick | SwingXtimes | VideoUnmaskSwap | StopCube | VideoRepick | Total |
|---|---|---|---|---|---|---|
| gi_r0 (one-shot gen prompt) | 1 | 0 | 4 | 0 | 2 | 7/50 |
| gi_r1 | 2 | 0 | 4 | 6 | 5 | 17/50 |
| gi_r2 | 0 | 0 | 5 | 6 | 5 | 16/50 |
| gi_r3 | 0 | 4 | 3 | 4 | 5 | 16/50 |

The third revision ran because the design phase had spent $0.42 (< $0.5). Selected per task (ties to the earlier round): RouteStick r1, SwingXtimes r3, VideoUnmaskSwap r2, StopCube r1, VideoRepick r1 → `experiments/e3_gen_iter/gen_iter.json`.

**New arm `opus_code_m` (E4), requested by the user on 2026-12-09.** Claude Opus 5.5 (`anthropic/claude-opus-5.5` on OpenRouter) wrote, in one call, a Python memory module (`arbiter_kb/opus_code_memory.py`, class `OpusMemory`). The controller is unchanged (Luna, low effort, matched MEMI policy); only the memory text differs, as for `bsg2_m`.
- Opus received: how the controller works; three example goal texts and the menu per task (from train episodes 0-9); the dataclasses the memory receives (`FrameObs`, `ObjObs`, `EpisodeMeta`); the memory interface (the same calls `bsg2` gets); and the public API of the KB building blocks `bsg2` uses (`ArbiterKBSystem`, `KB`, `Distribution`, `Detectors`, `Params`, `CORE_CLASSES`: signatures and documentation only). Exact prompt: `experiments/e4_opus_code/log/write.json`; script `scripts/e4_opus_code.py`.
- Opus did not receive: the body of `bsg2_memory.py`, any episode logs, failure cases, success rates or our analysis.
- The first answer (v1, without the KB API) was cut off at the 32k token limit and is not used (`log/write_v1.json`). v2 passed the smoke test on synthetic frames without any fix, so it was not changed.
- Secondary contrasts (descriptive): `opus_code_m − bsg2_m`, `opus_code_m − mm_m`, `opus_code_m − kb_m`.

**Arms of both evaluation sets:** `bsg2_m`, `mm_m`, `ld_m`, `kb_m`, `gen_iter`, `opus_code_m`. Primary contrasts and criteria are unchanged (section 4).

**Budget.** Spent before evaluation: Luna design ≈ $0.49, Opus calls $1.35. Validation 35-49 runs now (cost stop $0.9). The test 0-49 run with six arms would bring the total including E1 to about $6.7, above the $6 limit, so it waits for the user's decision; if it runs, it uses the same frozen arms.

## 8. Amendment, 2026-12-09, before the test 0-49 run

The user chose to run test 0-49 with four arms: `bsg2_m`, `opus_code_m`, `mm_m`, `kb_m` (`experiments/e2_test_v1.json`, cost stop $1.9). `kb_m` stays so that the primary contrast `bsg2_m − kb_m` is paired; `ld_m` and `gen_iter` are not run on test. The primary contrasts and criteria are unchanged. Test 0-49 is a frozen-design replication on episodes the confirmation study already read; **validation 35-49 is the clean primary result**. Total spend including E1 stops before $6.5.

## 9. Amendment, 2026-12-09, before the blind_code_m evaluation on validation 35-49

**Why.** The leakage audit (`paper/E2_LEAKAGE_AUDIT.md`) found that neither bsg2 nor opus_code_m was designed blind: bsg2 used the confirmation study's failure analysis, and the opus_code_m prompt was written after E1 and carried bsg2's building blocks and their usage. The user asked for a blind design (2026-12-09; total spend cap $10).

**Arm `blind_code_m` (E5).** Claude Opus 5.5 wrote a memory module (class `MemoryModule`) and revised it three times, with no human or Claude edits between rounds (`scripts/e5_blind_code.py`).
- Round-0 prompt (`experiments/e5_blind_code/prompt_r0.txt`, committed `bbb872f` before the call) is built from files: a neutral instruction; the controller description; menus and three train goals per task; RoboMME's goal-template source (`task_goal.py` at fae9f73); dataclass fields; public signatures and docstrings of the arbiter_kb building blocks; the interface; engineering requirements. It has none of the sentences the audit flagged in the opus_code_m prompt.
- Rounds 1-3: each module ran with Luna (low effort) and MEMI's matched policy on train episodes 0-9 of each task. The feedback was generated by the script: per task the successes and goals, and for up to 5 failed episodes each decision's memory text (cut to 600 characters), command and result. The designer saw no confirmation, E1 or E2 logs, no other arm's code, and no validation or test data.
- Train successes of 50: bc_r0 42, bc_r1 43, **bc_r2 45**, bc_r3 43. All smoke tests passed without a fix call; no module raised an exception in any train episode. Selected (most train successes, ties to the earlier round): **bc_r2**, frozen as `arbiter_kb/blind_code/blind_code_m.py` (`experiments/e5_blind_code/train_curve.json`).
- Harness: identical to the other arms (controller, matched policy, executor, 50-decision cap, observation seed 73301, bridge memi_named). An exception inside the module is caught and recorded, and the episode goes on (none happened on train).

**Evaluation.** Validation 35-49 (75 pairs), `blind_code_m` only (`experiments/e5_val_blind_v1.json`, cost stop $0.3). It is paired with the rows of the other arms from the E2 validation run (`dafc0e259e7dcb3b`, commit `454217f`). The code paths of those arms are unchanged since then; the blind run uses a later commit on the same pod.

**Analysis, fixed now.**
- Primary for E5 (two contrasts): `blind_code_m − mm_m` and `blind_code_m − kb_m`, task-stratified bootstrap 95% CI (10,000, seed 0). "A blind design beats MEMI fields" is confirmed if the CI of `blind_code_m − mm_m` lies above 0; likewise for kb_m. 97.5% CIs reported as the robustness check.
- Secondary (descriptive): `blind_code_m − bsg2_m`, `blind_code_m − opus_code_m`, `blind_code_m − ld_m`, `blind_code_m − gen_iter`; by task.
- Sensitivity: all contrasts again without the 11 pairs that earlier work touched (VideoUnmaskSwap 35, 37, 39, 40, 41, 43, 44, 45; RouteStick, SwingXtimes, StopCube 49).
- Missing and failed rows: as in section 4.
- My expectation, written before the run: from train (45/50), blind_code_m lands near bsg2 and opus_code_m; the mm_m contrast is the uncertain one, as RouteStick (6/10 on train) is the task where the gain over mm_m came from.

**Budget.** Before this amendment: E1 and E2 $5.39; E5 designer calls $2.73 (4 calls, OpenRouter-reported cost); E5 train runs $0.17. Total about $8.29, under the $10 cap.

## 10. Amendment, 2026-12-09, before the evaluation of blind designs b and c on validation 35-49

**Why.** `blind_code_m` (section 9) is one sample from Opus. The user asked for two more independent blind designs, so that the result is not one draw (2026-12-09; total spend cap $15).

**Arms `blind_code_m_b` and `blind_code_m_c`.** Same protocol as section 9, run by the same script with `E5_DESIGN=b` and `E5_DESIGN=c`.
- Round-0 prompt: the script rebuilt it and checked it is byte-identical to `experiments/e5_blind_code/prompt_r0.txt` (design a's prompt). Each design is a fresh, independent Opus 5.5 conversation; no design saw another design's code, feedback or results.
- Rounds 1-3: automatic revisions from the design's own results on train 0-9, feedback generated by the script as in section 9. No human or Claude edits. Logs: `experiments/e5_blind_code/log_b/`, `log_c/`.
- Train successes of 50. Design b: bcb_r0 29, bcb_r1 39, bcb_r2 45, **bcb_r3 46**; selected **bcb_r3**, frozen as `arbiter_kb/blind_code/blind_code_m_b.py`. Design c: bcc_r0 38, bcc_r1 36, **bcc_r2 40**, bcc_r3 35; selected **bcc_r2**, frozen as `arbiter_kb/blind_code/blind_code_m_c.py`. Rule as in section 9 (most train successes, ties to the earlier round). No smoke fix call; no module exception in any train episode of either design.
- Deviation from section 9: the per-design designer budget guard was raised (design a $4.3; b and c first $3.0, then $3.5) so that design c could make its third revision. The guard only stops calls; it does not change any prompt or feedback.
- Harness identical to the other arms.

**Evaluation.** Validation 35-49 (75 pairs), arms `blind_code_m_b` and `blind_code_m_c` (`experiments/e5_val_blind_bc_v1.json`, cost stop $0.4). Paired with the E2 validation rows of the other arms and with the `blind_code_m` rows of section 9.

**Analysis, fixed now** (`scripts/e5_pooled.py`).
- Primary: for each design and for the pool, `− mm_m` and `− kb_m`. Pool = the mean success of the three designs on each (task, episode) pair. Task-stratified bootstrap 95% CI (10,000, seed 0), 97.5% CI as the robustness check. "Blind designs beat MEMI fields" is claimed if the pooled 95% CI lies above 0; "strong" if the 97.5% CI also does; it is "weak" if only the 95% CI does. The per-design results are reported beside it, with how many of the three designs have a 95% CI above 0.
- Spread: the three designs' success rates, min, max and standard deviation.
- Secondary (descriptive): each design and the pool against bsg2_m, opus_code_m and ld_m; by task.
- Sensitivity: everything again without the 11 previously touched pairs (section 9).
- My expectation, written before the run: b and c land between mm_m and bsg2_m on val; c, the weakest on train, is the most likely to fall to mm_m's level; RouteStick decides most of the difference from mm_m.

**Budget.** Before this amendment: E1 and E2 $5.39; E5 designer calls $8.20 (a $2.73, b $2.33, c $3.15; OpenRouter cost); E5 Luna runs $0.60 (12 train rounds and the design-a val run). Total about $14.19. The b and c val run is expected to cost about $0.12, keeping the total under the $15 cap.
