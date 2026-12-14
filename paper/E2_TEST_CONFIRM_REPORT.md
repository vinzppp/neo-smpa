# E2: frozen task view (bsg2) on new episodes, plus gen_iter (E3') and opus_code_m (E4)

Pre-registration: `paper/E2_PREREG.md`. It was committed before any run (a795682), then amended before each evaluation run: 3adb9ba, 454217f and d0589b2. Branch `research/e2-test-confirm`, not pushed.

## 1. Which episodes, and what they can show

| Set | Episodes | Pairs | Status |
|---|---|---|---|
| **Validation 35-49** | 15 per task | 75 | **Held-out for every design.** No design saw them. Earlier, unrelated work touched 11 pairs: VideoUnmaskSwap 35, 37, 39, 40, 41, 43, 44, 45 were run in October by another system, and val 49 of RouteStick, SwingXtimes and StopCube ran a scripted preflight. Without these 11 pairs the conclusions are unchanged (section 8). **This is the primary result.** |
| Test 0-49 | 50 per task (all that exist) | 250 | The confirmation study (`confirmation_20261102T170540Z`) already read these episodes once, and its failure analysis informed the bsg2 design. So this is a **frozen-design replication on episodes that were already seen**, not a held-out test. |

The E1 validation episodes 5-34 were not used. gen_iter was designed on train episodes 0-9 only.

Common to all arms: controller `openai/gpt-6-luna` at low effort, the matched MEMI action policy (except `gen_iter`, which writes its own), the same executor, at most 50 decisions, a clean observation. Every row is complete and scored, with a clean tree and a single commit per set:

- val: commit 454217f, manifest `dafc0e259e7dcb3b`, 450 rows;
- test: commit d0589b2, manifest `7b035dc5f3927fef` (ledger FREEZE and READ entries), 1000 rows.

No pairs were dropped, and no reruns were needed.

## 2. Validation 35-49 (clean held-out), 6 arms

Successes out of 15 per task:

| Task | bsg2_m | opus_code_m | mm_m | ld_m | kb_m | gen_iter |
|---|---|---|---|---|---|---|
| RouteStick | 14 | **15** | 6 | 0 | 0 | 2 |
| SwingXtimes | **15** | **15** | 14 | 13 | 10 | 0 |
| VideoUnmaskSwap | **15** | **15** | 9 | 13 | 10 | 4 |
| StopCube | 14 | 12 | **15** | 0 | 0 | 6 |
| VideoRepick | 10 | 12 | 8 | **13** | 7 | 5 |
| **Total of 75** | **68 (91%)** | **69 (92%)** | 52 (69%) | 39 (52%) | 27 (36%) | 17 (23%) |

Paired differences, task-stratified bootstrap (10,000 resamples, seed 0):

| Contrast | Estimate | 95% CI | 97.5% CI | Pairs won only by the left arm / only by the right arm |
|---|---|---|---|---|
| **bsg2_m − kb_m (primary)** | **+0.55** | [+0.44, +0.64] | [+0.43, +0.67] | 43 / 2 |
| **bsg2_m − mm_m (primary)** | **+0.21** | [+0.11, +0.32] | [+0.08, +0.33] | 20 / 4 |
| bsg2_m − ld_m | +0.39 | [+0.31, +0.45] | | 32 / 3 |
| opus_code_m − bsg2_m | +0.01 | [−0.05, +0.08] | | 4 / 3 |
| opus_code_m − mm_m | +0.23 | [+0.13, +0.32] | | 20 / 3 |
| opus_code_m − kb_m | +0.56 | [+0.47, +0.65] | | 43 / 1 |
| gen_iter − mm_m | −0.47 | [−0.57, −0.36] | | 1 / 36 |
| gen_iter − bsg2_m | −0.68 | [−0.79, −0.57] | | 2 / 53 |
| gen_iter − kb_m | −0.13 | [−0.24, −0.01] | | 10 / 20 |

**Verdict under the pre-registered criteria:** both primary claims are confirmed on the clean set, and both also hold at 97.5%:

- bsg2 beats the KB table (kb_m);
- bsg2 beats the MEMI fields (mm_m).

By task, the gain of bsg2 over mm_m comes from RouteStick (+0.53 [+0.20, +0.80]) and VideoUnmaskSwap (+0.40 [+0.13, +0.67]). On StopCube, mm_m is slightly ahead (−0.07).

## 3. Test 0-49 (replication on already-seen episodes), 4 arms

Successes out of 50 per task:

| Task | bsg2_m | opus_code_m | mm_m | kb_m |
|---|---|---|---|---|
| RouteStick | **47** | 46 | 20 | 1 |
| SwingXtimes | 49 | **50** | 47 | 21 |
| VideoUnmaskSwap | **48** | **48** | 36 | 39 |
| StopCube | 44 | 35 | **50** | 2 |
| VideoRepick | 38 | **47** | 37 | 23 |
| **Total of 250** | **226 (90%)** | **226 (90%)** | 190 (76%) | 86 (34%) |

| Contrast | Estimate | 95% CI | 97.5% CI | Left only / right only |
|---|---|---|---|---|
| **bsg2_m − kb_m (primary)** | **+0.56** | [+0.50, +0.62] | [+0.50, +0.62] | 145 / 5 |
| **bsg2_m − mm_m (primary)** | **+0.14** | [+0.09, +0.20] | [+0.08, +0.21] | 54 / 18 |
| opus_code_m − bsg2_m | 0.00 | [−0.04, +0.04] | | 15 / 15 |
| opus_code_m − mm_m | +0.14 | [+0.09, +0.20] | | 55 / 19 |
| opus_code_m − kb_m | +0.56 | [+0.50, +0.62] | | 141 / 1 |

By task:

- bsg2_m − mm_m: RouteStick +0.54, VideoUnmaskSwap +0.24, SwingXtimes +0.04, VideoRepick +0.02, StopCube −0.12 [−0.22, −0.04].
- opus_code_m − bsg2_m: StopCube −0.18 [−0.30, −0.08], VideoRepick +0.18 [+0.06, +0.32], other tasks about 0.

The test set agrees with the clean set. For reference, the confirmation study on the same episodes had mm_m 200, kb_m 85 and the full MEMI arm 213 of 250. E2's re-runs give mm_m 190 and kb_m 86, from different code, a different pod and a different date.

## 4. opus_code_m: Opus wrote the memory once, without episode data (but from an informed prompt)

**How it was made.** Claude Opus 5.5 (`anthropic/claude-opus-5.5` on OpenRouter) made one call and wrote `arbiter_kb/opus_code_memory.py` (1,067 lines, class `OpusMemory`).

- Opus received:
  - how the controller works;
  - three train goal texts and the menu per task;
  - the input dataclasses (`FrameObs`, `ObjObs`, `EpisodeMeta`);
  - the memory interface;
  - the public API of the KB building blocks (`ArbiterKBSystem`, `KB`, `Distribution`, `Detectors`, `Params`, `CORE_CLASSES`), with signatures and documentation only.
- Opus did not receive: the code of `bsg2_memory.py`, any episode log, failure case or success rate, or our analysis.
- History: the first answer (v1) had no KB API in its prompt. It hit the 32k-token output limit and was cut off, so it was not usable; it is logged in `experiments/e4_opus_code/log/write_v1.json`. v2 passed the smoke test on synthetic frames with no fix and was frozen as written.
- Exact prompt and answer: `experiments/e4_opus_code/log/write.json`; script: `scripts/e4_opus_code.py`.

**Results.** opus_code_m matches bsg2: 69 vs 68 of 75 on val, and 226 vs 226 of 250 on test. It does this at about the same controller cost: 428 calls on val, against 373 for bsg2.

**How it differs from bsg2** (from reading both modules):

- **Building blocks.**
  - Both run the frozen `ArbiterKBSystem` on the CORE_CLASSES objects every frame.
  - bsg2 reads `kb.events` and `kb.inside()`, and uses separate `Detectors` per phase for pick, release and press events.
  - opus_code_m reads `believe_inside()`, and reads `kb.events` to find which cube was picked in the demonstration. It does not use `Detectors`. Instead it has its own tracker for which container hides which cube (`_own_inside`), its own frame log, and its own command log with results.
- **Per-task logic.** Both are mostly per-task code:
  - bsg2: about 290 of 585 lines are per task (`parse_goal` plus five view methods).
  - opus_code_m: about 640 of 1,067 lines are per task (`_route_plan` and `_route_text`, `_swing_text`, `_unmask_text`, `_stop_text`, `_repick_text`, plus its own goal parsing).
- **What the text says.** bsg2 shows state and progress: executed options and counts, goal progress, objects by identity, demonstration events, Inside beliefs, and in places the next target or the expected arrival time. opus_code_m's text ends, in every task, with an explicit recommendation such as `NEXT: ... -> choose 'b', point [y, x]`. So opus_code_m is closer to a scripted planner whose advice Luna follows. That is allowed by the interface, and it is the same kind of design bsg2 moves toward, but it should be stated when the two are compared.
- **Where they differ in results.**
  - StopCube is opus_code_m's weak task: test 35/50, with 13 timeouts against 5 for bsg2.
  - VideoRepick is bsg2's weak task: test 38/50, 12 task failures. The E1 report found that the policy presses the button one cycle early. Under opus_code_m's explicit "NEXT" line, VideoRepick reaches 47/50.

**What this means, corrected by the leakage audit.** Opus saw no episode data, but its prompt was written after E1 by a session that knew bsg2. The prompt gave bsg2's building blocks with bsg2's usage pattern (KB on CORE_CLASSES objects, one `Detectors` per phase) and asked for a view "specific to the task" (`paper/E2_LEAKAGE_AUDIT.md`, section 3). So opus_code_m is not an independent replication of bsg2's design. The blind arm (section 8) is the clean test of whether such a view can be reached without our analysis.

## 5. gen_iter (E3'): Luna revises its own memory prompt from train failures

On train episodes 0-9 per task (10 per task), out of 10:

| Round | RouteStick | SwingXtimes | VideoUnmaskSwap | StopCube | VideoRepick | Total of 50 |
|---|---|---|---|---|---|---|
| r0 (one-shot gen prompt, ep0's design) | 1 | 0 | 4 | 0 | 2 | 7 |
| r1 | 2 | 0 | 4 | 6 | 5 | 17 |
| r2 | 0 | 0 | 5 | 6 | 5 | 16 |
| r3 | 0 | 4 | 3 | 4 | 5 | 16 |
| Selected per task | r1 | r3 | r2 | r1 | r1 | |

- Feedback helped once: from 7 to 17 of 50, mainly because the round-0 design had hard-coded ep0's counts, colours and positions. After that it stopped improving.
- On the clean val set, the frozen gen_iter reaches 17/75 (23%), the lowest of all six arms and 10 below kb_m. It is ahead of kb_m only on RouteStick and StopCube.
- SwingXtimes (selected r3: 4/10 on train) scored 0/15 on val. Selecting a round on 10 train episodes is noisy.
- Conclusion: when the controller writes its memory as text fields and fills them itself, revising the prompt with feedback does not approach MEMI's optimized fields (mm_m, 69%), let alone a code-computed view.
- All prompts, diagnoses and answers are in `experiments/e3_gen_iter/log/` (`r0_*` to `r3_*`).

## 6. Spend (USD, recorded per row; Opus from the OpenRouter usage field)

| Item | Cost |
|---|---|
| gen_iter design: seed run + 4 train rounds (Luna controller) | 0.457 |
| gen_iter revision calls (Luna) | 0.032 |
| Opus v1 (cut off, not used) | 0.649 |
| Opus v2 (used) | 0.700 |
| Val 35-49 evaluation, 450 rows | 0.716 |
| Test 0-49 evaluation, 1000 rows | 1.368 |
| **E2/E3'/E4 total** | **≈ 3.92** |
| With E1 (1.47) | **≈ 5.39**, below the $6.5 limit |
| E5 designer calls (Opus, 4 calls, OpenRouter cost) | 2.727 |
| E5 train runs, 4 rounds × 50 episodes (Luna) | 0.170 |
| E5 val 35-49 evaluation, 75 rows | 0.059 |
| **Total including E1 and E5** | **≈ 8.35**, below the $10 cap set by the user for E5 |
| E5 designs b and c: designer calls (Opus, 4 calls each) | 2.327 + 3.149 |
| E5 designs b and c: train runs, 8 rounds × 50 episodes (Luna) | 0.373 |
| E5 val 35-49 evaluation of b and c, 150 rows | 0.117 |
| **Total including all three blind designs** | **≈ 14.31**, below the $15 cap |

Controller cost per episode on test: bsg2_m and opus_code_m about $0.001, mm_m $0.0012, kb_m $0.0024.

## 7. Limits

- One controller model (gpt-6-luna, low effort) and one seed per episode.
- Test 0-49 is not a clean held-out test (section 1); only val 35-49 is, and it has only 75 pairs.
- Comparisons with mm_m and gen_iter are not input-matched. bsg2_m and opus_code_m compute from world positions and track ids in code, while mm_m and gen_iter fields are filled by Luna from the observation text alone. kb_m and ld_m receive the same frames as bsg2_m.
- opus_code_m is a single sample from Opus. A second sample could do better or worse, and its variance is not measured.
- The Opus and Fable template designers (one-shot and feedback rounds) were not funded or run.

## 8. Leakage audit and the blind arm (E5)

**Audit** (`paper/E2_LEAKAGE_AUDIT.md`). No E1 or E2 result went back into any design: `bsg2_memory.py` was frozen at `79434cf` before E1 and never changed; every val row ran from `454217f` and every test row from `d0589b2`, with clean trees (checked on all 1,450 rows). But two designs were not blind: bsg2 used the confirmation study's failure analysis (test 0-49) and debug runs on val 0-4, and the opus_code_m prompt carried bsg2's design (section 4). mm_m, ld_m, kb_m and gen_iter were not tuned on any of our val or test results.

**Sensitivity: without the 11 previously touched val pairs** (64 pairs): bsg2_m − mm_m +0.21 [+0.09, +0.34]; bsg2_m − kb_m +0.54 [+0.43, +0.65]; opus_code_m − bsg2_m +0.01 [−0.06, +0.08]. The E2 conclusions do not change.

Successes without the 11 pairs (64 pairs; VideoUnmaskSwap keeps 7 of 15, the three other tasks lose ep49):

| Task (pairs) | blind_code_m | bsg2_m | opus_code_m | mm_m | ld_m | kb_m | gen_iter |
|---|---|---|---|---|---|---|---|
| RouteStick (14) | 7 | 13 | 14 | 6 | 0 | 0 | 2 |
| SwingXtimes (14) | 14 | 14 | 14 | 13 | 12 | 9 | 0 |
| VideoUnmaskSwap (7) | 6 | 7 | 7 | 4 | 7 | 5 | 2 |
| StopCube (14) | 13 | 13 | 11 | 14 | 0 | 0 | 6 |
| VideoRepick (15) | 12 | 10 | 12 | 8 | 13 | 7 | 5 |
| **Total of 64** | 52 (81%) | 57 (89%) | 58 (91%) | 45 (70%) | 32 (50%) | 21 (33%) | 15 (23%) |

**Blind arm `blind_code_m`** (pre-registered in `paper/E2_PREREG.md` section 9, commit `33fbf53`, before the run). A fresh Claude Opus 5.5 wrote a memory module from a prompt built by a script from files (RoboMME's goal-template source, menus, three train goals per task, dataclass fields, KB signatures and docstrings; no sentence the audit flagged), then revised it three times from its own results on train 0-9, with no human or Claude edits (`scripts/e5_blind_code.py`; all prompts and answers in `experiments/e5_blind_code/log/`). Train successes of 50: 42, 43, **45**, 43; round 2 was frozen. No smoke fix and no module exception on train or val. The val run used commit `acb4859` (clean tree; the only change after `33fbf53` is `.gitignore`, because the pod refused the untracked run folders), module sha256 `6d2cf3599fbd…` on all 75 rows.

Validation 35-49, successes out of 15:

| Task | blind_code_m | bsg2_m | opus_code_m | mm_m | ld_m | kb_m |
|---|---|---|---|---|---|---|
| RouteStick | 7 | 14 | 15 | 6 | 0 | 0 |
| SwingXtimes | 15 | 15 | 15 | 14 | 13 | 10 |
| VideoUnmaskSwap | 14 | 15 | 15 | 9 | 13 | 10 |
| StopCube | 14 | 14 | 12 | 15 | 0 | 0 |
| VideoRepick | 12 | 10 | 12 | 8 | 13 | 7 |
| **Total of 75** | **62 (83%)** | 68 (91%) | 69 (92%) | 52 (69%) | 39 (52%) | 27 (36%) |

| Contrast | Estimate | 95% CI | 97.5% CI | Without the 11 pairs (95% CI) |
|---|---|---|---|---|
| **blind_code_m − mm_m (E5 primary)** | +0.13 | [+0.01, +0.25] | [−0.00, +0.27] | +0.13 [−0.01, +0.25] |
| **blind_code_m − kb_m (E5 primary)** | +0.47 | [+0.36, +0.57] | [+0.33, +0.60] | +0.45 [+0.31, +0.58] |
| blind_code_m − bsg2_m | −0.08 | [−0.16, 0.00] | | −0.09 [−0.19, −0.00] |
| blind_code_m − opus_code_m | −0.09 | [−0.17, −0.01] | | −0.10 [−0.20, −0.02] |
| blind_code_m − ld_m | +0.31 | [+0.21, +0.40] | | +0.27 [+0.17, +0.37] |
| blind_code_m − gen_iter | +0.60 | [+0.48, +0.71] | | +0.58 [+0.44, +0.71] |

**Verdict under section 9's criteria.**
- "A blind design beats the KB table" is confirmed, also at 97.5% and without the 11 pairs.
- "A blind design beats MEMI fields" holds at 95% but not at 97.5%, and not without the 11 pairs. By the pre-registered rule it is reported as **weak**.
- By task, blind_code_m − mm_m is +0.33 on VideoUnmaskSwap, +0.27 on VideoRepick, +0.07 on RouteStick and SwingXtimes, −0.07 on StopCube.
- The blind module falls short of bsg2 almost only on RouteStick (7 vs 14 of 15; −0.47 [−0.73, −0.13]). RouteStick is also where bsg2's gain over mm_m came from. It was the blind designer's weakest task on train too (5-6 of 10 in every round).

**What this means.** A code-computed, task-specific view built on the KB, written without our analysis, beats the KB table and the ledger clearly, and beats MEMI's optimized fields by a smaller margin that is not robust. Part of bsg2's advantage over MEMI (mostly RouteStick) came from informed design, so bsg2's +0.21 over mm_m should be read as an upper estimate for what this kind of view gives; the blind +0.13 is the cleaner estimate. One designer sample and 75 pairs; two more designs follow below.

**Three independent blind designs** (pre-registered in `paper/E2_PREREG.md` section 10, commit `4ead0c3`, before the run). Designs b and c used the same round-0 prompt (checked byte-identical) and the same three automatic train rounds, each in a fresh Opus conversation. Train successes of 50: b 29, 39, 45, **46** (r3 frozen); c 38, 36, **40**, 35 (r2 frozen). No fix call and no module exception on train or val. The b and c val rows all ran from `4ead0c3` with a clean tree; module sha256 `af48f3bb45d4…` (b) and `e03e4b636d07…` (c) on all 75 rows each. Analysis: `scripts/e5_pooled.py`; output in `results/e5/pooled.json` and `pooled_excl11.json` (not tracked).

Validation 35-49, successes out of 15 (pool = mean of the three designs):

| Task | design a | design b | design c | pool | bsg2_m | mm_m | kb_m |
|---|---|---|---|---|---|---|---|
| RouteStick | 7 | 7 | 4 | 6.0 | 14 | 6 | 0 |
| SwingXtimes | 15 | 15 | 15 | 15.0 | 15 | 14 | 10 |
| VideoUnmaskSwap | 14 | 15 | 15 | 14.7 | 15 | 9 | 10 |
| StopCube | 14 | 14 | 13 | 13.7 | 14 | 15 | 0 |
| VideoRepick | 12 | 13 | 14 | 13.0 | 10 | 8 | 7 |
| **Total of 75** | 62 (83%) | 64 (85%) | 61 (81%) | 62.3 (83%) | 68 (91%) | 52 (69%) | 27 (36%) |

Spread across designs: 81%, 83%, 85% (sd 2 points). Without the 11 pairs: 80%, 81%, 84%.

| Contrast | design a | design b | design c | **pool** 95% CI | pool 97.5% CI | pool without the 11 pairs (95%; 97.5%) |
|---|---|---|---|---|---|---|
| − mm_m | +0.13 [+0.01, +0.25] | +0.16 [+0.04, +0.28] | +0.12 [0.00, +0.24] | **+0.14 [+0.02, +0.25]** | [+0.00, +0.27] | [+0.01, +0.26]; [−0.01, +0.28] |
| − kb_m | +0.47 [+0.36, +0.57] | +0.49 [+0.39, +0.60] | +0.45 [+0.36, +0.56] | **+0.47 [+0.37, +0.57]** | [+0.36, +0.59] | [+0.35, +0.58]; [+0.33, +0.60] |
| − bsg2_m | −0.08 [−0.16, 0.00] | −0.05 [−0.12, +0.03] | −0.09 [−0.16, −0.03] | −0.08 [−0.14, −0.00] | [−0.15, +0.00] | |
| − opus_code_m | −0.09 [−0.17, −0.01] | −0.07 [−0.13, +0.01] | −0.11 [−0.16, −0.04] | −0.09 [−0.15, −0.02] | [−0.16, −0.01] | |
| − ld_m | +0.31 [+0.21, +0.40] | +0.33 [+0.24, +0.43] | +0.29 [+0.21, +0.39] | +0.31 [+0.23, +0.40] | [+0.21, +0.41] | |

(95% CIs unless marked. Design c's lower bound against mm_m is 0.00 exactly, so its CI is not above 0.)

**Verdict under section 10's criteria.**
- Pool − kb_m: confirmed, strong (97.5% CI above 0), also without the 11 pairs. All three designs agree.
- Pool − mm_m: +0.14; the 95% CI is above 0 and the 97.5% CI is just above 0 (lower bound +0.004), so by the rule it is **strong** on all 75 pairs. Without the 11 pairs the 97.5% CI crosses 0 (−0.01), so there it is only weak. Two of three designs have a 95% CI above 0; design c touches 0.
- By task, the pool's gain over mm_m comes from VideoUnmaskSwap (+0.38) and VideoRepick (+0.33); it is 0 on RouteStick and −0.09 on StopCube.
- All three blind designs stay below bsg2_m and opus_code_m (pool −0.08 and −0.09), and the gap is RouteStick in every design (4-7 of 15 against 14-15). `paper/ROUTESTICK_ANALYSIS.md` gives the cause for design a: its 50-step demo chunks put the hand's jump back to start into the last move.

**What this means.** The design-a result was not a lucky draw: three independent blind designs land within 3 successes of each other (61-64 of 75), and each beats the KB table and the ledger by a wide margin. Against MEMI's optimized fields the blind gain is about +0.14, consistent across designs but close to the edge of the CI; I would write it as "a modest gain, robust to the designer sample, not robust to dropping the 11 touched pairs". The pool CI treats the three designs as fixed; it does not include uncertainty about other possible designs, though the small spread suggests that part is small. The ordering for the paper: informed code (bsg2, opus) ≈ 91% > blind code ≈ 83% > MEMI fields 69% > ledger 52% > KB table 36%.
