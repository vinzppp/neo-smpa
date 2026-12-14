# E1: task-specific belief view ("bsg2") on RoboMME multi_choice — exploratory

**Status: exploratory.** All numbers come from the validation split. The bsg2 design was made after reading validation episodes 0-4, and the evaluation episodes (5-34) come from the same split. Treat these results as a hypothesis for a later frozen test, not as evidence for a claim.

## 1. Question and arms

The question: does a memory that gives the controller a task-specific view (progress against the parsed goal, identities instead of positions, a decoded demonstration) beat the existing memory arms, when the policy and executor stay the same?

Every arm uses the same harness, the same matched action policy (MEMI `policy_prompt_for_subgoal`), the same executor, model `openai/gpt-6-luna` at low effort, a 50-decision cap, and the same observation segment. Only the memory text differs, except for `gen`.

| Arm | Memory the controller sees |
|---|---|
| `bsg2_m` | New task view: executed-option history and counts; task progress against the parsed goal; goal objects by identity, with only a current pixel lookup and no world coordinates; an identity-based demonstration event log and motion history; Inside probabilities from ArbiterKB |
| `mm_m` | MEMI-style memory fields (answer and update per call) |
| `ld_m` | Ledger memory |
| `kb_m` | ArbiterKB table memory |
| `gen` | Once per episode, the same model writes the memory fields and the action policy from the goal, the menu and the demonstration text. The controller then works like MEMI fields. This is close to MEMI's un-optimized "Init". It has no BSG or ledger text. |

Code is frozen at commit `79434cf`, with manifest `experiments/e1_task_view_v1.json` (sha `3ec9ac823a6fe6b8`). Sources: MEMI `bb6c37c`, RoboMME `fae9f73`, ManiSkill `07be6fb`. All 750 rows carry this provenance with a clean tree, and all are split `val`.

## 2. Design

- Tasks: RouteStick, SwingXtimes, VideoUnmaskSwap, StopCube, VideoRepick.
- Episodes: validation 5-34 (30 per task). Episodes 0-4 were used only for debugging.
- Pairing: each (task, episode) runs all 5 arms with the same seed. All 150 pairs are complete, with no infrastructure errors in any scored row.
- Paired differences: bsg2_m − other on the 0/1 success of the same episode. The 95% CI is a task-stratified bootstrap with 10,000 resamples and seed 0 (`scripts/confirmation_report.stratified_ci`).
- Reproduce with `python scripts/e1_report.py results/e1/e1_eval --manifest experiments/e1_task_view_v1.json --out results/e1/e1_eval_report.json`. The results are git-ignored and stay on the Mac and the pod.

## 3. Success per task (out of 30)

| Task | bsg2_m | mm_m | ld_m | kb_m | gen |
|---|---|---|---|---|---|
| RouteStick | **28** | 18 | 2 | 0 | 1 |
| SwingXtimes | **30** | 29 | 19 | 13 | 9 |
| VideoUnmaskSwap | **27** | 23 | 23 | 20 | 11 |
| StopCube | **27** | 26 | 1 | 0 | 2 |
| VideoRepick | 16 | **18** | 17 | 9 | 9 |
| **Total (of 150)** | **128 (85%)** | 114 (76%) | 62 (41%) | 42 (28%) | 32 (21%) |

## 4. Paired differences (bsg2_m − other), 150 pairs

| Contrast | Estimate [95% CI] | Pairs only bsg2_m won / only the other won |
|---|---|---|
| bsg2_m − kb_m | **+0.57 [+0.50, +0.65]** | 91 / 5 |
| bsg2_m − ld_m | **+0.44 [+0.36, +0.51]** | 75 / 9 |
| bsg2_m − mm_m | +0.09 [+0.01, +0.17] | 27 / 13 |
| bsg2_m − gen | +0.64 [+0.56, +0.72] | 102 / 6 |

By task (estimate [95% CI]):

| Task | − kb_m | − ld_m | − mm_m | − gen |
|---|---|---|---|---|
| RouteStick | +0.93 [+0.83, +1.00] | +0.87 [+0.73, +0.97] | +0.33 [+0.13, +0.53] | +0.90 [+0.80, +1.00] |
| SwingXtimes | +0.57 [+0.40, +0.73] | +0.37 [+0.20, +0.53] | +0.03 [0.00, +0.10] | +0.70 [+0.53, +0.87] |
| VideoUnmaskSwap | +0.23 [+0.10, +0.40] | +0.13 [+0.03, +0.27] | +0.13 [0.00, +0.30] | +0.53 [+0.33, +0.73] |
| StopCube | +0.90 [+0.77, +1.00] | +0.87 [+0.73, +0.97] | +0.03 [−0.13, +0.20] | +0.83 [+0.70, +0.97] |
| VideoRepick | +0.23 [−0.03, +0.50] | −0.03 [−0.30, +0.23] | −0.07 [−0.30, +0.17] | +0.23 [−0.03, +0.50] |

How to read this:

- Against the ledger and the KB table, bsg2_m is much better, and the gap is largest on RouteStick and StopCube. Those are the tasks where the selector pilot found that the KB table has no progress information. The task view supplies exactly that: a decoded demonstrated path with the executed passes, and an arrival count with timing.
- Against MEMI fields (mm_m), the total gain is small: +0.09, with a CI that just clears 0. Almost all of it comes from RouteStick (+0.33). On SwingXtimes, StopCube and VideoUnmaskSwap the two arms are nearly level, and on VideoRepick mm_m is slightly ahead. A model that writes its own fields already captures most of what bsg2 adds, except the RouteStick path decoding.
- gen is the weakest arm, below even kb_m. One generated memory and policy per episode, without optimization, does not work here. It times out often (35 of 150) and uses the most calls.

## 5. Calls, tokens and cost per arm (150 episodes each)

| Arm | Calls | Calls/episode | Input tokens | Output tokens | Cost (USD) | Terminal (success / task_failure / timeout) |
|---|---|---|---|---|---|---|
| bsg2_m | 783 | 5.2 | 2,045,474 | 54,680 | 0.135 | 128 / 19 / 3 |
| mm_m | 641 | 4.3 | 1,842,197 | 155,884 | 0.185 | 114 / 35 / 1 |
| ld_m | 1,943 | 13.0 | 5,026,282 | 299,657 | 0.350 | 62 / 61 / 27 |
| kb_m | 1,950 | 13.0 | 4,915,798 | 265,307 | 0.325 | 42 / 81 / 27 |
| gen | 2,525 (150 generate + 2,375 decide) | 16.8 | 4,634,835 | 441,405 | 0.417 | 32 / 83 / 35 |

bsg2_m is also the cheapest arm. It outputs few tokens because it writes no memory updates, and its episodes end sooner.

Spend: the evaluation cost $1.413 (750 rows, including the 88 rows run on the Mac). Debugging and smoke runs before the freeze cost about $0.055. **E1 total ≈ $1.47** against the $5.9 cap.

## 6. Why bsg2_m failed (22 episodes)

I read the last decisions and the memory text of every failed bsg2_m episode.

- **VideoRepick (14 failures): mostly the policy ignored correct memory.**
  - In 11 episodes the memory said correctly "completed pick-up/put-down cycles: k of N required (1 more cycle before the button press)", and the model pressed the button anyway. It always pressed exactly one cycle early, the same early-press pattern seen in debugging. Better memory text did not fix this. The fix is more likely on the policy side, for example a rule to press only when the count says 0 more.
  - In 3 episodes with N = 1 (eps 13, 20, 24), the episode failed right after the first pick-up of the cube the memory named. In each of these, the demonstration log shows other cubes moving while the pick happened. The likely cause is that identity tracking followed the wrong cube in the demonstration. I have not verified this against ground truth.
- **StopCube (3 timeouts): the memory could not time the motion, and the loop stalled.** Only one arrival had been seen ("too few observations to time the motion yet"). The model chose "remain static" 48 times in a row. Each was a no-op, so the clock never advanced and the memory never changed.
- **VideoUnmaskSwap (3 failures): the target container was missing from the current pixel lookup.** After the first target was done correctly, the Inside belief for the second target was right (0.99). But that container was not in the visible lookup for the current frame, so the model picked a different container. With no world coordinates by design, the memory had no way to point at an object that is not detected now.
- **RouteStick (2 failures): the model left the decoded path.** In ep11 the path was `a d a c d b a d` and the model executed `b` first. In ep27 the path started with `d` and the model chose `b`. In ep27 the decoded path also has three passes at the same time step (t=250), so the decoding itself may be off.

In short: 14 of the 22 failures are the policy not following correct memory, and about 8 are memory or perception gaps (identity, timing, an unseen container, decoding).

## 7. Limits

- Exploratory: this is the validation split, and the design was made after the data. A confirmatory claim needs a frozen test run.
- One model (gpt-6-luna, low effort) and one seed per episode.
- The bsg2 task views are hand-written per task. They encode task knowledge that the other arms must infer. This E1 result shows what that knowledge is worth; it does not show a general method.
- gen covers only the un-optimized MEMI "Init". It does not cover MEMI's optimized prompts.

## 8. Execution notes

- 88 cells (RouteStick, episodes 5-22) ran on the Mac in a CPU Docker image. The other 662 ran on a RunPod RTX 4090 pod with CUDA rendering, from a fresh venv at the same pinned commits, with 16 shards in about 50 minutes. Both used the same frozen commit and manifest, and the results were merged into one run directory.
- Two Mac cells that were interrupted (RouteStick ep21 ld_m, killed during the episode; RouteStick ep24 gen, reset wall timeout) were moved aside to `results/e1/e1_eval_interrupted_20261208/` and re-run on the pod.
- The first pod launch used a stale API key (HTTP 401) and stopped with no scored rows. Those 10 error cells are kept in `results/e1/pod_failed_401_launch/` and are not part of the results.
