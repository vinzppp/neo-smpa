# memmod designer run d1: protocol fixed before the first paid call (2026-12-09)

Question: with the same designer (Claude Opus 5.5), the same budget and the same loop as E5, does giving the designer
a discoverable API and diagnostic feedback (arbiter_kb/memmod) produce better task programs than E5's blind modules?

## Design loop (scripts/memmod_design.py, MEMMOD_DESIGN=d1)
- Sample episodes for the round-0 dossier: arm `mem3xledger_m` (no task program) on train episodes 0-1 of each task.
- Round 0: one call writes the five task programs. A smoke failure allows one fix call per round.
- Each round runs with the controller (GPT-6 Luna, low effort, matched policy) on train episodes 0-9 of each task
  (50 episodes), as E5. Revisions: rounds 1, 2 and 3, one call each, from the previous round's failed episodes
  only (E5 ran rounds 0-3). A round that the budget cannot pay for is not run.
- Selection: the round with the most train successes summed over the five tasks; ties go to the earlier round. The
  five files of that round are frozen as `programs/d1`. Per-task best rounds are reported but not used.
- Designer budget $3.5 (E5's per-design cap); no call starts with less than $1.0 left.
- The designer sees no validation or test data, no other arm's code or logs, and not `programs/ref`.

## Evaluation (manifests experiments/memmod_d1_eval_v1.json, memmod_d1_bsg_v1.json)
- Episodes: train 60-99 of each task (200 per arm). No arm below was designed or tuned on them. The test split and
  val 35-49 are NOT used for headline numbers: the memmod API and its guards were shaped after reading failures on
  test 0-49 (bsg2, the stall guard) and val 35-49.
- Arms: `mem3xd1_m` (d1 + controller); `mem3dxd1_m` (d1 executed directly: diagnostic); `blind_code_m`,
  `blind_code_m_b`, `blind_code_m_c` (E5's three blind designs + controller). MEMI, LD and the KB text are not run
  here: MEMI's prompts were optimised on train 0-99.
- Primary comparison: `mem3xd1_m` minus the mean of the three blind designs, paired by (task, episode), bootstrap 95%
  interval over pairs. Prediction: positive. Reported per task as well; no per-task claim.
- Diagnostic: `mem3dxd1_m` success overall and for episodes without a controller fallback; the share of decisions in
  `mem3xd1_m` where the controller did what NEXT said.
- BSG ablation: `mem3sxd1_m` and `mem3nxd1_m` on VideoUnmaskSwap train 60-99 only, and only if the selected
  VideoUnmaskSwap program calls `mem.belief()`; otherwise it is reported as not applicable.
- One design is one sample of the designer: a difference smaller than the spread of E5's three designs (61-64 of 75
  on val) is not evidence.
- Infrastructure errors are retried once and otherwise excluded pairwise; program exceptions count as they fall.

## Deviations
- 2026-12-09: the first round-0 call was cut off at 24,000 completion tokens (script cap lower than E5's 48,000 / 16,000 reasoning); it produced one of five files and no train run. The cap was set to E5's, the call repeated with the same prompt, and the designer budget raised by its cost ($0.615) to $4.12. The truncated answer is kept in log_d1/r0_truncated.json.
- 2026-12-09: the instruction-only control and the NEXT-priority / status-only look were stopped early at Vincent's request; N rows per arm were complete (listed in the report). They are incomplete runs and support no claim. (mm_io_eval: mem3xior0_m 198 and mem3xiolr0_m 198 of 200; mm_d1_po_look: not started, 0 rows.)

## Instruction-only control (added 2026-12-09, after the d1 evaluation was read)
- Purpose: separate what the designer gains from seeing data (dossier, train feedback, RoboMME's goal code) from what the writer and the API give. Modelled on designers that see only the instruction.
- Designs `io` (Claude Opus 5.5) and `iol` (GPT-6 Luna as the writer): one call each with MEMMOD_INPUT=io. The prompt has the controller description, three train goals and the menu per task, and the generated API documentation; nothing else. No train run, no revision. One fix call is allowed only if the smoke run on synthetic frames fails; its prompt holds the traceback only. A task whose program is still missing or still fails smoke after that is replaced by a stub `view` that returns `TaskView([], None)` (the controller acts alone); every such replacement is reported.
- Evaluation: arms `mem3xior0_m` and `mem3xiolr0_m` with the controller on train 60-99 (manifest memmod_io_eval_v1.json), paired by (task, episode) with `mem3xd1_m` and the three blind designs of memmod_d1_eval_v1.
- Comparisons (task-stratified bootstrap, 10,000, seed 0): d1 minus io (what data and feedback add for the same writer and API); io minus the mean of the blind designs (the API without data against data without the API); io minus iol (the writer). No prediction is registered for the sign of the last two.
- This control was added after the d1 result was known; the episodes are the same 200 per arm.

## NEXT-priority and status-only arms (added 2026-12-09, after the d1 evaluation was read)
- Reason: in the d1 evaluation the controller did not do what NEXT said in 194 of 1,146 decisions and lost 9 of 200 episodes that direct execution won. The harness's system note says "the latest steps remain authoritative for what is visible now".
- `mem3pxd1_m` (NEXT-priority): frozen programs/d1, the same MEMORY text; in the system note that clause is replaced by "Its last line, NEXT, names the command to send now: answer with exactly that choice and point, unless that choice is not on the menu." Prediction: at least as many successes as `mem3xd1_m` on the same episodes.
- `mem3oxd1_m` (status-only): frozen programs/d1, the original system note; the MEMORY text is shown without its NEXT line, without the UNCERTAIN line, and without the state lines that tell the action (stress/mop_policy.py ACTION_LINES: lines starting with "next" or "rule", lines containing "do not", "keep choosing/waiting", "press/put ... now", "press the button only", "only the button press is left"). The header, the other state lines, "Recent commands" and the STALLED line stay; when a kept line refers to "the NEXT point", that pixel is given as a place. The filter was written after reading d1's texts on train 60-99. Question: how much of d1's result is the stated command and how much is the state. No prediction.
- Interim look: both arms are first run on train 60-79 (100 episodes per arm) and read. This look decides only whether to run the remaining train 80-99; the registered comparison is on all of train 60-99, paired by (task, episode) with `mem3xd1_m` and `mem3dxd1_m` from memmod_d1_eval_v1, task-stratified bootstrap (10,000, seed 0). Numbers from the look are reported as interim.
- The docstring correction in arbiter_kb/memmod/timeline.py (a no_op does not end the episode) changes the module fingerprint of these arms relative to memmod_d1_eval_v1; the code that runs is the same.
