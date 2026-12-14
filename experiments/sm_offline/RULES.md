# Offline check of the state-machine memory (deterministic part), SwingXtimes

Written before the scoring script exists. Free: CPU only, no model call, no simulator.

## Question

On the recorded real-perception episodes, does an explicit state machine with (1) a verified, commit-once target
set and (2) transitions committed when they happen, choose the right next step at the decision where the frozen d1
program first chose wrong?

## Data

- Episodes: SwingXtimes train 60-79, arm `mem3dxd1_m` (d1 executed directly), detector vocab v2: 20 episodes, 9 won,
  11 lost. Dumps `results_perceived/dump_direct_v2/`, per-frame truth in `results_perceived/perception/log/`.
- These 20 episodes are a development set: their failures were analysed before this design (extra target tracks).
  The author also saw episode 61's perception log (a target track 0.22 m above the table) before writing these
  rules; no rule uses height.
- Images were not saved, so no visual check is possible here.

## The state machine (fixed here)

States: `pick -> go_right -> go_left -> (go_right | put) -> press -> done`, with `swings` counting completed left
visits; N = the repeat count in the goal (1 if none). After the N-th left visit the next state is `put`.

Subgoal per state (menu label found by words, as d1 does): pick = "pick", go_right / go_left = "top" + "target",
put = "put", press = "press".

Transitions are evaluated frame by frame on the recorded stream and committed with their frame time; a committed
transition is never undone:
- pick -> go_right: gripper width between 0.01 and 0.07 m for 3 consecutive frames (closed on something).
- go_right -> go_left: holding, and the hand within 0.08 m (xy) of the committed RIGHT target for 3 consecutive frames.
- go_left -> next: holding, and the hand within 0.08 m (xy) of the committed LEFT target for 3 consecutive frames;
  swings += 1; next = put if swings == N else go_right.
- put -> press: gripper width above 0.07 m for 3 consecutive frames.
- holding = the pick transition has been committed and put has not.

Target verification (state check), committed once:
- Candidates: tracks of class `target`. A track is static if the xy extent of its sightings is at most 0.03 m and
  persistent if it was seen in at least 10 frames.
- Static, persistent tracks whose mean xy are within 0.05 m are merged into one cluster (sightings summed).
- The goal names two targets (right-side, left-side): keep the 2 clusters with the most sightings. right = smaller y,
  left = larger y (the robot's left is +y).
- The set is committed at the first decision that needs a target and has 2 clusters; it never changes after that.
  With fewer than 2 clusters the machine answers "cannot tell" (counted as wrong).
- The pixel sent is the committed cluster's mean pixel.

Anomaly flag (reported, not used for the choice): the machine stays in the same state for more than 4 decisions.

## Reference and scoring

- Reference machine: the same machine on the simulator truth (target positions from the truth; hand and gripper are
  the robot's own state in both). Its choice at each decision is the correct next step.
- A choice is the menu label plus, for moves, the target it points at: the truth target nearest to the sent pixel
  (truth pixels, highlighted areas excluded). A move is right if that is the reference machine's target side.
- d1's choice at each decision is the recorded command (direct arm: the program's NEXT).
- For each episode: the first decision where d1's choice differs from the reference ("first d1 error"), and whether
  the state machine's choice equals the reference there. Before that decision both ran on the same frames, so the
  comparison is fair; after it the recorded frames follow d1's choice and the comparison is not reported.
- Harm: any decision before the first d1 error (or in a whole won episode) where the state machine differs from
  the reference.

- Sanity of the reference: in the 9 won episodes d1 should agree with the reference machine at every decision. If it
  disagrees in 2 or more won episodes, the reference (thresholds) is wrong and nothing below is read until that is
  understood; the disagreements are reported.

## What changes the decision

- Rescue in at least 8 of the 11 lost episodes, and harm in at most 1 of the 9 won episodes: the deterministic layer
  fixes SwingXtimes's failure mode; propose a closed-loop test (costs money: ask first).
- Rescue in at most 4 of 11: verification and commit as written do not fix it; report as a negative result, no spend.
- In between, or harm in 2 or more won episodes: read the episodes before deciding anything.

## Not covered

What happens after the first changed decision (counterfactual frames do not exist); the LLM check at anomalies;
other tasks (VideoRepick next, with its own machine, written before it is scored).

# VideoRepick (written 2026-12-09, before the VideoRepick scorer exists)

## Data and what was seen before these rules (dev set, exploratory)

Same arm and dumps (`dump_direct_v2`, train 60-79): 9 won, 11 lost. Seen before writing: truth cubes are class
`opaque_bin` (15 eps, 3 identical cubes) or `<colour> cube` (63, 67, 71, 75, 79: 15 cubes, none move); in 3-cube
episodes the cubes are shuffled during the video without the gripper closing; d1's first pick mapped to the nearest
truth cube explains every 1-decision loss and every win; 68 and 69 lose at the third pick (after d1's own put-down);
a pick closes on the truth cube nearest the sent pixel in 21 of 21 picks.

## Scoring (shared by every VideoRepick variant)

- Demo cube: the truth cube whose height exceeds 0.05 m during the demo rows.
- A pick is right if the truth cube nearest its pixel (truth pixels of the row at the decision frame) is the demo
  cube. Put and press carry no point.
- Reference machine on exact robot state: `pick -> put -> (pick | press)`; pick -> put when the gripper width is in
  (0.01, 0.07) for 3 frames after the demo; put -> next when the width is above 0.07 for 3 frames; cycles += 1 on
  put -> next; press when cycles == N (N from the goal, as for SwingXtimes). Its pick is the demo cube.
- Rescue and harm exactly as for SwingXtimes (rescued = right at d1's first error and at every earlier decision).
- Sanity: in won episodes d1 must agree with the reference at every decision (2 or more disagreements: stop).

## Machine under test (card 2): identity anchored at interactions

- Anchor: the hand's xy at the last gripper opening (width rising above 0.07 m after a closing): exact robot state.
  The demo's release anchors the demo cube; after each own put-down the anchor moves to the new release point.
- Follow: after the anchor, in each frame, if the perceived cube detection nearest the estimate is within 0.03 m,
  the estimate moves to it (cubes moving without the robot). While the hand holds the cube (exec), no following.
- Pick pixel: the uv of the most recent perceived cube detection within 0.05 m of the estimate; if none, the most
  recent detection nearest the estimate (and the decision is flagged "unsure": an event).
- Labels from the same exact-state transitions as the reference.

## What changes the decision

- Keep if it rescues at least 6 of 11 lost with harm in at most 1 of 9 won. Drop if it rescues at most 3.

# Re-grounding (cards 11, 11b), FROZEN 2026-12-10 for the held-out run

- A point decision (move, pick) is re-grounded. Candidates: for each detection track of the task's object class
  (SwingXtimes `target`; VideoRepick `cube`; VideoUnmaskSwap `container`), its most recent sighting in the last 10
  frames before the decision, kept if its z is at most 0.05 m above the support plane (card 9: ee z at the first
  closing on something minus 0.02 m; no gate before the first grasp) and its xy is within R = 0.05 m of the policy's
  3D estimate.
- Exactly 1 candidate: snap to it. 0 or more than 1: an EVENT (no action; LLM or look). This is A17's event.
  No fallback to the memory's own pixel (card 11b arm B: 25% wrong snaps on VideoRepick).
- d1's estimate = xyz of the class detection whose pixel is nearest d1's point in the last 30 frames (report the
  lift distance; above 3 px is flagged).
- Scoring: a detection is the truth object whose truth pixel is nearest, if within 10 px; else PHANTOM. Right snap =
  the reference's correct object; wrong snap = another object or phantom. Report right / wrong / phantom / event and
  rescues per policy: `scripts/sm_reground.py --v2`.
- R and the rule were chosen on train 60-79 (cards 11, 11b) and are not changed after the held-out dumps exist.
  VideoUnmaskSwap was never scored on dev with this rule.
