# RouteStick: why the blind design reached 7/15 and bsg2 14/15 (validation 35-49)

Source: the existing E2 and E5 rows (`results/e5/val_combined`, `results/e5/r2b`); no new runs. "Decoded plan" is the list of demo moves that `blind_code_m` (frozen bc_r2) printed in its MEMORY text at the first decision.

## 1. What happened, episode by episode

| Val ep | bsg2 commands (result) | blind decoded plan | blind commands (result) | blind's last decoded move, sideways shift |
|---|---|---|---|---|
| 35 | cbcbaba (S) | c b c b a b a | cbcbaba (S) | +0.2 cm (weak) |
| 36 | dbb (S) | d b **a** | dba (F) | +25.1 |
| 37 | cdd (S) | c d d | cdd (S) | +0.1 (weak) |
| 38 | b (F) | a c b d b | acbdb (S) | +0.1 (weak) |
| 39 | bcdd (S) | b c d **c** | bcdc (F) | +14.0 |
| 40 | bbb (S) | b b **a** | bba (F) | +26.3 |
| 41 | dbb (S) | d b **a** | dba (F) | +27.0 |
| 42 | dddca (S) | d d d c a | dddca (S) | +27.9 |
| 43 | abbdcaa (S) | a b b d c a a | abbdcaa (S) | 0.0 (weak) |
| 44 | dd (S) | d **c** | dc (F) | +13.8 |
| 45 | dd (S) | d **c** | dc (F) | +13.5 |
| 46 | dacc (S) | d a c **d** | dacd (F) | −12.4 |
| 47 | dabaa (S) | d a b a a | dabaa (S) | 0.0 (weak) |
| 48 | da (S) | d a | da (S) | +13.8 |
| 49 | ddb (S) | d d **a** | dda (F) | +25.9 |

- In all 8 blind failures, every move but the last matches bsg2's successful sequence, and only the **last decoded move is wrong**.
- In all 8 failures the controller followed the blind plan exactly. These are decoding errors, not cases where Luna ignored a correct recommendation.
- opus_code_m got 15/15 and MEMI fields 6/15. bsg2's single failure (ep38) is one command `b` that ended the episode; the blind module was right there.

## 2. The cause: the last demonstration frame jumps back to the start

- In every RouteStick episode (15 val, 10 train), the sideways shifts of the blind decoded moves **sum to zero** (±0.1 cm). So in the world frame the demonstration path always ends where it started.
- The demonstration has 50·k + 1 frames for k moves (101, 151, 201, 251, 351). The observation text the controller sees ends at t = 99 with the hand far from its start. bsg2's decoded path in the same episode shows extra passes at t = 100, the final demonstration frame. So that frame holds the hand back at its starting pose: a one-frame jump, not a move.
- The blind module cuts the demonstration into k equal 50-step pieces and reads each piece's direction from the chord between its end points (`_rs_analyse`, `_arc`). The final piece therefore contains the last real move **plus** the jump back. Its chord is (last move) + (return to start).
- When the real moves do not cancel, the jump flips the sign of the last piece. Two examples:
  - ep44, real d d: −13.8 + (+27.6) = +13.8, so the module wrote "left" ('c') instead of "right" ('d').
  - ep36, real d b b: −12.5 + (+37.6) = +25.1, so 'a' instead of 'b'.
- When the real moves already cancel (ep48: d a), there is no jump and the plan is right. The same holds when the last move is large enough that the jump does not flip its sign (ep42).
- bsg2 and opus_code_m do not cut the path by time; they cut it at events.
  - bsg2 detects each pass of the hand round a stick, using the stick line and a hysteresis.
  - opus_code_m cuts the path at visits to targets.
- With either method, the jump only adds spurious moves after the real ones: bsg2 lists passes at t = 100, and opus_code_m adds a third, LEFT move in ep44. Those extra moves are never needed, because the environment ends the episode with success once the real route is done.

## 3. Why three rounds of train feedback did not fix it

The blind designer stayed at 5, 6, 6 and 6 of 10 on train RouteStick, and it failed in the same way (train ep0, ep1: plan "b a" and "d c", shifts summing to zero).

- The feedback was the module's own MEMORY text, the command, the result and the outcome of each decision. It held no raw observations or trajectories and no correct route.
  - The designer saw that a plan had been followed and the episode still failed. It could not see that the final frame jumps back.
- Its own diagnoses show this:
  - r1 replaced pause-based cutting with 50-step cutting. It inferred this from "100 frames for 2 moves", which made the cut boundaries fixed and kept the jump inside the last piece.
  - r2 trimmed still frames and stopped adding the first execution frame to the demonstration path (a correct guess about a nearby cause).
  - r3 wrote that in ep0 and ep1 "the demo path is a full circle around one stick, i.e. out and back with the same rotation", and that it "could not see why these fail". It read the artefact as part of the route and left the code unchanged.
- bsg2's designer had what the blind designer lacked: debugging on full frames (val 0-4) and the confirmation study's failure analysis.

## Lesson

The blind design lost RouteStick to a single data artefact: the last demonstration frame returns the hand to its start. A segment-by-time decoder folds that jump into the last move, while an event-based decoder (bsg2's stick passes, opus_code_m's target visits) only appends harmless extra moves. Feedback built from the module's own text and success flags could not reveal the artefact, even over three rounds; the designer saw that a correct-looking plan failed but not why. So most of bsg2's RouteStick advantage, and thus most of its extra margin over MEMI, came from knowledge of the data (here, how the demonstration ends), not from the idea of a code-computed task view. For future automatic design loops, the feedback should include a short raw trace (positions over time) of a failed episode, not only the module's own summary.
