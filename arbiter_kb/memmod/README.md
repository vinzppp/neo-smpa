# memmod: the three-layer memory module

Design: "Memory 模组架构设计" (2026-12-09). Deterministic code only; no model is called anywhere in this package.

| Layer | File | What it holds |
| --- | --- | --- |
| L1 record | `timeline.py` | Append-only frames, commands and meta of one episode, with data-quality flags |
| L2 facts | `facts.py` | Events (the frozen `Detectors`, one per phase), holding, paths cut at events, arrivals, lifts, command statistics |
| L2 beliefs | `beliefs.py` | `belief("Inside", cube)` from one of three providers: `bsg`, `simple`, `none` |
| L3 API | `api.py` | `Memory` (the queries), `TaskView` (what a task program returns), `render` (the text and two guards) |
| adapter | `module.py` | `MemoryModule`: the harness interface of the other memory arms |
| tools | `replay.py`, `design.py` | Offline replay and raw-trace probe; generated API description and smoke run |
| programs | `programs/<name>/<Task>.py` | One `view(mem) -> TaskView` per task |

## Names and thresholds

- Frame flags: `phase_start`, `jump` (hand moved more than 0.08 m in one frame), `obj_jump:<id>` (an object's track moved more than 0.08 m between two consecutive sightings, including across a gap: a track break), `low_q:<id>` (track quality below 0.5).
- Command flags: `unparsed`, `failed` (result is not `"executed"`), `no_time` (no frame recorded while it ran).
- Queries: `goal menu label now frames commands frames_of issues goal_number goal_ordinal goal_colors objects cls visible xyz pixel last_seen object_at mean_xy ee events held lifts path arrivals counts stalled belief`.
- `path(...).segments(by="stops" | "visits")`; a clean path ends a piece at every jump and drops a piece shorter than 3 frames that follows one.
- Guards in `render`: STALLED when the latest 3 commands (`stall_n`) had the same label and made no progress (it lists the other options and never repeats the stalled label in NEXT); UNCERTAIN when `TaskView.confidence` is below 0.8 (`tau`).
- The text the action model reads ends with `NEXT: <why> -> choose '<label>', point [y, x] | null`.

Only `belief()` returns the (value, conf, t, source, support, probs) record. The other queries return plain values
from deterministic code; events carry a `conf` field that is 1.0 today.

## Harness arms (`stress/mop_policy.py`)

| Arm | Task programs | Belief provider |
| --- | --- | --- |
| `mem3_m` | `programs/ref` | `bsg` |
| `mem3s_m` | `programs/ref` | `simple` (the BSG ablation) |
| `mem3n_m` | `programs/ref` | `none` |
| `mem3x<dir>_m`, `mem3sx<dir>_m`, `mem3nx<dir>_m` | `programs/<dir>` | as above |
| `mem3xledger_m` | none: the task-agnostic ledger only (records sample episodes for a designer) | `bsg` |
| `mem3d_m`, `mem3dx<dir>_m` | as without the `d`; the NEXT line is executed without asking the controller | as above |

The direct arms are a diagnostic of the programs alone. At a decision whose text has no usable NEXT (the program
cannot tell, raised, or named a label that is not on the menu) the controller is asked as in the normal arm and the
call is logged with `"fallback": true`; report success overall and for the episodes without a fallback. Every mem3
call log also has `segment` (what the controller saw), `next` (the parsed NEXT) and `followed`.

All use the matched policy and the same prompt layout as `opus_code_m`. Set `MEMMOD_DUMP=<dir>` to record each episode
to `<dir>/<Task>_ep<episode>.pkl` (the bsg2 dump format).

## The reference programs are not a blind design

`programs/ref/` was written by the framework's author, who had read the E2 reports, the RouteStick analysis and
`opus_code_memory.py`. They exist to exercise the API and to make the BSG ablation runnable. They were tested on
synthetic episodes only (`tests/test_memmod.py`), never on RoboMME episodes. Programs written by a designer model
go through `scripts/memmod_design.py`.

## Commands (no model call unless stated)

```sh
python -m pytest -q tests/test_memmod.py
python -m arbiter_kb.memmod.replay texts  DUMP.pkl --programs ref --belief bsg     # what the memory would have said
python -m arbiter_kb.memmod.replay trace  DUMP.pkl --who ee --phase demo --every 5 # raw positions over time
python -m arbiter_kb.memmod.replay issues DUMP.pkl
python -m arbiter_kb.memmod.replay diff   DUMP_DIR --a programs=ref,belief=bsg --b programs=ref,belief=simple
python -m arbiter_kb.memmod.replay agree  DUMP_DIR --against opus                  # NEXT vs opus_code_m on the same history
python scripts/memmod_belief_eval.py --source perceived --split train              # bsg vs simple on HODOR traces
python scripts/memmod_design.py dossier RUN_DIR DUMP_DIR                           # sample episodes from mem3xledger_m rows
python scripts/memmod_design.py prompt                                             # the designer's round-0 prompt
python scripts/memmod_design.py write                                              # PAID: one designer call, five files
python scripts/memmod_design.py revise RUN_DIR K DUMP_DIR                          # PAID: one call -> round K+1
python scripts/memmod_design.py select RUN_DIR K_MAX                               # most train successes over all tasks
```

A replay feeds the recorded calls to another memory. The commands are the recorded ones, so it answers "given this
history, what would this memory have said", not "what would have happened": use it to debug, not to evaluate.
The dump holds one text per decision; `replay` aligns by decision and also reads older dumps with several.

The protocol, the evaluation episodes and the selection rule of a designer run are fixed in
`experiments/memmod_design/PREREG.md` before the first paid call.
