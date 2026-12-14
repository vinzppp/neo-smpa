"""A designer model writes the five step tables (RECIPE: data, not code) for the primitive library, once per task,
and revises them from train results. Plan and pre-registration: ai/plans/opus_recipe.md.

The protocol follows scripts/memmod_design.py (design d1) where it can: the same designer model, one call per round
that writes all five tasks, sample episodes from train 0-1, feedback from train 0-9, round 0 plus at most 3
revisions, the round with the most train successes is frozen (ties -> earlier). What differs: the answer is five JSON
step tables, loaded only if they pass validate(); at run time the tables are executed directly by
primitives.run(commit=True) with places="flat" and checks on (the switches of the new method), no model call.

Designs (RECIPE_DESIGN):
  rcx  control line: sample episodes recorded from the simulator's state (experiments/memmod_design/dossier.txt,
       the file d1 was given); feedback from direct runs on simulator rows (bridge memi_named)
  rcp  main line: sample episodes recorded with HODOR perception (experiments/recipe_design/dossier_perceived.txt,
       built by `dossier`); feedback from direct runs with HODOR perception (bridge memi_slots)
  rci  instruction only: goals, menus and the interface; no RoboMME code, no sample episodes, no feedback, no revision

  prompt [--gap]            print the round-0 prompt (no call). --gap: for rcp without its sample file, print the
                            prompt with the gap marked (never sent: `write` refuses without the file)
  dossier RUN_DIR DUMPS     rcp only: build the sample file from mem3xledger_m rows (train 0-1, HODOR) and dumps
  validate FILE             parse and validate an answer text (no call, nothing stored)
  write                     round 0: one call -> arbiter_kb/memmod/programs/<D>r0/<Task>.py for the valid tables
  check K                   re-validate round K's stored tables, check the files' hashes, smoke-run them (no call)
  fix K                     one call per round at most, only if round K has a rejected table or a smoke failure
  revise RUN_DIR K DUMPS    feedback from the mem3dx<D>rK_m rows (train 0-9 only) -> one call -> round K+1
  select RUN_DIR K_MAX      the round with the most train successes over the five tasks (ties -> earlier) ->
                            programs/<D>/ ; rci: `select - 0` freezes round 0 (it has no train run)
  spend                     recorded designer cost, the cap and the calls made
  record-lost USD           after a call that died without a record: book its cost by hand and clear the marker
  restore K                 store round K again from its logged answer (no call; after a crash between call and store)
  verify RUN_DIR ARM BRIDGE check evaluation rows of the frozen tables: bridge, no model call, the same code and files

Harness arms: mem3dx<D>r<K>_m for a round, mem3dx<D>_m for the frozen tables (executed directly; the manifest names
the bridge and sets direct_fallback none). Budget per design: BUDGET_USD below (RECIPE_BUDGET_USD can only lower
it); no call starts with less than RESERVE_USD left, with an unbooked call pending, or under a name already used.
Every prompt and answer is written to experiments/recipe_design/log_<D>/. The OpenRouter key is read from the repo
.env inside this process and never printed. This script never reads the hand-written step tables (programs/prim,
programs/primc) or programs/d1; leak_check() stops a prompt that contains a line of any existing program.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import pprint
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arbiter_kb.memmod import anchors, primitives  # noqa: E402
from arbiter_kb.memmod import replay as rp  # noqa: E402
from arbiter_kb.memmod.design import smoke  # noqa: E402
from arbiter_kb.memmod.module import PROGRAMS  # noqa: E402
from scripts import memmod_design as md  # noqa: E402  (helpers only; nothing of d1 is changed or re-run)

MODEL = "anthropic/claude-opus-5.5"  # fixed: another model would break the cost bounds below
TASKS = md.TASKS
EXISTING_PROGRAMS = PROGRAMS  # what leak_check reads: every program in the repository (never redirected)
DIR = ROOT / "experiments/recipe_design"
# line: what the record is made from; sample: the round-0 sample episodes; rounds: revisions allowed after round 0
DESIGNS = {
    "rcx": {"line": "exact", "sample": ROOT / "experiments/memmod_design/dossier.txt", "rounds": 3, "budget": 3.5, "bridge": "memi_named"},
    "rcp": {"line": "perceived", "sample": DIR / "dossier_perceived.txt", "rounds": 3, "budget": 3.5,
            "bridge": "memi_slots"},
    "rci": {"line": "instruction", "sample": None, "rounds": 0, "budget": 5.0, "bridge": None},
}
DESIGN = os.environ.get("RECIPE_DESIGN", "rcx")
assert DESIGN in DESIGNS, f"RECIPE_DESIGN: one of {sorted(DESIGNS)}"
CFG = DESIGNS[DESIGN]
LOG = DIR / f"log_{DESIGN}"
BUDGET_USD = min(CFG["budget"], float(os.environ.get("RECIPE_BUDGET_USD", CFG["budget"])))
RESERVE_USD = 1.3  # above the worst case of one call: 48,000 output tokens ($0.96) + 70,000 input ($0.28); call()
#                     also bounds each request by its real length
MAX_TOKENS, REASONING_TOKENS = 48000, 16000  # as d1 (its round 0 used 33,443 output tokens; 16,000 is not a hard cap)
USD_PER_TOKEN = (4e-6, 20e-6)  # input, output: used only when a response carries no cost (then booked as estimated)
PENDING = "CALL_PENDING"
FEEDBACK_EPISODES, SAMPLE_EPISODES = range(10), range(2)  # train episodes a prompt may hold; nothing else
MAX_FAILED, MEMORY_CHARS, EPISODE_CHARS, TRACE_CHARS, TRACED = 5, 500, 4000, 2200, 2
MAX_TABLE_CHARS, MAX_STEPS, MAX_REPEAT, MAX_DEPTH = 8000, 40, 10, 2

SYSTEM = ("You are an expert robot-task engineer. Answer with five JSON step tables, each in its own ```json block: "
          'an object {"task": "<Task>", "recipe": {...}}.')
INSTRUCTION = """Write the step tables for five robot tasks: one table per task, as JSON data. A memory module
records everything that happens in an episode. Before each decision a fixed interpreter reads that record and your
table and gives the robot's next command. You write each table once; it is then used, unchanged, for every episode
of its task (other colours, other repeat counts, other layouts). No model runs while the robot acts."""
HOW_IT_RUNS = """HOW AN EPISODE RUNS
A robot arm is controlled through a menu of high-level commands. A decision is {"choice": "<label>", "point": [y, x]
or null}; a point is a pixel in a 256 x 256 front image (row y, column x), needed by commands that act on an object.
A motion planner carries the command out. Some tasks start with a demonstration video, recorded before the first
decision. An episode allows at most 50 decisions and ends with success as soon as the environment finds the task
achieved (this can be before your last step).
- The interpreter's next command is executed as it is. Nobody reviews or corrects it.
- If the interpreter gives no next command at a decision, the episode ends there and counts as failed. That happens
  when a role a step needs is not bound (also: the container hiding a colour is not found, or the goal names no
  colour at a hider role's index), a blocking check fails, a label is not on the menu, the steps are used up, a
  demo-path replay reads no move from the demonstration, the interpreter raises an error, or a step failed its `done`
  check on 3 executed commands in a row. After a command of a `terminal` step has been executed there is never a next
  command: if that command did not make the environment end the episode with success, the episode is failed.
- The environment can also end an episode as failed at once.
- Command results: "executed" (the simulator ran it; this says nothing about task progress) and "no_op" (a valid
  command that changed nothing; no time passes) let the episode go on. A command the simulator rejects (not on the
  menu, a missing or unusable point) or cannot plan ends the episode as failed.
- Only executed commands move the step pointer, with two exceptions: a `wait` step is passed when its command is
  refused (a no_op), and a "put" step is skipped when the object is already released after its work. If the same
  label made no progress 3 times in a row (no time passed), it is not given again: the interpreter's alternative is
  given if it has one, else there is no next command."""
PERCEPTION = {
    "exact": """WHAT THE RECORD IS MADE FROM
The simulator's state: in every frame each visible object's class, pixel centre and 3D position are exact, as are the
hand's position and finger opening. Object ids are geometric tracks, not identities: a track can break or change
when an object is hidden or moved.""",
    "perceived": """WHAT THE RECORD IS MADE FROM
A camera-based detector and tracker, not the simulator's state. An object's class is the detector's guess and can be
wrong for a whole episode (for example a flat target reported as a cube or as a button); tracks can be lost, split or
swapped; 3D positions are estimates. Only the hand's position and finger opening are exact.""",
    "instruction": """WHAT THE RECORD IS MADE FROM
The robot's view of the scene: per frame, the visible objects (class, pixel centre, 3D position) and the hand's
position and finger opening. Depending on the run it comes from the simulator's state or from a camera-based detector
whose classes and tracks can be wrong.""",
}
SKELETON = """THE ANSWER FORMAT (a skeleton, not an example: every <...> is yours to fill; "labels" and "steps" are
required, every other key is optional, and a step holds only the keys it needs)
```json
{"task": "<Task>",
 "recipe": {
  "labels": {"<label name>": [["<word>", ...], ...]},
  "roles":  {"<role name>": {"bind": "<kind>", "cls": "<class>", ...}},
  "need":   ["<role name>", ...],
  "steps":  [
    {"do": "<label name>", "role": "<role name>", "visit": <radius>, "wait": true, "terminal": true,
     "pre":  [["<check name>", {<parameters>}], ...],
     "done": [["<check name>", {<parameters>}], ...]},
    {"repeat": "goal_number", "body": [<step>, ...]},
    {"replay": "demo_path", "done": [["<check name>", {<parameters>}], ...]}
  ],
  "hold": {"verify": <true or false>, "lift": "<role or class>"}
 },
 "notes": "<optional: why you cut the task this way; logged, never used>"}
```"""
RULES_OF_CUTTING = """HOW TO CUT A TASK INTO STEPS
R1 One step is one menu command. Put a step boundary where the world changes in a way the latest frame can confirm
   (picked up, put down, arrived), and give that step the `done` check that confirms it.
R2 A conclusion about identity whose change cannot be seen is not a step. It is a role's binding: made once, from
   past facts, and never rewritten from the current view. The current view can only check that the object is still
   near where it is expected (a `pre` check); a failure is reported, the identity is not decided again.
R3 A static layout that can be seen is read from the view when it is first needed, and then kept.
R4 `pre` holds only what this step really needs."""
REQUIREMENTS = """REQUIREMENTS
- Five ```json blocks, one per task: RouteStick, SwingXtimes, VideoUnmaskSwap, StopCube, VideoRepick. Each block is
  one JSON object {"task": ..., "recipe": ..., "notes": ...}. Data only: no code, no comments inside the JSON.
- Use only the keys, bind kinds and check names of the interface above. Whether a check blocks or passes is fixed by
  the library; a table cannot change it.
- A table is loaded only if it passes the loader's validation; a rejected table is not run and its task counts as
  failed on every episode. The loader rejects:
{rules}

Answer with the five blocks."""
REVISE = """Your tables were executed directly on train episodes 0-9 of each task ({n} episodes per task), with the
same kind of record as above. The results and logs follow.

{feedback}

Revise the tables so that more new episodes of these tasks succeed. Answer with the five complete blocks (unchanged
ones too), in the same format."""
FIX = """Some of your tables were rejected by the loader or failed a run on synthetic frames:

{problems}

Fix them. Answer with the five complete blocks (unchanged ones too), in the same format."""
GAP = ("[SAMPLE EPISODES MISSING: experiments/recipe_design/dossier_perceived.txt does not exist yet. It is built by "
       "`recipe_design.py dossier` from train episodes 0-1 recorded with HODOR perception; see ai/plans/opus_recipe.md "
       "section 6. This prompt is not sent in this state.]")
SAMPLE_HEAD = {
    "exact": "SAMPLE EPISODES (train episodes 0-1 of each task, recorded from the simulator's state and run with no "
             "step table: a language-model controller chose the commands alone, with a task-agnostic record. For "
             "each: what the record holds, and the commands that were executed. The `mem.` names are the memory "
             "module's queries; the interpreter reads the same record.)\n",
    "perceived": "SAMPLE EPISODES (train episodes 0-1 of each task, recorded with the camera-based detector and "
                 "tracker and run with no step table: a language-model controller chose the commands alone, with a "
                 "task-agnostic record. For each: what the record holds, and the commands that were executed. The "
                 "`mem.` names are the memory module's queries; the interpreter reads the same record.)\n",
}
FILE = '''# Step table written by {model} (design {design}, round {k}). Generated by scripts/recipe_design.py from the
# validated JSON answer; not edited by hand (its sha256 is in experiments/recipe_design/log_{design}/tables_r{k}.json).
from arbiter_kb.memmod import primitives

RECIPE = {recipe}


def view(mem):
    with primitives.options(places="flat", checks=True):
        return primitives.run(mem, RECIPE, commit=True)
'''


def round_dir(k: int) -> Path:
    return PROGRAMS / f"{DESIGN}r{k}"


def arm(k: int) -> str:
    return f"mem3dx{DESIGN}r{k}_m"


def task_info() -> dict:
    return json.loads(md.TASK_INFO.read_text())


# ---- the interface text, generated from the source ------------------------------------------------------------------

BINDS = {"colour": {"cls"}, "extremes": {"cls", "sides"}, "demo_grasp": {"cls"}, "hider": {"cls", "index"}}
PLACED = ("extremes", "demo_grasp")  # bind kinds whose roles get a place (primitives.bind_once fills `places`)
SIDES = ("right", "left")  # anchors.extremes
STEP_KEYS = {"do", "role", "visit", "wait", "terminal", "pre", "done"}


def check_params(name: str) -> list[str]:
    """The parameters a table may give a check: the check function's keyword arguments that have a default."""
    sig = inspect.signature(primitives.CHECKS[name][3])
    return [p.name for p in sig.parameters.values()
            if p.default is not inspect.Parameter.empty and p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]


def _doc(fn) -> str:
    return " ".join((inspect.getdoc(fn) or "(no documentation)").split())


def _source_between(module, start: str, end: str) -> str:
    src = inspect.getsource(module)
    a, b = src.index(start), src.index(end)
    assert 0 <= a < b
    return src[a:b].rstrip()


def _file_doc(path: Path, name: str | None = None) -> str:
    """A docstring read from a file's text (no import: stress/* needs the simulator's packages)."""
    tree = ast.parse(path.read_text())
    node = tree if name is None else next(n for n in ast.walk(tree) if getattr(n, "name", None) == name)
    return inspect.cleandoc(ast.get_docstring(node, clean=False))


def _code_lines(path: Path, start: str, end: str) -> str:
    """The code lines of a file from `start` up to `end`, without its comment-only lines."""
    text = path.read_text()
    a = text.index(start)
    return "\n".join(line for line in text[a:text.index(end, a)].splitlines() if not line.lstrip().startswith("#"))


def record_doc() -> str:
    """What the designer is told about the record's objects and classes and about how goal words reach them. Read
    from the source (types, the memory's goal and menu queries, the two observation bridges, the detector's
    vocabulary); nothing here comes from an episode."""
    from arbiter_kb import task_items
    from arbiter_kb import types as kb_types
    from arbiter_kb.memmod import api
    from arbiter_kb.memmod.design import _fields

    def sig(owner, fn):
        return f"{owner}{fn.__name__}{inspect.signature(fn)}\n    {_doc(fn)}"

    vocabulary = next(p for p in _file_doc(ROOT / "stress/perceived_capture.py").split("\n\n")
                      if p.startswith("Vocabulary"))
    return "\n\n".join([
        "# one frame of the record (arbiter_kb/types.py)\n```python\n" + _fields(kb_types.ObjObs) + "\n\n"
        + _fields(kb_types.FrameObs) + "\n```",
        "# how the interpreter reads the goal text, the menu and the objects (arbiter_kb/memmod/api.py)\n"
        + "\n".join(sig("Memory.", getattr(api.Memory, n)) for n in ("objects", "goal_colors", "goal_number", "label")),
        "# the classes when the record comes from the simulator's state (stress/common_scene.py, _label; such runs use "
        "the bridge memi_named)\n" + _file_doc(ROOT / "stress/common_scene.py", "_label") + "\n```python\n"
        + _code_lines(ROOT / "arbiter_kb/common_observation.py", "CORE_CLASSES = ", "\n\n") + "\n```",
        "# the classes when the record comes from the camera-based detector (stress/perceived_capture.py, vocabulary "
        "v2; arbiter_kb/task_items.py)\n" + vocabulary + "\n```python\n"
        + _code_lines(ROOT / "stress/perceived_capture.py", "EXTRA_NOUNS = ", "\n\n") + "\n"
        + _code_lines(ROOT / "arbiter_kb/task_items.py", "COLORS = ", "\n\n") + "\n```\n"
        + "\n".join(sig("", fn) for fn in (task_items.parse_task_items, task_items.open_vocabulary)),
    ])


def interface_doc() -> str:
    """What the designer is told about the step-table interface. Every part is read from the source at call time
    (docstrings, signatures, source lines), so it cannot drift from the code that runs the tables."""
    paragraphs = {p.split()[0]: p for p in (inspect.getdoc(primitives) or "").split("\n\n")}
    head = [paragraphs[k] for k in ("Five", "P1", "Recipe", "Commit-once", "Modes")]  # KeyError: the docstring changed
    functions = [primitives.label, primitives.bind_once, primitives._bind_places, primitives.track_by_position,
                 primitives.locate_hider, primitives.demo_path_moves, primitives.route_labels, primitives._visited,
                 anchors.eligible, anchors.support_z, anchors.table_clusters, anchors.flat_places, anchors.extremes,
                 anchors.RepickMachine]
    checks = []
    for name, (k, action, at, fn) in primitives.CHECKS.items():
        effect = "blocks: no next command" if action == "block" else \
            "passes: as `pre` the step is given anyway; as `done` the step is not passed and is given again"
        checks.append(f'"{name}"  ({k}; allowed in `{at}` only; a failure {effect}; parameters: '
                      f'{", ".join(check_params(name)) or "none"})\n    {_doc(fn)}')
    return "\n\n".join([
        "# arbiter_kb/memmod/primitives.py: the module's documentation (the names prim, prim1, prim1f, primc and "
        "ai/... in it are internal modes, directories and notes; you do not have those files and do not need them)\n"
        + "\n\n".join(head),
        "# how your tables are run: primitives.run(mem, RECIPE, commit=True) with places=\"flat\" and checks=True",
        "# the functions behind the keys (signature and documentation)\n" + "\n".join(
            f"{fn.__name__}{inspect.signature(fn.__init__ if inspect.isclass(fn) else fn)}\n    {_doc(fn)}"
            for fn in functions),
        "# the constants (arbiter_kb/memmod/anchors.py; metres)\n```python\n"
        + _source_between(anchors, "GRIP_CLOSED = ", "\n\ndef eligible") + "\n"
        + _source_between(anchors, "FLAT_SD_M = ", "\n\ndef flat_places") + "\n```",
        "# the six checks (primitives.CHECKS)\n" + _source_between(primitives, "# ---- checks:", "def _grasped")
        + "\n\n" + "\n\n".join(checks) + "\n\n" + _source_between(primitives, "REDO_MAX = ", "\n\nCHECKS"),
        "# the interpreter's source (primitives.py; the final authority on what every key does)\n```python\n"
        + "\n\n".join(inspect.getsource(f).rstrip() for f in (
            primitives.bind_once, primitives._expand, primitives.run, primitives._validate, primitives._done,
            primitives._pre, primitives._point)) + "\n```",
    ])


# ---- validation ---------------------------------------------------------------------------------------------------------

RULES = [  # shown to the designer; validate() enforces exactly these
    'a block that is not one JSON object {"task", "recipe", "notes"}, a task name that is not one of the five, or '
    f"a recipe longer than {MAX_TABLE_CHARS} characters",
    'a recipe key other than "labels", "roles", "need", "steps", "hold"; "labels" or "steps" missing; no step',
    "a label that is not a list of word lists, or of which no alternative is found on the task's menu (every word "
    "in one option's action text)",
    'a bind kind other than "colour", "extremes", "demo_grasp", "hider", or a role with other keys than its kind '
    'takes: colour {cls}, extremes {cls, sides}, demo_grasp {cls}, hider {cls, index} with index a whole number 0-3; '
    'sides other than "right" and "left"; more than one extremes role or more than one demo_grasp role (the interpreter keeps one of each); a '
    "role named like a side",
    "a role name in a step that is neither a colour, demo_grasp or hider role nor a side of the extremes role; a "
    "name in `need` that is not a colour role, a demo_grasp role or a side of the extremes role (a hider role is "
    "found only when a step uses it, so it can never be in `need`)",
    'a step that is not one of: a command step (keys "do", "role", "visit", "wait", "terminal", "pre", "done"), '
    '{"repeat", "body"}, {"replay": "demo_path"} with an optional "done"',
    f'"do" that is not a label name; "repeat" other than "goal_number" or a whole number 1-{MAX_REPEAT}; repeats '
    f"nested deeper than {MAX_DEPTH}; more than {MAX_STEPS} steps written; \"wait\" or \"terminal\" other than true or false "
    "(false is the same as leaving it out), or both true in one step",
    "a command step whose menu option needs a point but that has no role (the simulator rejects a missing point and "
    "the episode ends)",
    '"visit", or the check "arrived" on a command step, with a role that has no place (only the sides of an extremes '
    'role and a demo_grasp role have one), or without a radius between 0 and 1 metre ("visit": r, "arrived": '
    '{"r": r}); "arrived" on a demo-path replay with any parameter',
    "a check name that is not one of the six, a check in the wrong list (`pre` or `done`), a parameter the check does "
    'not take, "places" with k other than 1 or 2',
    '"hold" with keys other than "verify" (true or false) and "lift" ("role" or "class"; left out, it is "class"); '
    '"hold" with verify true '
    'and no label named "pick" (the interpreter gives that label when the object is no longer held)',
]


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _resolves(alternatives, menu) -> dict | None:
    """The menu option the interpreter would take for a label (primitives.label / Memory.label), or None."""
    for words in alternatives:
        for o in menu:
            if all(str(w).lower() in str(o.get("action", "")).lower() for w in words):
                return o
    return None


def validate(task: str, recipe, menu: list) -> tuple[list[str], list[str]]:
    """(errors, warnings) of one step table against RULES and the task's menu. No error: the table is loaded."""
    err, warn = [], []
    if not isinstance(recipe, dict):
        return ["the recipe is not a JSON object"], warn
    if len(json.dumps(recipe)) > MAX_TABLE_CHARS:
        err.append(f"the recipe is longer than {MAX_TABLE_CHARS} characters")
    extra = set(recipe) - {"labels", "roles", "need", "steps", "hold"}
    if extra:
        err.append(f"unknown recipe keys {sorted(extra)}")
    labels, roles, steps = recipe.get("labels"), recipe.get("roles", {}), recipe.get("steps")
    if not isinstance(labels, dict) or not isinstance(steps, list) or not steps:
        return err + ['"labels" (an object) and "steps" (a non-empty list) are required'], warn
    option = {}
    for name, alts in labels.items():
        if not (isinstance(alts, list) and alts and all(
                isinstance(ws, list) and ws and all(isinstance(w, str) and w for w in ws) for ws in alts)):
            err.append(f"label {name!r}: not a list of word lists")
            continue
        option[name] = _resolves(alts, menu)
        if option[name] is None:
            err.append(f"label {name!r}: no alternative is found on the menu of {task}")
    usable, placed, needable, kinds = set(), set(), set(), []
    if not isinstance(roles, dict):
        err.append('"roles" is not an object')
        roles = {}
    for name, spec in roles.items():
        kind = spec.get("bind") if isinstance(spec, dict) else None
        if kind not in BINDS:
            err.append(f"role {name!r}: bind kind {kind!r} is not one of {sorted(BINDS)}")
            continue
        kinds.append(kind)
        if set(spec) != BINDS[kind] | {"bind"}:
            err.append(f"role {name!r}: a {kind} role takes exactly the keys {sorted(BINDS[kind] | {'bind'})}")
            continue
        if not (isinstance(spec["cls"], str) and spec["cls"]):
            err.append(f"role {name!r}: cls is not a class name")
        if name in SIDES:
            err.append(f"role {name!r}: a role cannot be named like a side")
        if kind == "extremes":
            sides = spec["sides"]
            if not (isinstance(sides, list) and sides and len(set(map(str, sides))) == len(sides)
                    and all(s in SIDES for s in sides)):
                err.append(f"role {name!r}: sides must be a list of \"right\" and \"left\"")
            else:
                usable |= set(sides)
                placed |= set(sides)
                needable |= set(sides)
        else:
            if kind == "hider" and not (_is_int(spec["index"]) and 0 <= spec["index"] <= 3):
                err.append(f"role {name!r}: index must be a whole number 0-3")
            usable.add(name)
            if kind != "hider":  # a hider role is located lazily and never enters `bound`: `need` would never pass
                needable.add(name)
            if kind in PLACED:
                placed.add(name)
    for kind in ("extremes", "demo_grasp"):
        if kinds.count(kind) > 1:
            err.append(f"more than one {kind} role")
    need = recipe.get("need", [])
    if not isinstance(need, list) or any(not isinstance(r, str) or r not in needable for r in need):
        err.append(f'"need" must list role names out of {sorted(needable)} (never a hider role)')
    n_steps = [0]

    def checks_of(s, at, where, route):
        items = s.get(at, [])
        if not isinstance(items, list):
            err.append(f"{where}: `{at}` is not a list")
            return
        for item in items:
            if not (isinstance(item, list) and len(item) == 2 and isinstance(item[1], dict)):
                err.append(f"{where}: a check is [name, {{parameters}}]")
                continue
            name, params = item
            if not isinstance(name, str) or name not in primitives.CHECKS:
                err.append(f"{where}: {name!r} is not a check ({', '.join(primitives.CHECKS)})")
                continue
            if primitives.CHECKS[name][2] != at:
                err.append(f"{where}: check {name!r} is a `{primitives.CHECKS[name][2]}` check, not a `{at}` check")
            unknown = set(params) - set(check_params(name))
            if unknown:
                err.append(f"{where}: check {name!r} does not take {sorted(unknown)}")
            if name == "places":
                if "k" in params and params["k"] not in (1, 2) or isinstance(params.get("k"), bool):
                    err.append(f"{where}: places: k is 1 or 2")
                if "cls" in params and not (isinstance(params["cls"], str) and params["cls"]):
                    err.append(f"{where}: places: cls is a class name")
            if name == "arrived":
                if route:
                    if params:
                        err.append(f"{where}: arrived on a demo-path replay takes no parameter")
                elif not isinstance(s.get("role"), str) or s["role"] not in placed or not (_is_num(params.get("r")) and 0 < params["r"] <= 1):
                    err.append(f"{where}: arrived needs a role with a place ({sorted(placed)}) and a radius "
                               '{"r": metres between 0 and 1}')
            if name in ("anchor_seen", "follow_kept") and (not isinstance(s.get("role"), str) or not isinstance(
                    roles.get(s["role"]), dict) or roles[s["role"]].get("bind") != "demo_grasp"):
                warn.append(f"{where}: {name} judges nothing unless the step's role is a demo_grasp role")

    def walk(items, depth, path):
        for j, s in enumerate(items):
            where = f"step {path}{j + 1}"
            n_steps[0] += 1
            if not isinstance(s, dict):
                err.append(f"{where}: not an object")
            elif "repeat" in s:
                if set(s) != {"repeat", "body"} or not isinstance(s["body"], list) or not s["body"]:
                    err.append(f'{where}: a repeat is {{"repeat", "body": [steps]}}')
                    continue
                if s["repeat"] != "goal_number" and not (_is_int(s["repeat"]) and 1 <= s["repeat"] <= MAX_REPEAT):
                    err.append(f'{where}: repeat is "goal_number" or a whole number 1-{MAX_REPEAT}')
                if depth >= MAX_DEPTH:
                    err.append(f"{where}: repeats nested deeper than {MAX_DEPTH}")
                    continue
                walk(s["body"], depth + 1, f"{path}{j + 1}.")
            elif "replay" in s:
                if s["replay"] != "demo_path" or set(s) - {"replay", "done"}:
                    err.append(f'{where}: a replay is {{"replay": "demo_path"}} with an optional "done"')
                    continue
                checks_of(s, "done", where, True)
            else:
                if set(s) - STEP_KEYS or "do" not in s:
                    err.append(f"{where}: a command step has \"do\" and only the keys {sorted(STEP_KEYS)}")
                    continue
                if not isinstance(s["do"], str) or s["do"] not in labels:
                    err.append(f"{where}: do {s['do']!r} is not a label name")
                    continue
                role = s.get("role")
                if "role" in s and (not isinstance(role, str) or role not in usable):
                    err.append(f"{where}: role {role!r} is not one of {sorted(usable)}")
                for key in ("wait", "terminal"):
                    if key in s and not isinstance(s[key], bool):
                        err.append(f"{where}: {key} can only be true or false")
                if s.get("wait") is True and s.get("terminal") is True:
                    err.append(f"{where}: wait and terminal in one step")
                if "visit" in s and (not isinstance(role, str) or role not in placed or not (_is_num(s["visit"]) and 0 < s["visit"] <= 1)):
                    err.append(f"{where}: visit needs a role with a place ({sorted(placed)}) and a radius in metres "
                               "between 0 and 1")
                opt = option.get(s["do"])
                if opt is not None and opt.get("need_parameter") and "role" not in s:
                    err.append(f"{where}: '{opt['action']}' needs a point, and the step has no role")
                if opt is not None and not opt.get("need_parameter") and "role" in s and "visit" not in s \
                        and not any(c[0] == "arrived" for c in (s.get("done") if isinstance(s.get("done"), list) else [])
                                    if isinstance(c, list) and c):
                    warn.append(f"{where}: '{opt['action']}' takes no point; the role is not used by the command")
                checks_of(s, "pre", where, False)
                checks_of(s, "done", where, False)

    walk(steps, 0, "")
    if n_steps[0] > MAX_STEPS:
        err.append(f"more than {MAX_STEPS} steps written")
    hold = recipe.get("hold", {})
    if not isinstance(hold, dict) or set(hold) - {"verify", "lift"} or not isinstance(hold.get("verify", False), bool) \
            or hold.get("lift", "role") not in ("role", "class"):
        err.append('"hold" is {"verify": true or false, "lift": "role" or "class"}')
    elif hold.get("verify") and "pick" not in labels:
        err.append('"hold" with verify true needs a label named "pick"')
    return err, warn


def blocks_of(answer: str) -> tuple[dict, dict]:
    """({task: recipe}, {task or "?": problem}) of the ```json blocks of an answer (the last block of a task wins)."""
    tables, problems = {}, {}
    for n, block in enumerate(re.findall(r"```json\s*\n(.*?)```", answer or "", re.S)):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError as exc:
            problems[f"block {n + 1}"] = f"not JSON: {exc}"
            continue
        if not isinstance(obj, dict) or set(obj) - {"task", "recipe", "notes"} or obj.get("task") not in TASKS \
                or "recipe" not in obj:
            problems[f"block {n + 1}"] = 'not an object {"task": one of the five tasks, "recipe", "notes"}'
            continue
        tables[obj["task"]] = obj["recipe"]
        problems.pop(obj["task"], None)
    return tables, problems


def judge(answer: str) -> tuple[dict, dict, dict]:
    """(valid {task: recipe}, errors {task: [..]}, warnings {task: [..]}) of an answer; every task is in one of the
    first two."""
    tables, problems = blocks_of(answer)
    info, valid, errors, warnings = task_info(), {}, {}, {}
    for task in TASKS:
        if task not in tables:
            errors[task] = ["no valid block for this task"] + [f"{k}: {v}" for k, v in problems.items()]
            continue
        try:
            err, warn = validate(task, tables[task], info[task]["menu"])
        except Exception as exc:  # a shape validate() did not foresee is a rejected table, never a crash
            err, warn = [f"the table has a wrong shape ({type(exc).__name__}: {exc})"], []
        if err:
            errors[task] = err
        else:
            valid[task] = tables[task]
        if warn:
            warnings[task] = warn
    return valid, errors, warnings


def file_text(recipe: dict, k: int) -> str:
    return FILE.format(model=MODEL, design=DESIGN, k=k, recipe=pprint.pformat(recipe, width=110, sort_dicts=False))


def tables_path(k: int) -> Path:
    return LOG / f"tables_r{k}.json"


def store(k: int, valid: dict, errors: dict, previous: int | None) -> dict:
    """Write round k: a .py file per valid table; a rejected task keeps the previous round's table (round 0: it has
    none and is recorded as invalid). Returns and records {task: {"status", "recipe", "sha256", "errors"}}."""
    round_dir(k).mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    before = json.loads(tables_path(previous).read_text()) if previous is not None else {}
    out = {}
    for task in TASKS:
        path = round_dir(k) / f"{task}.py"
        if task in valid:
            recipe, status = valid[task], "written"
        elif before.get(task, {}).get("recipe") is not None:
            recipe, status = before[task]["recipe"], f"rejected; kept round {previous}"
        else:
            recipe, status = None, "invalid"
        if recipe is None:
            path.unlink(missing_ok=True)
            out[task] = {"status": status, "recipe": None, "sha256": None, "errors": errors.get(task, [])}
            continue
        text = file_text(recipe, k)
        path.write_text(text)
        out[task] = {"status": status, "recipe": recipe, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                     "errors": errors.get(task, [])}
    tables_path(k).write_text(json.dumps(out, indent=1) + "\n")
    return out


def check(k: int) -> tuple[dict, dict]:
    """Round k again, without a call: ({task: problem}, {task: warnings}). A problem is a table that is recorded as
    invalid or rejected, a file that differs from what was stored (edited by hand), or a smoke-run failure."""
    stored, info, bad, warnings = json.loads(tables_path(k).read_text()), task_info(), {}, {}
    for task in TASKS:
        rec, path = stored[task], round_dir(k) / f"{task}.py"
        if rec["recipe"] is None:
            bad[task] = "no valid table: " + "; ".join(rec["errors"])
            continue
        err, warn = validate(task, rec["recipe"], info[task]["menu"])
        if warn:
            warnings[task] = warn
        if err or "kept round" in rec["status"]:
            bad[task] = "; ".join(err or rec["errors"]) + f" ({rec['status']})"
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"] \
                or path.read_text() != file_text(rec["recipe"], k):
            raise SystemExit(f"{path} is not the file this script stored for round {k}: do not edit tables by hand")
    expected = {f"{t}.py" for t in TASKS if stored[t]["recipe"] is not None}
    stray = sorted(p.name for p in round_dir(k).glob("*.py") if p.name not in expected)
    if stray:
        raise SystemExit(f"{round_dir(k)} holds files this script did not store: {stray}")
    failed = smoke(round_dir(k), {t: info[t] for t in TASKS if stored[t]["recipe"] is not None})
    for task, tb in failed.items():
        bad[task] = (bad.get(task, "") + "\nrun on synthetic frames:\n" + tb[-2500:]).strip()
    return bad, warnings


# ---- prompts ----------------------------------------------------------------------------------------------------------

def _squeeze(text: str) -> str:
    """Without whitespace, with one kind of quote and JSON's spelling of true / false / null."""
    text = re.sub(r"\s+", "", text).replace("'", '"')
    return text.replace("True", "true").replace("False", "false").replace("None", "null")


def _pieces(path: Path) -> list[str]:
    """Every part of a file's RECIPE literal (the whole, the step list, each step and its checks, each label, each
    role, hold, need), as squeezed JSON. [] if the file has no RECIPE literal."""
    try:
        node = next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", None) == "RECIPE")
        recipe = ast.literal_eval(node.value)
    except (StopIteration, ValueError, SyntaxError):
        return []
    out = [recipe, recipe.get("steps"), recipe.get("labels"), recipe.get("roles"), recipe.get("hold"), recipe.get("need")]

    def steps(items):
        for st in items or []:
            out.extend([st, st.get("pre"), st.get("done")])
            steps(st.get("body"))
    steps(recipe.get("steps"))
    for key in ("labels", "roles"):
        out += [{k: v} for k, v in (recipe.get(key) or {}).items()] + list((recipe.get(key) or {}).values())
    return sorted({_squeeze(json.dumps(x)) for x in out if x})


def leak_check(text: str) -> None:
    """Stop if `text` holds a line of any existing task program (hand-written step tables, d1, the reference
    programs, earlier designs), or a step of a hand-written table in JSON form. This design's own tables are exempt
    (they are the designer's own answer); the generated wrapper's lines and lines of the library's own source are
    not program content."""
    own = re.compile(rf"{DESIGN}(r\d+)?")
    shared = {line.strip() for line in FILE.splitlines()}
    library = [line for m in (primitives, anchors) for line in inspect.getsource(m).splitlines()]  # text inside one
    #                                              line of the library's own source is the interface, not a program
    squeezed = _squeeze(text)
    interface = _squeeze("\n".join(library) + SKELETON)  # e.g. {"replay":"demo_path"} is in the library's own text
    for path in sorted(EXISTING_PROGRAMS.glob("*/*.py")):
        if own.fullmatch(path.parent.name):
            continue
        for line in path.read_text().splitlines():
            s = line.strip()
            if len(s) >= 24 and s not in shared and not any(s in line for line in library) and not s.startswith(("from ", "import ")) \
                    and s in text:
                raise SystemExit(f"leak: a line of {path.relative_to(ROOT)} is in the prompt: {s[:80]!r}")
        for piece in _pieces(path):  # a hand-written table, piece by piece, in any spacing, quoting or JSON/Python form
            if len(piece) >= 20 and piece not in interface and piece in squeezed:
                raise SystemExit(f"leak: a piece of the table in {path.relative_to(ROOT)} is in the prompt: {piece[:80]}")


def heldout_check(text: str) -> None:
    """Stop if a prompt names a train episode outside 0-9 (the writers below only take 0-1 and 0-9; this is the
    second lock)."""
    for m in re.finditer(r"(?:\bep(?:isode)?|_ep|\btrain(?: episodes?)?)[\s_]?(\d+)\b", text):
        if int(m.group(1)) not in FEEDBACK_EPISODES:
            raise SystemExit(f"held-out lock: the prompt names episode {m.group(1)}")
    m = re.search(r"\b(val|test)(?: episodes?)?[\s_]?(?:ep)?\d+", text)
    if m:
        raise SystemExit(f"held-out lock: the prompt names {m.group(0)!r}")


def prompt_r0(gap: bool = False) -> str:
    line, sample = CFG["line"], CFG["sample"]
    tasks = ("THE TASKS (example goals as the robot receives them, from train episodes, and the menus)\n"
             + "\n".join(map(md.task_text, TASKS)))
    record = ("THE OBJECTS AND CLASSES IN THE RECORD (generated from the source; no episode was read for it)\n"
              + record_doc())
    interface = ("THE STEP-TABLE INTERFACE (generated from the library's source: documentation, signatures, source "
                 "lines)\n" + interface_doc())
    tail = [SKELETON, RULES_OF_CUTTING,
            REQUIREMENTS.replace("{rules}", "\n".join("  - " + r for r in RULES))]
    if line == "instruction":  # goals, menus and the interface; no RoboMME code, no data
        parts = [INSTRUCTION, HOW_IT_RUNS, PERCEPTION[line], tasks, record, interface, *tail]
    else:
        if sample.is_file():
            samples = SAMPLE_HEAD[line] + sample.read_text().rstrip()
        elif gap and DESIGN == "rcp":
            samples = SAMPLE_HEAD[line] + GAP
        else:
            raise SystemExit(f"no {sample}: see ai/plans/opus_recipe.md section 6")
        parts = [INSTRUCTION, HOW_IT_RUNS, PERCEPTION[line], tasks,
                 "HOW ROBOMME WRITES THE GOALS (its source code, src/robomme/robomme_env/utils/task_goal.py)\n"
                 "```python\n" + "\n\n".join(map(md.goal_template, TASKS)) + "\n```",
                 record, interface, samples, *tail]
    text = "\n\n".join(parts)
    leak_check(text)
    heldout_check(text)
    return text


# ---- model calls --------------------------------------------------------------------------------------------------------

def records() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(LOG.glob("*.json")) if not p.name.startswith("tables_")]


def spent() -> float:
    return sum(float((r.get("usage") or {}).get("cost") or 0) for r in records())


def allowed_names() -> set[str]:
    return {f"r{k}{suffix}" for k in range(CFG["rounds"] + 1) for suffix in ("", "_fix")} | {"r0_resend"}


def call(name: str, messages: list[dict]) -> tuple[str, dict]:
    """One designer call, booked under `name` before anything else is done with the answer."""
    from scripts.e4_opus_code import key  # reads OPENROUTER_API_KEY from the repo .env

    LOG.mkdir(parents=True, exist_ok=True)
    for m in messages:  # what the script wrote; the designer's own earlier answer (assistant turns) is exempt
        if m["role"] == "user":
            leak_check(m["content"])
            heldout_check(m["content"])
    if name not in allowed_names():
        raise SystemExit(f"design {DESIGN} has no call named {name} (allowed: {sorted(allowed_names())})")
    if (LOG / f"{name}.json").exists():
        raise SystemExit(f"{LOG / (name + '.json')} exists: this call was already made")
    if (LOG / PENDING).exists():
        raise SystemExit(f"{LOG / PENDING}: an earlier call left no record ({(LOG / PENDING).read_text().strip()}). "
                         "Look its cost up at OpenRouter, then `record-lost USD`.")
    if spent() + RESERVE_USD > BUDGET_USD:
        raise SystemExit(f"budget stop: spent {spent():.2f} of {BUDGET_USD}; a call needs {RESERVE_USD} left")
    body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": SYSTEM}, *messages],
                       "max_tokens": MAX_TOKENS, "reasoning": {"max_tokens": REASONING_TOKENS}}).encode()
    worst = len(body) * 0.5 * USD_PER_TOKEN[0] + MAX_TOKENS * USD_PER_TOKEN[1]  # 0.5 token per character: above 0.447
    if spent() + worst > BUDGET_USD:
        raise SystemExit(f"budget stop: this request could cost {worst:.2f}; spent {spent():.2f} of {BUDGET_USD}")
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, headers={
        "Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    (LOG / PENDING).write_text(f"{name} started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    if data.get("error") or not data.get("choices"):  # an error body (HTTP 200): no record, and the marker stays
        raise SystemExit(f"the provider returned no answer: {str(data.get('error') or data)[:300]}\n{LOG / PENDING} "
                         "stays. Look up what this request cost at OpenRouter, then `record-lost USD` and call again.")
    usage = data.get("usage") or {}
    if not usage.get("cost"):  # never book a call as free
        usage["cost"] = (usage.get("prompt_tokens") or len(body) // 2) * USD_PER_TOKEN[0] \
            + (usage.get("completion_tokens") or MAX_TOKENS) * USD_PER_TOKEN[1]
        usage["cost_estimated"] = True
    choice = (data.get("choices") or [{}])[0]
    usage.update(latency_s=round(time.time() - t0, 1), model_returned=data.get("model"),
                 finish_reason=choice.get("finish_reason"))
    answer = (choice.get("message") or {}).get("content") or ""
    save(name, {"messages": messages, "prompt": messages[-1]["content"], "answer": answer, "usage": usage})
    (LOG / PENDING).unlink()
    return answer, usage


def save(name: str, record: dict) -> None:
    path = LOG / f"{name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    path.write_text(json.dumps({"model": MODEL, "design": DESIGN, "system": SYSTEM, **record}, indent=1) + "\n")


def record_lost(usd: float) -> None:
    """Book a call that left no record, under a name of its own (the round's name stays free for the call)."""
    if not (LOG / PENDING).exists() or not usd >= 0:
        raise SystemExit("record-lost needs a pending call and a cost of 0 or more")
    n = len(list(LOG.glob("lost_*.json"))) + 1
    save(f"lost_{n}", {"lost": (LOG / PENDING).read_text().strip(), "prompt": None, "answer": None,
                       "usage": {"cost": usd, "booked_by_hand": True}})
    (LOG / PENDING).unlink()


def report(usage: dict, stored: dict, warnings: dict) -> None:
    print(json.dumps({**{k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "cost", "finish_reason")},
                      "tables": {t: v["status"] for t, v in stored.items()}}, indent=1))
    for task, v in stored.items():
        for e in v["errors"]:
            print(f"REJECTED {task}: {e}")
    for task, ws in warnings.items():
        for w in ws:
            print(f"warning {task}: {w}")


def blocks_text(k: int) -> str:
    """Round k's loaded tables as the designer's answer (a task without a valid table is left out)."""
    stored = json.loads(tables_path(k).read_text())
    return "\n\n".join("```json\n" + json.dumps({"task": t, "recipe": stored[t]["recipe"]}, indent=1) + "\n```"
                       for t in TASKS if stored[t]["recipe"] is not None)


def r0_prompt_path() -> Path:
    return DIR / f"prompt_r0_{DESIGN}.txt"


def write() -> None:
    """Round 0. If the first answer was cut off at the output cap (finish_reason "length"), the same prompt may be
    sent once more (name r0_resend); its answer then replaces the cut one. No other repeat."""
    name, first = "r0", LOG / "r0.json"
    if first.exists():
        cut_off = (json.loads(first.read_text()).get("usage") or {}).get("finish_reason") == "length"
        if not cut_off or (LOG / "r0_resend.json").exists() or (LOG / "r0_fix.json").exists():
            raise SystemExit(f"round 0 of {DESIGN} exists")
        name, prompt = "r0_resend", json.loads(first.read_text())["prompt"]
        if tables_path(0).exists():
            tables_path(0).rename(LOG / "tables_r0_cut_off.json")
    else:
        if tables_path(0).exists() or (round_dir(0).exists() and any(round_dir(0).glob("*.py"))):
            raise SystemExit(f"round 0 of {DESIGN} exists")
        prompt = prompt_r0()
        DIR.mkdir(parents=True, exist_ok=True)
        r0_prompt_path().write_text(prompt)
    answer, usage = call(name, [{"role": "user", "content": prompt}])
    valid, errors, warnings = judge(answer)
    report(usage, store(0, valid, errors, None), warnings)


def last_answer(k: int) -> dict:
    """The logged call whose answer round k's tables come from (round 0: the resend, if there was one)."""
    name = "r0_resend" if k == 0 and (LOG / "r0_resend.json").exists() else f"r{k}"
    return json.loads((LOG / f"{name}.json").read_text())


def restore(k: int) -> None:
    if tables_path(k).exists():
        raise SystemExit(f"{tables_path(k)} exists: round {k} is stored")
    valid, errors, warnings = judge(last_answer(k)["answer"])
    report({}, store(k, valid, errors, k - 1 if k else None), warnings)


def fix(k: int) -> None:
    bad, warnings = check(k)
    if not bad:
        print("round", k, "has no rejected table and passes the smoke run; no call")
        return
    prompt = FIX.format(problems="\n\n".join(f"--- {t}\n{p}" for t, p in bad.items()))
    raw = last_answer(k)["answer"]
    answer, usage = call(f"r{k}_fix", [{"role": "user", "content": json.loads((LOG / "r0.json").read_text())["prompt"]},
                                       {"role": "assistant", "content": raw}, {"role": "user", "content": prompt}])
    valid, errors, warnings = judge(answer)
    stored = json.loads(tables_path(k).read_text())
    keep = {t: stored[t]["recipe"] for t in TASKS if t not in valid and stored[t]["recipe"] is not None}
    tables_path(k).rename(LOG / f"tables_r{k}_before_fix.json")
    out = store(k, {**keep, **valid}, errors, None)
    for t in keep:  # a table the fix answer broke or left out: the stored one stays, and says so
        out[t]["status"] = stored[t]["status"] if t not in errors else stored[t]["status"] + "; fix answer rejected"
        out[t]["errors"] = stored[t]["errors"]
    tables_path(k).write_text(json.dumps(out, indent=1) + "\n")
    report(usage, out, warnings)


# ---- sample episodes for the perceived line -----------------------------------------------------------------------------

def train_rows(run_dir: Path, arm_name: str, episodes, bridge: str | None) -> dict[str, list[dict]]:
    """The rows of an arm, refused unless every one is a train episode of `episodes` (and on `bridge`, if given)."""
    by_task = md.rows(run_dir, arm_name)
    for task, task_rows in by_task.items():
        for r in task_rows:
            if r.get("split") != "train" or int(r["episode"]) not in episodes:
                raise SystemExit(f"{task} ep{r['episode']} ({r.get('split')}): only train episodes "
                                 f"{episodes[0]}-{episodes[-1]} may reach a prompt")
            if bridge and (r.get("observation") or {}).get("bridge") != bridge:
                raise SystemExit(f"{task} ep{r['episode']}: bridge {(r.get('observation') or {}).get('bridge')}, "
                                 f"this design needs {bridge}")
    return by_task


def direct_only(row: dict, programs) -> list[str]:
    """What is wrong with a row as a run of `programs` executed directly with no model call: [] when nothing."""
    from arbiter_kb.memmod.module import fingerprint

    policy, out = row.get("policy") or {}, []
    if set(policy.get("statuses") or {}) - {"direct", "no_next"}:
        out.append(f"decision statuses {sorted(policy.get('statuses') or {})}: a model was asked")
    if any((policy.get("usage") or {}).get(k) for k in ("input_tokens", "output_tokens")):
        out.append("model tokens were used")
    if policy.get("memory_module_sha256") != fingerprint(programs, row["task"], "bsg"):
        out.append("the code or the table file that ran is not the one in this checkout")
    return out


def verify(run_dir: Path, arm_name: str, bridge: str) -> None:
    """Evaluation rows of the frozen tables: every row on `bridge`, executed directly, no model call, and the module
    fingerprint equal to this checkout's. Prints the problems; exits 1 if there is one. An arm of a mode that runs
    this design's tables (module.MODES, e.g. mem3dxrcig_m) is checked against that mode's fingerprint."""
    from arbiter_kb.memmod.module import MODES

    mode = re.fullmatch(r"mem3[sn]?d?x([a-z0-9]+)_m", arm_name)
    mode = mode.group(1) if mode else None
    programs = mode if mode in MODES and MODES[mode][0] == DESIGN else PROGRAMS / DESIGN
    n, bad = 0, []
    for task, task_rows in md.rows(run_dir, arm_name).items():
        for r in task_rows:
            n += 1
            problems = direct_only(r, programs)
            if (r.get("observation") or {}).get("bridge") != bridge:
                problems.append(f"bridge {(r.get('observation') or {}).get('bridge')}")
            bad += [f"{task} {r.get('split')} ep{r['episode']}: {p}" for p in problems]
    print(f"{n} rows of {arm_name}; {len(bad)} problems" + "".join("\n  " + b for b in bad[:40]))
    if bad or not n:
        raise SystemExit(1)


def dossier(run_dir: Path, dumps: Path) -> None:
    """As memmod_design.dossier (the same text per episode), from HODOR-perceived rows, to this design's sample file."""
    if DESIGN != "rcp":
        raise SystemExit("only rcp builds a sample file (rcx uses d1's, rci has none)")
    by_task, parts = train_rows(run_dir, md.LEDGER_ARM, SAMPLE_EPISODES, CFG["bridge"]), []
    for task in TASKS:
        task_rows = by_task[task]
        if len(task_rows) != len(SAMPLE_EPISODES) or not all((r.get("perception") or {}).get("vocab") for r in task_rows):
            raise SystemExit(f"{task}: need {md.LEDGER_ARM} rows of train 0-1 recorded with HODOR perception")
        parts.append(f"===== {task}")
        for row in task_rows:
            memory = rp.make(task, programs="ledger")
            rp.replay(md.dump_of(dumps, task, int(row["episode"])), memory)
            calls = md.calls_of(row)
            lines = md.header(row) + [md.record_text(memory, md.DOSSIER_TRACE_CHARS, md.DOSSIER_EVENTS),
                                      "  mem.commands():"]
            lines += [f"    #{c.index} {c.label} ({c.action[:80]}) point={c.point} obj={c.obj} -> {c.result}, "
                      f"{c.n_frames} frames" + (f" {sorted(c.flags)}" if c.flags else "")
                      for c in memory.mem.commands()[:30]]
            if calls and calls[0].get("segment"):
                j = min(1, len(calls) - 1)
                lines.append(f"  the controller's observation text at its {('first', 'second')[j]} decision (start):"
                             "\n    " + md.one_line(calls[j].get("segment"), 700))
            parts.append("\n".join(lines))
    DIR.mkdir(parents=True, exist_ok=True)
    CFG["sample"].write_text("\n\n".join(parts) + "\n")
    print(f"{CFG['sample']}: {len(CFG['sample'].read_text())} characters")


# ---- feedback from train rows -------------------------------------------------------------------------------------------

def episode_log(row: dict) -> str:
    policy = row.get("policy") or {}
    calls, seen, events = md.calls_of(row), set(), []
    for e in policy.get("memory_events") or []:  # a decision renders its text more than once: one line per kind
        if (e.get("decision"), e.get("kind")) not in seen:
            seen.add((e.get("decision"), e.get("kind")))
            events.append(f"decision {e.get('decision')}: {e.get('kind')} "
                          + md.one_line(md.rounded({k: v for k, v in e.items() if k not in ('t', 'decision', 'kind')}), 120))
    events = events[:40]
    lines = md.header(row) + [f"  ended by: {row.get('outcome')}",
                              "  events the interpreter logged: " + ("; ".join(events) or "none")]
    body = []
    for d, c in zip(row.get("decisions") or [], calls):
        body.append(f"[decision {d.get('index')}] t={d.get('t_from')}..{d.get('t_to')}  MEMORY (end):")
        body.extend("    " + s for s in md.tail(c.get("memory_before") or "", MEMORY_CHARS).splitlines())
        body.append(f"  command: {c.get('command')}  result: {d.get('result')} {d.get('error') or ''}".rstrip())
    errors = policy.get("memory_errors") or []
    tb = ("\n  interpreter exceptions (first):\n" + errors[0]["traceback"]) if errors else ""
    return "\n".join(lines) + "\n" + md.cut("\n".join(body), EPISODE_CHARS) + tb


def raw_trace(dumps: Path, task: str, row: dict, k: int) -> str:
    memory = rp.make(task, programs=str(round_dir(k)))
    dump = md.dump_of(dumps, task, int(row["episode"]))
    meta = dump.get("meta")
    if getattr(meta, "split", None) != "train" or int(getattr(meta, "episode", -1)) != int(row["episode"]) \
            or getattr(meta, "task_goal", None) != row.get("goal"):
        raise SystemExit(f"{task} ep{row['episode']}: the dump in {dumps} is not this row's episode")
    rp.replay(dump, memory)
    issues = [f"t={r['t']} {r['where']} {r['flag']}" for r in memory.mem.issues()]
    parts = ["  DATA-QUALITY FLAGS: " + ("; ".join(issues[:40]) or "none")]
    cmds = memory.mem.commands()
    t0 = cmds[-4].t if len(cmds) >= 4 else None
    if memory.mem.frames("demo"):
        parts.append(md.cut(rp.trace(memory, "ee", "demo", every=8), TRACE_CHARS // 2))
    parts.append("  the last commands:\n" + md.cut(rp.trace(memory, "ee", "exec", every=5, t0=t0), TRACE_CHARS // 2))
    return "\n".join(parts)


def feedback(run_dir: Path, k: int, dumps: Path) -> tuple[str, dict]:
    by_task, parts, counts = train_rows(run_dir, arm(k), FEEDBACK_EPISODES, CFG["bridge"]), [], {}
    stored = json.loads(tables_path(k).read_text())
    _, warnings = check(k)
    for task_rows in by_task.values():
        for r in task_rows:
            problems = direct_only(r, round_dir(k))
            if problems:
                raise SystemExit(f"{r['task']} ep{r['episode']}: " + "; ".join(problems))
    for task in TASKS:
        task_rows = by_task[task]
        if stored[task]["recipe"] is None:
            counts[task] = [0, len(FEEDBACK_EPISODES)]
            parts.append(f"===== {task}: no table was loaded, so 0 of {len(FEEDBACK_EPISODES)} succeeded. The "
                         "loader's reasons:\n" + "\n".join("  " + e for e in stored[task]["errors"]))
            continue
        if not task_rows:
            raise SystemExit(f"no {arm(k)} rows for {task}")
        failed = [r for r in task_rows if not r.get("success")]
        counts[task] = [len(task_rows) - len(failed), len(task_rows)]
        text = (f"===== {task}: {counts[task][0]} of {counts[task][1]} succeeded\n"
                + "\n".join(f"  ep{r['episode']} ({'success' if r.get('success') else 'failed'}): {r.get('goal')}"
                            for r in task_rows))
        if "kept round" in stored[task]["status"]:
            text += "\nThe table you gave for this round was rejected; the earlier one ran. The loader's reasons:\n" \
                + "\n".join("  " + e for e in stored[task]["errors"])
        if warnings.get(task):
            text += "\nLOADER WARNINGS:\n" + "\n".join("  " + w for w in warnings[task])
        if failed:
            text += ("\nLOGS OF FAILED EPISODES (how it ended; the events the interpreter logged; each decision: the "
                     "end of the interpreter's MEMORY text with its NEXT line, the command and its result). For the "
                     f"first {TRACED}, the record's data-quality flags and the raw trace of the hand follow the log.\n"
                     + "\n\n".join(episode_log(r) + ("\n" + raw_trace(dumps, task, r, k) if i < TRACED else "")
                                   for i, r in enumerate(failed[:MAX_FAILED])))
        parts.append(text)
    return "\n\n".join(parts), counts


def revise(run_dir: Path, k: int, dumps: Path) -> None:
    if k + 1 > CFG["rounds"]:
        raise SystemExit(f"design {DESIGN} has {CFG['rounds']} revision rounds")
    text, counts = feedback(run_dir, k, dumps)
    prompt = REVISE.format(n=max(c[1] for c in counts.values()), feedback=text)
    answer, usage = call(f"r{k + 1}", [{"role": "user", "content": json.loads((LOG / "r0.json").read_text())["prompt"]},
                                        {"role": "assistant", "content": blocks_text(k)},
                                        {"role": "user", "content": prompt}])
    (LOG / f"train_counts_r{k}.json").write_text(json.dumps(counts) + "\n")
    valid, errors, warnings = judge(answer)
    report(usage, store(k + 1, valid, errors, k), warnings)


def select(run_dir: Path | None, k_max: int) -> None:
    """Freeze the round with the most train successes over the five tasks (ties -> the earlier round), as d1. A task
    without a loaded table counts 0 of 10. rci has one round and no train run: round 0 is frozen."""
    curve, final = {}, PROGRAMS / DESIGN
    if final.exists() and any(final.glob("*.py")):
        raise SystemExit(f"{final} exists: the selection was already made")
    if CFG["rounds"] == 0:
        best = 0
    else:
        for k in range(k_max + 1):
            by_task = train_rows(run_dir, arm(k), FEEDBACK_EPISODES, CFG["bridge"])
            stored = json.loads(tables_path(k).read_text())
            curve[arm(k)] = {}
            for t in TASKS:
                if stored[t]["recipe"] is None:
                    curve[arm(k)][t] = [0, len(FEEDBACK_EPISODES)]
                elif len(by_task[t]) != len(FEEDBACK_EPISODES):
                    raise SystemExit(f"{arm(k)} {t}: {len(by_task[t])} rows, need {len(FEEDBACK_EPISODES)}")
                else:
                    curve[arm(k)][t] = [sum(bool(r.get("success")) for r in by_task[t]), len(by_task[t])]
            curve[arm(k)]["total"] = [sum(v[0] for v in curve[arm(k)].values()),
                                      sum(v[1] for v in curve[arm(k)].values())]
        best = max(range(k_max + 1), key=lambda k: (curve[arm(k)]["total"][0], -k))
        curve["best_round_per_task (not used)"] = {
            t: max(range(k_max + 1), key=lambda k: (curve[arm(k)][t][0], -k)) for t in TASKS}
    bad, _ = check(best)
    curve["selected_round"], curve["tasks_without_a_table"] = best, sorted(
        t for t, v in json.loads(tables_path(best).read_text()).items() if v["recipe"] is None)
    final.mkdir(parents=True, exist_ok=True)
    for task in TASKS:  # check(best) has verified these files; nothing else is copied
        if json.loads(tables_path(best).read_text())[task]["recipe"] is not None:
            shutil.copy(round_dir(best) / f"{task}.py", final / f"{task}.py")
    (DIR / f"train_curve_{DESIGN}.json").write_text(json.dumps(curve, indent=1) + "\n")
    print(json.dumps(curve, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prompt":
        print(prompt_r0(gap="--gap" in sys.argv))
    elif cmd == "dossier":
        dossier(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "validate":
        ok, bad_, warn_ = judge(Path(sys.argv[2]).read_text())
        print(json.dumps({"valid": sorted(ok), "rejected": bad_, "warnings": warn_}, indent=1))
    elif cmd == "write":
        write()
    elif cmd == "check":
        bad_, warn_ = check(int(sys.argv[2]))
        print("CHECK PASS" if not bad_ else "CHECK FAIL\n" + "\n".join(f"--- {t}\n{p}" for t, p in bad_.items()))
        for t_, ws_ in warn_.items():
            print("\n".join(f"warning {t_}: {w}" for w in ws_))
    elif cmd == "fix":
        fix(int(sys.argv[2]))
    elif cmd == "revise":
        revise(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "select":
        select(None if sys.argv[2] == "-" else Path(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "spend":
        print(json.dumps({"design": DESIGN, "spent_usd": round(spent(), 4), "cap_usd": BUDGET_USD,
                          "reserve_usd": RESERVE_USD, "calls": sorted(p.stem for p in LOG.glob("r*.json")),
                          "pending": (LOG / PENDING).exists()}))
    elif cmd == "restore":
        restore(int(sys.argv[2]))
    elif cmd == "verify":
        verify(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif cmd == "record-lost":
        record_lost(float(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
