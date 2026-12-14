"""E4 opus_code_m: Claude Opus 5.5 writes a memory module ONCE, from the task goals, menus and the memory interface
only. It sees no bsg2 code, no episode logs, no failures and no success rates.

  write              one model call -> arbiter_kb/opus_code_memory.py; prompt and answer in experiments/e4_opus_code/log
  smoke              run the module on synthetic FrameObs (no real episodes); prints the traceback if it crashes
  fix N              send ONLY the smoke traceback back (retry N = 1 or 2) and replace the module

The OpenRouter key is read from the repo .env inside this process and never printed or written.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = "anthropic/claude-opus-5.5"
MODULE = ROOT / "arbiter_kb/opus_code_memory.py"
LOG = ROOT / "experiments/e4_opus_code/log"
TASK_INFO = ROOT / "experiments/e4_opus_code/task_info.json"  # goals (train examples) and menus per task
PRICE_IN, PRICE_OUT = 4.0, 20.0  # USD per million tokens (OpenRouter, 2026-12-09)

SYSTEM = "You are an expert robotics software engineer. Answer with one Python module in a single ```python block."
PROMPT = """Write the memory module of a robot controller for five table-top tasks of the RoboMME benchmark.

HOW THE CONTROLLER WORKS
A language model controls a robot arm through a menu of high-level commands. At each decision it sees: the task goal;
the observation text since its previous decision (each visible object by kind with its pixel position [y, x] in a
256 x 256 front image, the gripper's pixel position, height and finger opening, each with a timestep t); the menu;
and, at the first decision only, the demonstration video's observation text if the task has one. It never sees
earlier steps again. It also sees a MEMORY text, which your module writes. Your module is the controller's only
memory: it must give the controller what it needs to choose the next command correctly. The controller answers
with {{"choice": "<label>", "point": [y, x] or null}}; a point is a pixel in the front image (row y, column x), needed
by commands that act on an object. An episode allows at most 50 decisions.

THE TASKS (example goals as the controller receives them; numbers, colours and objects vary between episodes)
{tasks}

THE INPUT YOUR MODULE RECEIVES (Python dataclasses; units: metres, world frame +x forward, +y left, +z up, table at
z = 0; the front camera looks at the table from the robot's front)
```python
@dataclass
class ObjObs:
    id: str              # track id, stable over the episode, e.g. "bin_0", "cube_green", "cube_1", "target_0", "button"
    cls: str             # "container" | "cube" | "target" | other kinds such as "button", "waypoint", "highlighted target"
    visible: bool
    xyz: np.ndarray | None   # world metres; None if not visible (for example a cube hidden under a container)
    uv: np.ndarray | None    # front-image pixel (u = column, v = row); None if not visible
    track_q: float

@dataclass
class FrameObs:
    t: int
    objects: dict[str, ObjObs]   # by track id
    ee_xyz: np.ndarray           # gripper (end-effector) position, world metres
    gripper_width: float         # metres, sum of the finger openings (about 0.08 open, near 0 closed or holding)
    is_video: bool               # True for frames of the demonstration video, False during execution

@dataclass
class EpisodeMeta:
    source: str; episode: int; split: str
    task_goal: str                          # the goal text
    objects: list[tuple[str, str, dict]]    # (track id, cls, attributes such as {{"color": "green"}})
    K: None; E: None
```
Track ids are assigned by geometric continuity, not by the simulator, so a track can occasionally follow the wrong
object after objects pass close to each other. Note uv is (column, row), while the controller's points are [row, col].

BUILDING BLOCKS YOU MAY IMPORT AND RUN (package arbiter_kb, already installed; signatures and documentation only)
```python
from arbiter_kb.params import Params          # all tunable parameters; your __init__ receives a loaded, frozen Params
from arbiter_kb.common_observation import CORE_CLASSES   # {{"container", "cube", "target"}}: the classes the KB reasons about
from arbiter_kb.systems.arbiter_kb import ArbiterKBSystem
from arbiter_kb.detectors import Detectors

class ArbiterKBSystem:
    '''ArbiterKB: a belief scene graph kept by rules. Per frame, in fixed order: observe -> detect (evidence) ->
    rules (cover, swap, reveal, grasp, place) -> log. Every change is logged with its support.'''
    def __init__(self, params: Params | None = None): ...
    def reset(self, meta: EpisodeMeta, counter: dict | None = None) -> None: ...   # pass counter=None
    def step(self, frame: FrameObs) -> None: ...          # call once per frame, in order
    def believe_inside(self, cube: str) -> Distribution: ...  # which container hides `cube`
    def pose(self, oid: str): ...                         # last believed world xyz of an object (np.ndarray [3] or None)
    kb: KB                                                # the scene graph, read-only for you

class KB:
    objects: dict[str, ObjectFrame]   # ObjectFrame: id, cls, attributes, pose.value (xyz or None),
                                      #   visibility.value ("visible" | "hidden" | "held" | "occluded_by_arm" |
                                      #   "out_of_view" | "unknown"), t_last_seen
    evidence: list[Evidence]          # Evidence(id, t, kind, args, data); kinds: appear, disappear, move_start,
                                      #   move_stop, near_pass, grip_close, grip_open, and robot actions pick_up,
                                      #   release, press, hold_above (data may carry xyz, side)
    events: list[Event]               # Event(id, t, type, args, conf, support, source); types: cover, swap, reveal,
                                      #   grasp, place (args are object ids)
    def inside(self, cube: str) -> Distribution | None: ...
    def count(self, event_type: str, obj: str) -> int: ...   # events of a type that involve obj (conf >= 0.5)

class Distribution:
    '''Mutually exclusive hypotheses over container ids; None means 'unknown / elsewhere'.'''
    probs: dict[str | None, float]; t: int
    def argmax(self) -> tuple[str | None, float]: ...

class Detectors:
    '''Change detectors: frames -> evidence (appear, disappear, move_start, move_stop, near_pass, grip_close,
    grip_open, and the robot's own actions pick_up, release, press, hold_above). Task-agnostic and causal.'''
    def __init__(self, p: DetectParams): ...              # Detectors(params.detect)
    def step(self, frame: FrameObs) -> list[AddEvidence]: ...  # AddEvidence(t, kind, args, data)
```
Usage note: build the KB in reset() with ArbiterKBSystem(params) and .reset(meta restricted to CORE_CLASSES objects,
counter=None), then .step(frame) for every frame (frame objects restricted to CORE_CLASSES), and read kb.events,
kb.evidence and believe_inside() when you write text(). A separate Detectors instance per phase (demonstration /
execution) gives the robot's own action evidence. You may use these blocks, change how you use them, or not use them.

THE INTERFACE (the harness calls these methods in this order)
```python
class OpusMemory:
    def __init__(self, params: Params, task: str): ...  # task is one of the five names above
    def reset(self, meta: EpisodeMeta) -> None: ...   # once per episode, before any frame
    def feed(self, frames: list[FrameObs]) -> None: ...  # all new frames: first the demonstration frames and the
                                                     # first execution frame, then after each command the frames
                                                     # recorded while it executed
    def set_menu(self, menu: list[dict]) -> None: ...  # before each decision; items {{"label", "action", "need_parameter"}}
    def note_segment(self, segment: str) -> None: ...  # before each decision: the observation text the controller sees
    def text(self) -> str: ...                     # before each decision: the MEMORY text shown to the controller
    def chose(self, command: dict | None, menu: list[dict]) -> None: ...  # the controller's command, e.g.
                                                     # {{"choice": "a", "point": [94, 152]}}, or None if unparseable
    def executed(self, result: str, status: str) -> None: ...  # after execution, e.g. result "executed",
                                                     # status "ongoing" (or an error text)
```

REQUIREMENTS
- One module: Python 3.11 standard library, numpy and the arbiter_kb building blocks above. Define the class
  OpusMemory exactly as above.
- Deterministic; never raise (a crash ends the episode); fast (thousands of frames per episode).
- text() returns a compact view, at most about 60 lines, specific to the task, with what the controller needs for its
  next choice and its point.

Answer with the complete module in one ```python block."""


def key() -> str:
    for line in _env_lines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("OPENROUTER_API_KEY not found")


def _env_lines() -> list[str]:
    for parent in [ROOT, *ROOT.parents]:
        if (parent / ".env").is_file():
            return (parent / ".env").read_text().splitlines()
    return []


def call(messages: list[dict]) -> tuple[str, dict]:
    body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": SYSTEM}, *messages],
                       "max_tokens": 48000, "reasoning": {"max_tokens": 16000}}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, headers={
        "Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.loads(r.read())
    usage = data.get("usage") or {}
    usage["latency_s"] = round(time.time() - t0, 1)
    usage["cost_usd_est"] = ((usage.get("prompt_tokens") or 0) * PRICE_IN
                             + (usage.get("completion_tokens") or 0) * PRICE_OUT) / 1e6
    usage["model_returned"] = data.get("model")
    return data["choices"][0]["message"]["content"], usage


def code_of(answer: str) -> str:
    m = re.findall(r"```python\n(.*?)```", answer, re.S)
    return max(m, key=len) if m else answer


def tasks_text() -> str:
    info = json.loads(TASK_INFO.read_text())
    out = []
    for task, v in info.items():
        out.append(f"{task}\n  goals: " + "\n         ".join(v["goals"][:3])
                   + "\n  menu: " + "; ".join(f"{m['label']}. {m['action']}"
                                              + (" [needs a point]" if m["need_parameter"] else "") for m in v["menu"]))
    return "\n".join(out)


def write() -> None:
    prompt = PROMPT.format(tasks=tasks_text())
    answer, usage = call([{"role": "user", "content": prompt}])
    LOG.mkdir(parents=True, exist_ok=True)
    if (LOG / "write.json").exists():  # keep every earlier version
        k = len(list(LOG.glob("write_v*.json"))) + 1
        (LOG / "write.json").rename(LOG / f"write_v{k}.json")
    (LOG / "write.json").write_text(json.dumps({"model": MODEL, "system": SYSTEM, "prompt": prompt,
                                               "answer": answer, "usage": usage}, indent=1) + "\n")
    MODULE.write_text(code_of(answer))
    print(json.dumps(usage))


def smoke() -> str | None:
    """Synthetic frames only: every task, a fake demo + execution, every interface method. Returns a traceback."""
    from arbiter_kb.types import EpisodeMeta, FrameObs, ObjObs
    import importlib

    try:
        mod = importlib.import_module("arbiter_kb.opus_code_memory")
        importlib.reload(mod)
        info = json.loads(TASK_INFO.read_text())
        rng = np.random.default_rng(0)
        for task, v in info.items():
            objs = [("cube_red", "cube", {"color": "red"}), ("cube_blue", "cube", {"color": "blue"}),
                    ("bin_0", "container", {}), ("bin_1", "container", {}), ("target_0", "target", {}),
                    ("target_1", "target", {}), ("button", "button", {}), ("waypoint_0", "waypoint", {})]
            from arbiter_kb.params import Params
            m = mod.OpusMemory(Params.load(ROOT / "params.json"), task)
            m.reset(EpisodeMeta("robomme_common", 0, "train", v["goals"][0], objs, None, None))

            def frames(t0, n, video):
                out = []
                for t in range(t0, t0 + n):
                    o = {}
                    for i, (oid, cls, _) in enumerate(objs):
                        vis = not (oid.startswith("cube") and 20 < t < 40)
                        xyz = np.array([0.1 * i - 0.3, 0.05 * np.sin(t / 7 + i), 0.02]) if vis else None
                        uv = np.array([128 + 10 * i, 100 + (t % 30)], float) if vis else None
                        o[oid] = ObjObs(oid, cls, vis, xyz, uv, 1.0)
                    out.append(FrameObs(t, o, np.array([0.0, 0.01 * (t % 10), 0.1 + 0.05 * np.cos(t)]),
                                        0.08 if t % 20 < 10 else 0.0, video))
                return out

            m.feed(frames(0, 60, True) + frames(60, 1, False))
            t = 61
            for i in range(8):
                m.set_menu(v["menu"])
                m.note_segment(f"t={t}\n  gripper at [60, 120]  height 0.150  fingers 100% open\n  cube at [94, 152]")
                text = m.text()
                assert isinstance(text, str), "text() must return str"
                label = v["menu"][i % len(v["menu"])]["label"]
                m.chose({"choice": label, "point": [int(rng.integers(0, 256)), 120]} if i % 3 else
                        ({"choice": label, "point": None} if i % 5 else None), v["menu"])
                m.executed("executed" if i % 4 else "failed: no object at point", "ongoing")
                m.feed(frames(t, 15, False) if i % 2 else [])
                t += 15
            print(f"--- {task} (synthetic) text():\n{m.text()[:1500]}\n")
        return None
    except Exception:
        return traceback.format_exc()


def fix(n: int) -> None:
    tb = smoke()
    if tb is None:
        print("smoke passes; nothing to fix")
        return
    first = json.loads((LOG / "write.json").read_text())
    history = [{"role": "user", "content": first["prompt"]}, {"role": "assistant", "content": first["answer"]}]
    for k in range(1, n):
        prev = json.loads((LOG / f"fix{k}.json").read_text())
        history += [{"role": "user", "content": prev["prompt"]}, {"role": "assistant", "content": prev["answer"]}]
    prompt = ("The module crashed in a smoke test on synthetic input. Traceback:\n\n" + tb
              + "\nAnswer with the complete corrected module in one ```python block.")
    answer, usage = call(history + [{"role": "user", "content": prompt}])
    (LOG / f"fix{n}.json").write_text(json.dumps({"traceback": tb, "prompt": prompt, "answer": answer,
                                                  "usage": usage}, indent=1) + "\n")
    MODULE.write_text(code_of(answer))
    print(json.dumps(usage))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "write":
        write()
    elif cmd == "smoke":
        tb = smoke()
        print("SMOKE PASS" if tb is None else "SMOKE FAIL\n" + tb)
    elif cmd == "fix":
        fix(int(sys.argv[2]))
