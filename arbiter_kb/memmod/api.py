"""L3: what a task program may use, what it returns, and how that reaches the action model.

A task program is one file with one function:

    def view(mem: Memory) -> TaskView

It reads the episode through `mem` (world coordinates and probabilities included) and returns a few state lines, the
next command, a confidence and a short reason. The renderer turns that into the MEMORY text. The action model never
sees world coordinates or distributions: the only position in the text is the pixel point of the next command.

The renderer adds two guards that no task program has to write:
  stall           the latest `stall_n` commands had the same label and made no progress -> a STALLED line that
                  lists the other options; if the view still chooses the stalled label, NEXT switches to its first
                  alternative with another label, or to "cannot tell";
  low confidence  the view's confidence is below `tau` -> an UNCERTAIN line with the alternatives it listed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .beliefs import Answer
from .facts import Event, Facts, Lift, Path
from .timeline import DEMO, EXEC, CommandRec, FrameRec, Timeline  # noqa: F401

ACTION_CHARS = 80  # menu action text shown in the MEMORY text (RouteStick options differ only at the end)
NUMBERS = {"once": 1, "one": 1, "again": 1, "twice": 2, "two": 2, "thrice": 3, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10}


@dataclass
class TaskView:
    state: list  # a few short lines for the action model (no world coordinates)
    choice: str | None = None  # menu label of the next command; None: the program cannot tell
    point: list | None = None  # [y, x] pixel for commands that need one
    confidence: float = 1.0  # 0..1 that `choice` (with `point`) is right
    why: str = ""  # one short clause shown before the choice
    alternatives: list = field(default_factory=list)  # [(choice, point, confidence)], best first, for the guard


class Memory:
    """The query API. Phases are "demo" (the demonstration video) and "exec" (the robot acting)."""

    def __init__(self, task: str, timeline: Timeline, facts: Facts, provider):
        self.task, self._tl, self._facts, self._provider = task, timeline, facts, provider
        self.cache: dict = {}  # free for the task program; cleared at reset

    # ---- raw record ----------------------------------------------------------------------------------------------
    def goal(self) -> str:
        """The task goal text."""
        return self._tl.goal

    def menu(self) -> list:
        """The current menu: [{"label", "action", "need_parameter"}]."""
        return list(self._tl.menu)

    def label(self, *words: str) -> str | None:
        """The label of the FIRST menu option whose action text contains every word (case-insensitive), or None.
        Several options can share words (e.g. "left" and "clockwise"): give enough words, or use labels()."""
        found = self.labels(*words)
        return found[0] if found else None

    def labels(self, *words: str) -> list[str]:
        """The labels of all menu options whose action text contains every word (case-insensitive), in menu order."""
        return [str(o.get("label")) for o in self._tl.menu
                if all(w.lower() in str(o.get("action", "")).lower() for w in words)]

    def now(self) -> int:
        """The time of the latest frame (-1 before any frame)."""
        return -1 if self._tl.now is None else self._tl.now.t

    def exec_start(self) -> int | None:
        """The time of the first execution frame (None while only demonstration frames exist). Frames before it are
        the demonstration video; a task without a video starts in the execution phase."""
        return next((f.t for f in self._tl.frames if f.phase == EXEC), None)

    def frames(self, phase: str | None = None) -> list[FrameRec]:
        """Every recorded frame of a phase, oldest first: .t, .phase, .obs (FrameObs), .flags."""
        return self._tl.phase_frames(phase)

    def commands(self, ok_only: bool = False) -> list[CommandRec]:
        """Commands so far, oldest first: .label, .action, .point, .obj (object at the point), .result ("executed",
        "no_op", "api_error", "planner_error" or "harness_error"), .ok (result == "executed": the simulator ran it,
        which does not mean it achieved anything), .n_frames (frames recorded while it ran), .flags."""
        return [c for c in self._tl.commands if c.result is not None and (c.ok or not ok_only)]

    def frames_of(self, command: CommandRec) -> list[FrameRec]:
        """The frames recorded while a command ran (empty if the clock did not advance)."""
        if command.first_frame is None:
            return []
        return self._tl.frames[command.first_frame:command.first_frame + command.n_frames]

    def issues(self) -> list[dict]:
        """Data-quality flags of the record (jumps, track jumps, low track quality, commands without progress)."""
        return self._tl.issues()

    # ---- goal text helpers ---------------------------------------------------------------------------------------
    def goal_number(self, default: int = 1) -> int:
        """The repeat count the goal states ("three times", "twice", "again"), else `default`."""
        g = self._tl.goal.lower()
        m = re.search(r"(\d+)\s*times", g) or re.search(r"\b(" + "|".join(NUMBERS) + r")\s+times?\b", g)
        if m:
            return int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1)]
        return next((n for w, n in NUMBERS.items() if w in ("twice", "thrice", "once", "again")
                     and re.search(rf"\b{w}\b", g)), default)

    def goal_ordinal(self, default: int = 1) -> int:
        """The ordinal the goal states ("for the fourth time"), else `default`."""
        m = re.search(r"\b(" + "|".join(ORDINALS) + r")\b", self._tl.goal.lower())
        return ORDINALS[m.group(1)] if m else default

    def goal_colors(self) -> list[str]:
        """Colour words in the goal, in order of mention (repeats kept)."""
        return re.findall(r"\b(red|green|blue|yellow|purple|orange|black|white)\b", self._tl.goal.lower())

    # ---- objects -------------------------------------------------------------------------------------------------
    def inventory(self) -> list[dict]:
        """What the record holds about every object, one dict each: {"id", "cls", "color" (or None), "demo_frames",
        "exec_frames" (frames in which it was visible), "first_t", "last_t", "last_phase", "visible" (now),
        "moved_m" (xy extent of all its sightings, metres), "jumps", "low_q" (flag counts)}. Start here to see
        which ids, classes and colours an episode really has."""
        out = []
        for oid, cls in self._tl.classes.items():
            first, last = self._tl.first_seen.get(oid), self._tl.last_seen.get(oid)
            pts = self._facts.path(oid, None, clean=False).pts
            out.append({
                "id": oid, "cls": cls, "color": self._tl.attrs.get(oid, {}).get("color"),
                "demo_frames": self._tl.n_seen[DEMO].get(oid, 0), "exec_frames": self._tl.n_seen[EXEC].get(oid, 0),
                "first_t": None if first is None else first.t, "last_t": None if last is None else last.t,
                "last_phase": None if last is None else last.phase, "visible": self.visible(oid),
                "moved_m": 0.0 if len(pts) < 2 else round(float(np.linalg.norm(np.ptp(pts[:, :2], axis=0))), 3),
                "jumps": sum(f"obj_jump:{oid}" in f.flags for f in self._tl.frames),
                "low_q": sum(f"low_q:{oid}" in f.flags for f in self._tl.frames)})
        return out

    def objects(self, cls: str | None = None, color: str | None = None) -> list[str]:
        """Object ids, optionally of one class ("cube", "container", "target", "button", ...) or colour."""
        return [oid for oid, c in self._tl.classes.items() if (cls is None or c == cls)
                and (color is None or self._tl.attrs.get(oid, {}).get("color") == color or color in oid.lower())]

    def cls(self, obj: str) -> str | None:
        """The class of an object id."""
        return self._tl.classes.get(obj)

    def visible(self, obj: str) -> bool:
        """Visible in the latest frame."""
        o = self._tl.now.obs.objects.get(obj) if self._tl.now is not None else None
        return bool(o is not None and o.visible)

    def xyz(self, obj: str) -> np.ndarray | None:
        """Last observed world position (metres), or None if never seen."""
        rec = self._tl.last_seen.get(obj)
        return None if rec is None else np.asarray(rec.obs.objects[obj].xyz, float)

    def pixel(self, obj: str, phase: str | None = None) -> list | None:
        """Last observed pixel as [y, x] (the controller's point format), or None if never seen. phase=None: the
        latest sighting in any phase, so early in the execution phase it can be a demonstration position (check
        seen(obj)["phase"] / ["age"]); phase="exec" or "demo": the latest sighting in that phase only, None if the
        object was not seen in it."""
        rec = self._tl.last_seen.get(obj) if phase is None else self._tl.last_seen_in[phase].get(obj)
        uv = None if rec is None else rec.obs.objects[obj].uv
        return None if uv is None else [int(round(float(uv[1]))), int(round(float(uv[0])))]

    def seen(self, obj: str) -> dict | None:
        """How fresh the object's last position is: {"t", "phase", "age" (frames since then; 0 = visible now),
        "visible"}; None if never seen. A position from the demonstration phase, or an old one, may be stale."""
        rec = self._tl.last_seen.get(obj)
        if rec is None:
            return None
        return {"t": rec.t, "phase": rec.phase, "age": self._tl.now.i - rec.i, "visible": self.visible(obj)}

    def last_seen(self, obj: str) -> int | None:
        """The time of the last frame in which the object was visible, or None."""
        rec = self._tl.last_seen.get(obj)
        return None if rec is None else rec.t

    def object_at(self, point) -> str | None:
        """The visible object nearest to pixel [y, x] in the latest frame, or None."""
        return self._tl.object_at(point)

    def mean_xy(self, obj: str, phase: str | None = None) -> np.ndarray | None:
        """Mean world xy of an object over a phase (for objects that do not move)."""
        return self._facts.mean_xy(obj, phase)

    def ee(self) -> np.ndarray | None:
        """End-effector world position in the latest frame."""
        return None if self._tl.now is None else np.asarray(self._tl.now.obs.ee_xyz, float)

    # ---- events and robot state ----------------------------------------------------------------------------------
    def events(self, kind=None, phase: str | None = None, obj: str | None = None) -> list[Event]:
        """Detected events, oldest first: .t, .phase, .kind, .obj, .args, .data. `kind` may be one name or a
        collection. Each phase has its own detectors, so every object visible in a phase's first frame gives an
        `appear` there. All events are causal (reported when complete, from frames up to .t). Kinds:
          appear / disappear     an object became visible / stopped being visible (.obj; disappear: data["last_xyz"])
          move_start / move_stop a CONTAINER started / stopped moving (.obj, data["xyz"]); other classes give none
          near_pass              two moving containers passed close to each other (.args = (a, b)); reported when
                                 the pass ends
          grip_close / grip_open the fingers closed / opened (data["ee"], data["width"]); says nothing about holding
          hand_pause             the hand stopped after moving (data["ee"], data["closed"])
          pick_up                the fingers closed on something (.obj = the object at the hand, or "unknown")
          release                the fingers opened while holding (.obj = what was held; data["how"] = "placed",
                                 "set_down" or "dropped")
          press                  a closed, empty hand dipped low and rose again (a button press)
          hold_above             a pause while holding, hand high and off to one side (data["side"] = "left" or
                                 "right", the robot's left is +y); a repeat on the same side is not reported
        Detection is from robot state and tracks, not from command results, and it can miss or add events: compare
        with commands() and lifts() before counting on one kind."""
        return self._facts.select(kind, phase, obj)

    def held(self, phase: str = EXEC) -> str | None:
        """The object in the gripper now: its id, "unknown" if something is held but not identified, else None."""
        return self._facts.holding[phase]

    def lifts(self, phase: str | None = None, min_dz: float = 0.03, cls: str | None = None) -> list[Lift]:
        """Intervals in which an object was more than `min_dz` above its resting height: .obj, .t0, .t1, .dz,
        .ongoing. Does not depend on the gripper."""
        return self._facts.lifts(phase, min_dz, cls)

    # ---- trajectories --------------------------------------------------------------------------------------------
    def path(self, who: str = "ee", phase: str | None = None, clean: bool = True) -> Path:
        """Positions over time of the end effector ("ee") or an object, in continuous pieces. clean=True ends a
        piece at every flagged jump and drops orphan frames after one (see .dropped). Use .segments(by="stops") or
        .segments(by="visits", places={name: xy}); each segment has .t0 .t1 .pts .start .end .dy (> 0: toward the
        robot's left) .rotation() (+1 counterclockwise, -1 clockwise, seen from above)."""
        return self._facts.path(who, phase, clean)

    def arrivals(self, obj: str, place, radius: float = 0.03, phase: str | None = EXEC) -> list[int]:
        """Times at which `obj` entered the disc of `radius` metres around `place` (an object id or an xy)."""
        return self._facts.arrivals(obj, place, radius, phase)

    # ---- command statistics --------------------------------------------------------------------------------------
    def counts(self, ok_only: bool = True) -> dict:
        """Number of commands per menu label (executed ones only by default)."""
        return dict(self._facts.counts(ok_only))

    def stalled(self) -> int:
        """How many of the latest commands in a row had the same label and made no progress."""
        return self._facts.stalled()

    # ---- relations -----------------------------------------------------------------------------------------------
    def belief(self, pred: str, subj: str) -> Answer:
        """A relation belief: .value .conf .t .source .support .probs. Supported: belief("Inside", cube) -> the
        container hiding the cube."""
        if pred != "Inside":
            raise ValueError(f"unknown predicate {pred!r} (supported: 'Inside')")
        return self._provider.inside(subj)


def _point(p) -> str:
    return "null" if p is None else f"[{int(p[0])}, {int(p[1])}]"


def render(view: TaskView, mem: Memory, tau: float = 0.8, stall_n: int = 3, max_state: int = 12,
           history: int = 3) -> str:
    """The MEMORY text: header, state lines, recent commands, guard lines, and NEXT as the last line."""
    cmds = mem.commands()
    lines = [f"MEMORY [{mem.task}] decisions so far: {len(cmds)}"]
    lines += [str(s) for s in view.state[:max_state]]
    if cmds:
        lines.append("Recent commands: " + "; ".join(
            f"#{c.index + 1} {c.label} ({c.action[:ACTION_CHARS]}){' @' + _point(c.point) if c.point else ''} -> "
            f"{(c.result or '?')[:40]}" for c in cmds[-history:]))
    n = mem.stalled()
    stalled = cmds[-1].label if n >= stall_n and cmds else None
    choice, point, conf, why = view.choice, view.point, view.confidence, view.why
    if stalled is not None:
        others = [o for o in mem.menu() if str(o.get("label")) != stalled]
        lines.append(f"STALLED: the last {n} commands '{stalled}' made no progress (no time passed or they failed). "
                     "Repeating it will not help. Other options: "
                     + ("; ".join(f"'{o.get('label')}' ({str(o.get('action', ''))[:ACTION_CHARS]})" for o in others) or "none") + ".")
        if choice == stalled:  # never recommend the stalled option again: the program's next best, if it named one
            alt = next((a for a in view.alternatives if a[0] != stalled), None)
            choice, point, conf, why = (alt[0], alt[1], alt[2], "the usual choice is stalled; next best") if alt else \
                (None, None, 0.0, "")
    if choice is None:
        lines.append("NEXT: the memory cannot tell; " + ("choose one of the other options." if stalled is not None
                                                        else "decide from the observation and the goal."))
        return "\n".join(lines)
    if conf < tau:
        alts = "; ".join(f"'{c}' point {_point(p)} ({q:.0%})" for c, p, q in view.alternatives[:3]
                         if (c, p) != (choice, point))
        lines.append(f"UNCERTAIN: the memory is only {conf:.0%} sure of the next step"
                     + (f". Alternatives: {alts}" if alts else "") + ".")
    lines.append(f"NEXT: {why + ' -> ' if why else ''}choose '{choice}', point {_point(point)}")
    return "\n".join(lines)
