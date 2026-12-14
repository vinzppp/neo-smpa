"""E1 (exploratory): a task-specific Belief Scene Graph view, memory arm "bsg2".

Same harness, observations and matched policy as the KB and ledger arms; only the MEMORY text differs. The view
names objects by their track ids and never prints world coordinates (the only positions are the current
object-to-pixel lookup the executor needs). It has five parts:

  (a) the executed options, each with the object its point selected, and a count per menu option;
  (b) task progress against the goal, parsed from the goal text (RoboMME goal templates);
  (c) the objects the goal names, by identity, with their state now (visible / held / hidden);
  (d) the demonstration's events and the motion history of task items, by identity (who was picked, moved, swapped);
  (e) the frozen ArbiterKB's Inside probabilities for hidden cubes.

World positions are used inside the view to resolve identities and to decode motion; they are not shown.
"""
from __future__ import annotations

import dataclasses
import os
import pickle
import re
from collections import Counter

import numpy as np

from .common_observation import CORE_CLASSES
from .detectors import Detectors
from .params import Params
from .systems.arbiter_kb import ArbiterKBSystem
from .types import EpisodeMeta, FrameObs

NUMBERS = {"once": 1, "one": 1, "again": 1, "twice": 2, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}
TRACE_CLASSES = {"waypoint", "highlighted target", "highlighted area"}
PLACE_R = 0.05  # m: a release within this xy distance of a target is "onto" it
SAME_PLACE_R = 0.035  # m: a move ending this close to where another object rested ends "at its former place"
MOVE_START = 0.03  # m: an object counts as moved once this far (xy) from where it rested
STILL_V = 0.002  # m/frame: below this for STILL_N frames, a move has ended
STILL_N = 3
TURN_M = 0.03  # m: StopCube: the cube has turned round once it is this far back from an extreme
STICK_HYST = 0.01  # m: RouteStick: the hand passes a stick once it is this far beyond it along the stick line
SWING_Z = 0.12  # m: RouteStick: hand motion above this is an approach, not a swing
# RouteStick: which way round a pass counts as "clockwise" in the menu's words. +1: the far side (away from the
# robot) on a move to the robot's right, i.e. clockwise seen from above with x forward and y left.
ROUTE_CW_SIGN = 1


def _px(uv) -> str:
    return f"[{uv[1]:.0f}, {uv[0]:.0f}]"


def _num(word: str | None, default: int = 1) -> int:
    return NUMBERS.get((word or "").lower(), default)


def parse_goal(task: str, goal: str) -> dict:
    """The quantities the goal states, read from RoboMME's goal templates (robomme_env/utils/task_goal.py)."""
    g = goal.lower()
    if task == "VideoRepick":
        m = re.search(r"(\w+) times", g)
        n = _num(m.group(1)) if m else 2 if "twice" in g else 1
        return {"cycles": n}
    if task == "SwingXtimes":
        m = re.search(r"(\w+) times", g)
        color = re.search(r"pick up the (\w+) cube", g)
        return {"repeats": _num(m.group(1)) if m else 1, "color": color.group(1) if color else None}
    if task == "StopCube":
        m = re.search(r"for the (\w+) time|on its (\w+) visit", g)
        return {"ordinal": ORDINALS.get((m.group(1) or m.group(2)) if m else "", 1)}
    if task in ("VideoUnmaskSwap", "VideoUnmask", "ButtonUnmaskSwap", "ButtonUnmask"):
        return {"colors": re.findall(r"hiding the (\w+) cube", g)}
    return {}


class BSG2Memory:
    """Memory arm bsg2: one deterministic view per task over the same frames the other arms receive."""

    def __init__(self, params: Params, task: str):
        self.params, self.task = params, task
        self.dump_path: str | None = None

    # ----- harness interface -------------------------------------------------------------------------------------
    def reset(self, meta: EpisodeMeta) -> None:
        self.meta, self.goal = meta, parse_goal(self.task, meta.task_goal)
        self.cls = {oid: cls for oid, cls, _ in meta.objects}
        self.attrs = {oid: dict(a) for oid, _, a in meta.objects}
        self.core = {oid for oid, cls, _ in meta.objects if cls in CORE_CLASSES}
        self.kb = ArbiterKBSystem(self.params)
        self.kb.reset(dataclasses.replace(meta, objects=[o for o in meta.objects if o[0] in self.core]))
        self.detectors = {True: Detectors(self.params.detect), False: Detectors(self.params.detect)}
        self.frame: FrameObs | None = None
        self.last_xyz: dict[str, np.ndarray] = {}
        self.last_uv: dict[str, np.ndarray] = {}
        self.held: str | None = None
        self.events: list[dict] = []  # identity-based events, both phases
        self.rest: dict[str, dict] = {}  # per object: where it rests, or its move under way
        self.ee: list[tuple[int, bool, np.ndarray]] = []  # (t, is_video, ee xyz)
        self.cube_track: list[tuple[int, np.ndarray]] = []  # StopCube: (t, cube xyz)
        self.options: list[dict] = []
        self.pending: dict | None = None
        self.counts: Counter = Counter()
        self.demo_last_t = -1
        self.record: list[tuple] = []
        self.menu: list = []

    def feed(self, frames: list[FrameObs]) -> None:
        self._rec(("feed", frames))
        for frame in frames:
            self._step(frame)

    def chose(self, command: dict, menu: list) -> None:
        self._rec(("chose", command, menu))
        label = str(command.get("choice"))
        option = next((o for o in menu or [] if str(o.get("label")) == label), {})
        point = command.get("point")
        self.pending = {"label": label, "action": str(option.get("action", "?")),
                        "object": self._at_pixel(point) if point else None, "point": point,
                        "t": self.frame.t if self.frame is not None else -1}

    def executed(self, result: str, status: str) -> None:
        self._rec(("executed", result, status))
        if self.pending is None:
            return
        row, self.pending = self.pending, None
        row.update(result=result, status=status)
        if result == "executed":
            self.counts[f"{row['label']}: {row['action']}"] += 1
        self.options.append(row)

    def set_menu(self, menu: list) -> None:
        self._rec(("menu", menu))
        self.menu = list(menu or [])

    def note_segment(self, segment: str) -> None:
        """Debug only: the clock of the segment the controller reads, kept in the dump."""
        times = re.findall(r"^t=(\d+)", segment or "", re.M)
        self._rec(("segment_t", int(times[-1]) if times else None))

    # ----- per frame ---------------------------------------------------------------------------------------------
    def _step(self, frame: FrameObs) -> None:
        self.frame = frame
        if frame.is_video:
            self.demo_last_t = frame.t
        core = dataclasses.replace(frame, objects={k: v for k, v in frame.objects.items() if k in self.core})
        self.kb.step(core)
        for oid, obj in frame.objects.items():
            self.cls.setdefault(oid, obj.cls)
            if obj.visible and obj.xyz is not None:
                self.last_xyz[oid] = np.asarray(obj.xyz, float).copy()
                if obj.uv is not None:
                    self.last_uv[oid] = np.asarray(obj.uv, float).copy()
        self.ee.append((frame.t, bool(frame.is_video), np.asarray(frame.ee_xyz, float).copy()))
        if self.task == "StopCube":
            cube = next((o for o in frame.objects.values() if o.cls == "cube" and o.visible and o.xyz is not None),
                        None)
            if cube is not None:
                self.cube_track.append((frame.t, np.asarray(cube.xyz, float).copy()))
        for ev in self.detectors[bool(frame.is_video)].step(frame):
            if ev.kind in ("pick_up", "release", "press", "hold_above"):
                self._action(ev, frame)
        if self.task != "StopCube":
            self._motion(frame)

    def _movable(self, oid: str) -> bool:
        return self.cls.get(oid) in ("cube", "container") and oid in self.last_xyz

    def _nearest(self, xyz, classes=None, exclude=(), xy_only=False) -> tuple[float, str] | None:
        rows = []
        for oid, p in self.last_xyz.items():
            if oid in exclude or self.cls.get(oid) in TRACE_CLASSES or (classes and self.cls.get(oid) not in classes):
                continue
            d = p[:2] - np.asarray(xyz)[:2] if xy_only else p - np.asarray(xyz)
            rows.append((float(np.linalg.norm(d)), oid))
        return min(rows) if rows else None

    def _action(self, ev, frame: FrameObs) -> None:
        ee = np.asarray(ev.data.get("ee", frame.ee_xyz), float)
        row = {"t": frame.t, "demo": bool(frame.is_video), "kind": ev.kind}
        if ev.kind == "pick_up":
            near = self._nearest(ee, classes=("cube", "container"))
            self.held = row["object"] = near[1] if near else None
            if self.held:
                self.rest.pop(self.held, None)
        elif ev.kind == "release":
            row["object"] = self.held
            onto = self._nearest(ee, classes=("target",), xy_only=True)
            row["onto"] = onto[1] if onto and onto[0] < PLACE_R else None
            if self.held in self.last_xyz:
                self.rest[self.held] = {"xyz": self.last_xyz[self.held].copy(), "t": frame.t}
            self.held = None
        elif ev.kind == "press":
            near = self._nearest(ee, classes=("button",))
            row["object"] = near[1] if near else "the button"
        elif ev.kind == "hold_above":
            row["object"] = self.held
            near = self._nearest(ee, classes=("target",), xy_only=True)
            row["above"] = near[1] if near else None
        self.events.append(row)

    def _motion(self, frame: FrameObs) -> None:
        """Moves of cubes and containers that the robot does not hold: from where to where, by identity."""
        for oid, obj in frame.objects.items():
            if oid == self.held or obj.cls not in ("cube", "container") or not obj.visible or obj.xyz is None:
                continue
            p = np.asarray(obj.xyz, float)
            st = self.rest.get(oid)
            if st is None:
                self.rest[oid] = {"xyz": p.copy(), "t": frame.t}
                continue
            if "moving" not in st:
                if float(np.linalg.norm(p[:2] - st["xyz"][:2])) > MOVE_START:
                    starts = {k: np.asarray(v.get("xyz", v.get("from"))).copy() for k, v in self.rest.items()
                              if k != oid and ("xyz" in v or "from" in v)}
                    self.rest[oid] = {"moving": True, "from": st["xyz"], "t0": st["t"], "prev": p, "still": 0,
                                      "others": starts}
                else:
                    st["t"] = frame.t
                continue
            st["still"] = st["still"] + 1 if float(np.linalg.norm(p[:2] - st["prev"][:2])) < STILL_V else 0
            st["prev"] = p
            if st["still"] >= STILL_N:
                near = [(float(np.linalg.norm(p[:2] - q[:2])), k) for k, q in st["others"].items()
                        if self.cls.get(k) == obj.cls]
                into = min(near) if near else None
                self.events.append({"t": frame.t, "t0": st["t0"], "demo": bool(frame.is_video), "kind": "move",
                                    "object": oid, "to_place_of": into[1] if into and into[0] < SAME_PLACE_R
                                    else None})
                self.rest[oid] = {"xyz": p.copy(), "t": frame.t}

    def _nearest_target_px(self, point) -> str | None:
        """The target whose last seen pixel is nearest a [y, x] point (a held cube may hide the target itself)."""
        rows = [(float(np.hypot(uv[1] - point[0], uv[0] - point[1])), oid) for oid, uv in self.last_uv.items()
                if self.cls.get(oid) == "target"] if point else []
        return min(rows)[1] if rows else None

    def _at_pixel(self, point) -> str | None:
        """The visible object nearest to a [y, x] point in the current frame (what the command selected)."""
        if self.frame is None:
            return None
        rows = [(float(np.hypot(o.uv[1] - point[0], o.uv[0] - point[1])), oid) for oid, o in self.frame.objects.items()
                if o.visible and o.uv is not None and o.cls not in TRACE_CLASSES]
        return min(rows)[1] if rows else None

    # ----- shared text pieces ------------------------------------------------------------------------------------
    def _state(self, oid: str) -> str:
        if oid == self.held:
            return "held in the gripper"
        obj = self.frame.objects.get(oid) if self.frame is not None else None
        if obj is not None and obj.visible:
            return "visible now (pixel in the lookup below)"
        return "not visible now" if oid in self.last_xyz else "never seen"

    def _event_text(self, e: dict) -> str:
        if e["kind"] == "move":
            where = f"to the former place of {e['to_place_of']}" if e["to_place_of"] else "to a new place"
            return f"t={e['t0']}-{e['t']} {e['object']} moved {where}"
        obj = e.get("object") or "an object"
        if e["kind"] == "pick_up":
            return f"t={e['t']} picked up {obj}"
        if e["kind"] == "release":
            return f"t={e['t']} put {obj} down " + (f"onto {e['onto']}" if e.get("onto") else "on the table")
        if e["kind"] == "press":
            return f"t={e['t']} pressed {obj}"
        return f"t={e['t']} held {obj} above {e.get('above') or 'a place'}"

    def _demo_lines(self) -> list[str]:
        lines = [self._event_text(e) for e in self.events if e["demo"]]
        lines += [f"t={v.t} {v.args[1]} covered by {v.args[0]}" for v in self.kb.kb.events
                  if v.type == "cover" and v.t <= self.demo_last_t]
        return sorted(lines, key=lambda s: int(re.match(r"t=(\d+)", s).group(1))) or ["none"]

    def _exec_events(self, kinds=("pick_up", "release", "press", "hold_above")) -> list[dict]:
        return [e for e in self.events if not e["demo"] and e["kind"] in kinds]

    def _options_lines(self) -> list[str]:
        out = []
        for i, o in enumerate(self.options, 1):
            obj = f" -> selected {o['object']}" if o["object"] else ""
            out.append(f"  {i}. {o['label']}: {o['action']}{obj} -> {o['result']}"
                       + (f", status {o['status']}" if o["status"] else ""))
        counts = [f"  {k}: {n}" for k, n in self.counts.items()]
        return ["EXECUTED OPTIONS (execution phase only, oldest first; the object each point selected):",
                *(out or ["  none"]), "EXECUTED OPTION COUNTS:", *(counts or ["  none"])]

    def _lookup(self) -> list[str]:
        rows = [f"  [{oid}] {o.cls} at pixel {_px(o.uv)}" for oid, o in (self.frame.objects.items() if self.frame else [])
                if o.visible and o.uv is not None]
        return ["Visible object-to-pixel lookup (current frame):", *(rows or ["  none"])]

    # ----- task views --------------------------------------------------------------------------------------------
    def _video_repick(self) -> list[str]:
        n = self.goal["cycles"]
        demo_picks = [e for e in self.events if e["demo"] and e["kind"] == "pick_up" and e.get("object")]
        anchor = demo_picks[0]["object"] if demo_picks else None
        out = [f"GOAL (parsed): pick up and put down the cube the demonstration picked up, {n} time(s) in execution; "
               "then put it down and press the button."]
        if anchor:
            moves = [self._event_text(e) for e in self.events if e["kind"] == "move" and e["t0"] >= demo_picks[0]["t"]
                     and e["demo"]]
            out += [f"DEMONSTRATION-PICKED CUBE: {anchor} (identity followed through every later move; "
                    "a cube now at its old spot may be a different cube).",
                    f"  {anchor} now: {self._state(anchor)}.",
                    "  Cube moves after the demonstration pick-up: " + ("; ".join(moves) if moves else "none")]
        else:
            out.append("DEMONSTRATION-PICKED CUBE: unknown (no pick-up recognised in the demonstration).")
        cycles, picked, other = 0, None, []
        for e in self._exec_events(("pick_up", "release", "press")):
            if e["kind"] == "pick_up":
                picked = e.get("object")
                if anchor and picked != anchor:
                    other.append(picked or "an unidentified object")
            elif e["kind"] == "release" and picked is not None:
                cycles += picked == anchor
                picked = None
        presses = len(self._exec_events(("press",)))
        out.append(f"TASK PROGRESS (execution only; the demonstration is not counted): completed pick-up/put-down "
                   f"cycles of {anchor or 'the cube'}: {cycles} of {n} required"
                   + (" (all cycles done)" if cycles >= n else
                      f" ({n - cycles} more cycle{'s' if n - cycles > 1 else ''} before the button press)")
                   + f"; hand: {'holding ' + self.held if self.held else 'empty'}; button presses: {presses}."
                   + (f" Pick-ups of other objects: {', '.join(other)}." if other else ""))
        return out

    def _video_unmask_swap(self) -> list[str]:
        colors = self.goal.get("colors", [])
        cube_of = {self.attrs.get(o, {}).get("color"): o for o, c in self.cls.items() if c == "cube"}
        revealed = {v.args[1]: (v.args[0], v.t) for v in self.kb.kb.events if v.type == "reveal"}
        out = ["GOAL (parsed): pick up, in order, the container hiding the " + ", then the container hiding the ".join(
            f"{c} cube" for c in colors) + "."]
        out.append("HIDDEN CUBES (ArbiterKB Inside beliefs; a covered cube moves with its container):")
        for color, cube in sorted(cube_of.items(), key=lambda kv: str(kv[0])):
            tag = f" (requested #{colors.index(color) + 1})" if color in colors else ""
            if cube in revealed:
                state = f"revealed under {revealed[cube][0]} at t={revealed[cube][1]}"
            else:
                d = self.kb.kb.inside(cube)
                state = ("inside " + " | ".join(f"{k or 'elsewhere'} ({p:.2f})" for k, p in
                                                sorted(d.probs.items(), key=lambda kv: -kv[1]))) if d else \
                    f"no cover observed; {self._state(cube)}"
            out.append(f"  [{cube}] {color} cube{tag}: {state}")
        out.append("DEMONSTRATION (by identity, oldest first):")
        out += ["  " + x for x in self._demo_lines()]
        picks = [e for e in self._exec_events(("pick_up",))]
        done = []
        for color in colors:
            cube = cube_of.get(color)
            hit = next((p for p in picks if cube in revealed and revealed[cube][0] == p.get("object")), None)
            if hit is None and cube not in revealed:
                d = self.kb.kb.inside(cube) if cube else None
                best = max(d.probs.items(), key=lambda kv: kv[1])[0] if d else None
                hit = next((p for p in picks if best and p.get("object") == best), None)
            if hit is None:
                break
            done.append(f"{color} cube (picked {hit['object']} at t={hit['t']})")
        remaining = colors[len(done):]
        out.append("TASK PROGRESS (execution only): container pick-ups: "
                   + (", ".join(f"{p.get('object')} at t={p['t']}" for p in picks) or "none")
                   + f"; requested targets done: {len(done)} of {len(colors)}"
                   + (f" ({'; '.join(done)})" if done else "")
                   + "; remaining: " + (", ".join(f"{c} cube" for c in remaining) or "none")
                   + f"; hand: {'holding ' + self.held if self.held else 'empty'}.")
        return out

    def _swing(self) -> list[str]:
        n, color = self.goal["repeats"], self.goal.get("color")
        cube = next((o for o, c in self.cls.items() if c == "cube" and self.attrs.get(o, {}).get("color") == color),
                    None) or next((o for o, c in self.cls.items() if c == "cube"), None)
        targets = sorted((uv[0], oid) for oid, uv in self.last_uv.items() if self.cls.get(oid) == "target")
        right, left = (targets[0][1], targets[-1][1]) if len(targets) >= 2 else (None, None)
        side = {right: "right", left: "left"}
        need = ["right", "left"] * n
        visits, k, extra = [], 0, 0
        for o in self.options:
            if o["result"] != "executed" or "top of the target" not in o["action"]:
                continue
            tgt = self._nearest_target_px(o.get("point")) or o["object"]
            s = side.get(tgt, "unknown target")
            visits.append(f"{s} ({tgt})")
            if k < len(need) and s == need[k]:
                k += 1
            else:
                extra += 1
        releases = len(self._exec_events(("release",)))
        presses = len(self._exec_events(("press",)))
        nxt = (f"{need[k]}-side target ({right if need[k] == 'right' else left})" if k < len(need)
               else "none: all target visits are done")
        return [f"GOAL (parsed): pick up the {color} cube [{cube}]; move it above the right-side target, then the "
                f"left-side target, {n} time(s) back and forth = {2 * n} target visits in the order "
                f"{', '.join(need)}; then put the cube down and press the button.",
                f"TARGETS: right-side target = {right} (robot's right, smaller image x); "
                f"left-side target = {left} (robot's left, larger image x).",
                f"GOAL OBJECTS NOW: [{cube}] {self._state(cube)}.",
                f"TASK PROGRESS (execution only): target visits in the required order: {k} of {2 * n}; "
                f"visits made: {', '.join(visits) or 'none'}" + (f" ({extra} out of order or repeated)" if extra else "")
                + f"; next target in the order: {nxt}; cube put down: {releases}; button presses: {presses}."]

    def _stop_cube(self) -> list[str]:
        n = self.goal["ordinal"]
        target = next((o for o, c in self.cls.items() if c == "target" and o in self.last_xyz), None)
        cube = next((o for o, c in self.cls.items() if c == "cube"), None)
        out = [f"GOAL (parsed): stop the cube [{cube}] on [{target}] at its arrival number {n} "
               "(arrival = the cube passes over the target)."]
        passes, now = self.passages(target), self.frame.t if self.frame is not None else 0
        turns = self.reversals()
        out.append(f"CUBE MOTION (observed, execution clock): arrivals so far: {len(passes)}"
                   + (f" at t={', '.join(f'{t:.0f}' for t in passes)}" if passes else "")
                   + f"; turnarounds at the ends of its path: "
                   + (", ".join(f"t={t:.0f}" for t in turns) or "none yet"))
        gap = self.arrival_gap(passes, turns)
        k = len(passes)
        if gap is not None and passes:
            nxt = passes[-1] + gap
            out.append(f"  time between arrivals: about {gap:.0f} steps; next arrival (number {k + 1}) expected at "
                       f"t~{nxt:.0f}, about {nxt - now:.0f} steps after now (t={now})"
                       + (f"; arrival number {n} expected at t~{passes[-1] + gap * (n - k):.0f}" if n > k + 1 else "")
                       + ".")
        else:
            out.append(f"  too few observations to time the motion yet; now t={now}.")
        prepared = any(o["result"] == "executed" and "button" in o["action"] and "press" not in o["action"]
                       for o in self.options)
        pressed = any(o["result"] == "executed" and "press" in o["action"] for o in self.options)
        out.append(f"TASK PROGRESS: arrivals {len(passes)} of {n}; hand moved above the button: "
                   f"{'yes' if prepared else 'no'}; button pressed: {'yes' if pressed else 'no'}.")
        return out

    def _offsets(self, target: str | None) -> list[tuple[int, float]]:
        """(t, cube offset from the target along its line of motion), metres; empty without a target."""
        if target is None or len(self.cube_track) < 2:
            return []
        c = self.last_xyz[target][:2]
        far = max(self.cube_track, key=lambda r: float(np.linalg.norm(r[1][:2] - c)))[1][:2] - c
        u = far / (np.linalg.norm(far) or 1.0)
        return [(t, float((p[:2] - c) @ u)) for t, p in self.cube_track]

    def reversals(self) -> list[float]:
        """Times the cube turned round at an end of its path: an extreme it then left by more than TURN_M."""
        target = next((o for o, c in self.cls.items() if c == "target" and o in self.last_xyz), None)
        out, ext, direction = [], None, 0
        for t, s in self._offsets(target):
            if ext is None:
                ext = (t, s)
                continue
            if direction >= 0 and s >= ext[1] or direction <= 0 and s <= ext[1]:
                if direction == 0 and abs(s - ext[1]) > TURN_M:
                    direction = 1 if s > ext[1] else -1
                ext = (t, s) if direction != 0 else ext
                continue
            if abs(s - ext[1]) > TURN_M:
                if direction != 0:
                    out.append(float(ext[0]))
                direction, ext = (-1 if s < ext[1] else 1), (t, s)
        return out

    @staticmethod
    def arrival_gap(passes: list[float], turns: list[float]) -> float | None:
        """Steps between arrivals: arrivals and turnarounds alternate at equal spacing (half the gap)."""
        if len(passes) >= 2:
            return float(np.mean(np.diff(passes)))
        marks = sorted(passes + turns)
        if len(passes) == 1 and len(marks) >= 2:
            return float(2 * np.mean(np.diff(marks)))
        return None

    def passages(self, target: str | None) -> list[float]:
        """Times the cube passed over the target: sign changes of its offset along its line of motion."""
        if target is None or len(self.cube_track) < 2:
            return []
        c = self.last_xyz[target][:2]
        far = max(self.cube_track, key=lambda r: float(np.linalg.norm(r[1][:2] - c)))[1][:2] - c
        u = far / (np.linalg.norm(far) or 1.0)
        out, prev = [], None
        for t, p in self.cube_track:
            s = float((p[:2] - c) @ u)
            if prev is not None and (prev[1] < 0) != (s < 0) and s != prev[1]:
                out.append(prev[0] + (t - prev[0]) * (-prev[1]) / (s - prev[1]))
            prev = (t, s)
        return out

    def route_moves(self, demo: bool) -> list[dict]:
        """RouteStick: each pass of the hand round a stick: toward the robot's left or right, and which way round."""
        sticks = [self.last_xyz[o][:2] for o, c in self.cls.items() if c == "cube" and o in self.last_xyz]
        names = [o for o, c in self.cls.items() if c == "cube" and o in self.last_xyz]
        if len(sticks) < 2:
            return []
        pts = np.array(sticks)
        center = pts.mean(0)
        u = np.linalg.svd(pts - center)[2][0]
        u = u if u[1] >= 0 else -u  # along the stick line, toward the robot's left (+y)
        nrm = np.array([u[1], -u[0]])  # perpendicular, away from the robot (+x)
        s_sticks = (pts - center) @ u
        side = [None] * len(sticks)
        moves = []
        for t, video, ee in self.ee:
            if video != demo or ee[2] > SWING_Z:
                continue
            s, h = float((ee[:2] - center) @ u), float((ee[:2] - center) @ nrm)
            for j, sj in enumerate(s_sticks):
                if abs(s - sj) < STICK_HYST:
                    continue
                now = 1 if s > sj else -1
                if side[j] is not None and now != side[j]:
                    toward = "left" if now > 0 else "right"
                    far = h > 0
                    cw = (far == (toward == "right")) == (ROUTE_CW_SIGN > 0)
                    moves.append({"t": t, "stick": names[j], "toward": toward,
                                  "turn": "clockwise" if cw else "counterclockwise"})
                side[j] = now
        return moves

    def _route_stick(self) -> list[str]:
        def label(m, menu):
            for o in menu:
                a = str(o.get("action", ""))
                if f"nearest {m['toward']} target" in a and f"stick {m['turn']}" in a:
                    return str(o.get("label"))
            return "?"

        menu = self.menu
        demo, done = self.route_moves(True), self.route_moves(False)
        path = [label(m, menu) for m in demo]
        execd = [o["label"] for o in self.options if o["result"] == "executed"]
        rem = path[len(execd):] if path[:len(execd)] == execd else None
        out = ["GOAL (parsed): repeat the demonstrated path round the sticks, move by move.",
               "DEMONSTRATED PATH (decoded from the demonstration's hand motion, oldest first):"]
        out += [f"  {i}. t={m['t']} round {m['stick']} toward the robot's {m['toward']}, {m['turn']} = option "
                f"{label(m, menu)}" for i, m in enumerate(demo, 1)] or ["  none decoded"]
        out.append("EXECUTED PASSES (decoded the same way from the execution's hand motion): "
                   + (", ".join(f"round {m['stick']} toward {m['toward']}, {m['turn']}" for m in done) or "none"))
        out.append(f"TASK PROGRESS (execution only): demonstrated path {' '.join(path) or '(none)'}; executed "
                   f"options {' '.join(execd) or '(none)'}; "
                   + (f"remaining: {' '.join(rem) or 'none: the path is complete'}." if rem is not None else
                      "the executed options differ from the demonstrated path."))
        return out

    # ----- text --------------------------------------------------------------------------------------------------
    def text(self) -> str:
        views = {"VideoRepick": self._video_repick, "VideoUnmaskSwap": self._video_unmask_swap,
                 "SwingXtimes": self._swing, "StopCube": self._stop_cube, "RouteStick": self._route_stick}
        lines = ["MEMORY: task belief scene graph (objects by track id; no world coordinates; "
                 "the demonstration is never counted as execution)"]
        lines += views[self.task]() if self.task in views else []
        if self.task not in ("VideoUnmaskSwap",):
            lines.append("DEMONSTRATION (by identity, oldest first):")
            lines += ["  " + x for x in self._demo_lines()]
        moves = [self._event_text(e) for e in self.events if not e["demo"] and e["kind"] == "move"]
        if moves:
            lines.append("EXECUTION-PHASE MOVES OF OBJECTS NOT HELD: " + "; ".join(moves))
        lines += self._options_lines() + self._lookup()
        text = "\n".join(lines)
        self._rec(("text", text))
        return text

    # ----- debug dump --------------------------------------------------------------------------------------------
    def _rec(self, item: tuple) -> None:
        if not self.dump_path:
            return
        self.record.append(item)
        if item[0] in ("text", "executed"):
            with open(self.dump_path, "wb") as f:
                pickle.dump({"task": self.task, "meta": self.meta, "record": self.record}, f)


def replay(dump: dict, params: Params | None = None) -> tuple["BSG2Memory", list[str]]:
    """Rebuild a memory from a dump and return it with every text it would print (offline debugging)."""
    mem = BSG2Memory(params or Params(), dump["task"])
    mem.reset(dump["meta"])
    texts = []
    for item in dump["record"]:
        if item[0] == "feed":
            mem.feed(item[1])
        elif item[0] == "menu":
            mem.set_menu(item[1])
        elif item[0] == "chose":
            mem.chose(item[1], item[2])
        elif item[0] == "executed":
            mem.executed(item[1], item[2])
        elif item[0] == "text":
            texts.append(mem.text())
    return mem, texts


def enable_dump(memory: BSG2Memory, task: str, episode: int) -> None:
    root = os.environ.get("BSG2_DUMP")
    if root:
        os.makedirs(root, exist_ok=True)
        memory.dump_path = os.path.join(root, f"{task}_ep{episode}.pkl")
