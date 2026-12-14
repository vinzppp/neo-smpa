"""L1: the append-only record of one episode. Nothing here interprets the task.

Three streams: frames (every FrameObs the harness feeds, with its phase), commands (what the controller chose and
what the executor returned) and meta (goal, object vocabulary, menus). Records are never changed or removed; data
problems are marked with flags, and the layers above decide what to do with them.

Frame flags
  phase_start   the first frame of the execution phase
  jump          the end effector moved more than `jump_m` (0.08 m) since the previous frame of the same phase: a
                reset or a teleport, not a motion
  obj_jump:<id> that object's track moved more than `jump_m` between two consecutive sightings in the same phase
                (in one frame, or across a gap in which it was not visible: a track break)
  low_q:<id>    that object's track quality is below `low_q`
Command flags
  unparsed      the controller's answer could not be read (no command, no label, or a point that is not two numbers)
  failed        the executor's result was not "executed"
  no_time       no frame was recorded while the command ran (the clock did not advance)

Command results (CommandRec.result, as the harness reports them)
  executed       the simulator ran the command (frames were recorded; this says nothing about task progress)
  no_op          a valid command that changed nothing: no frame was recorded
  api_error      the simulator rejected the command (not on the menu, or a missing / unusable point)
  planner_error  the motion planner found no plan for it
  harness_error  an infrastructure error
A no_op does not end the episode and no time passes (the next decision sees the same frame); api_error,
planner_error and harness_error end it in the benchmark harness.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..types import EpisodeMeta, FrameObs

DEMO, EXEC = "demo", "exec"
RESULTS = ("executed", "no_op", "api_error", "planner_error", "harness_error")


@dataclass
class FrameRec:
    i: int  # index in Timeline.frames
    t: int
    phase: str  # "demo" | "exec"
    obs: FrameObs
    flags: set = field(default_factory=set)


@dataclass
class CommandRec:
    index: int  # 0-based decision index
    label: str | None
    action: str
    point: list | None  # [y, x] as sent
    obj: str | None  # the object the point selected (nearest visible object), or None
    t: int  # time of the last frame before the command
    menu: list
    result: str | None = None  # None while it is executing; else one of RESULTS
    status: str | None = None
    n_frames: int = 0  # frames recorded while it ran
    first_frame: int | None = None  # index of its first frame in Timeline.frames
    flags: set = field(default_factory=set)

    @property
    def ok(self) -> bool:
        """The executor's result was "executed"."""
        return self.result == "executed"


class Timeline:
    def __init__(self, jump_m: float = 0.08, low_q: float = 0.5, point_r_px: float = 25.0):
        self.jump_m, self.low_q, self.point_r_px = jump_m, low_q, point_r_px
        self.reset(None)

    def reset(self, meta: EpisodeMeta | None) -> None:
        self.meta = meta
        self.goal = meta.task_goal if meta is not None else ""
        self.classes = {oid: cls for oid, cls, _ in (meta.objects if meta is not None else [])}
        self.attrs = {oid: dict(a) for oid, _, a in (meta.objects if meta is not None else [])}
        self.frames: list[FrameRec] = []
        self.commands: list[CommandRec] = []
        self.menu: list = []
        self.segments: list[str] = []
        self.last_seen: dict[str, FrameRec] = {}  # object id -> the last frame in which it was visible
        self.last_seen_in: dict[str, dict[str, FrameRec]] = {DEMO: {}, EXEC: {}}  # the same, per phase
        self.first_seen: dict[str, FrameRec] = {}
        self.n_seen: dict[str, dict[str, int]] = {DEMO: {}, EXEC: {}}  # frames in which it was visible

    # ---- writes ---------------------------------------------------------------------------------------------------
    def add_frames(self, frames: list[FrameObs]) -> list[FrameRec]:
        out = []
        for obs in frames:
            phase = DEMO if obs.is_video else EXEC
            prev = self.frames[-1] if self.frames else None
            rec = FrameRec(len(self.frames), int(obs.t), phase, obs)
            if phase == EXEC and (prev is None or prev.phase == DEMO):
                rec.flags.add("phase_start")
            elif prev is not None and prev.phase == phase:
                if float(np.linalg.norm(np.asarray(obs.ee_xyz, float) - np.asarray(prev.obs.ee_xyz, float))) > self.jump_m:
                    rec.flags.add("jump")
                for oid, o in obs.objects.items():
                    seen = self.last_seen.get(oid)
                    if o.visible and o.xyz is not None and seen is not None and seen.phase == phase \
                            and float(np.linalg.norm(o.xyz - seen.obs.objects[oid].xyz)) > self.jump_m:
                        rec.flags.add(f"obj_jump:{oid}")
            for oid, o in obs.objects.items():
                self.classes.setdefault(oid, o.cls)
                if o.visible:
                    self.last_seen[oid] = self.last_seen_in[phase][oid] = rec
                    self.first_seen.setdefault(oid, rec)
                    self.n_seen[phase][oid] = self.n_seen[phase].get(oid, 0) + 1
                    if o.track_q < self.low_q:
                        rec.flags.add(f"low_q:{oid}")
            self.frames.append(rec)
            out.append(rec)
            cmd = self.commands[-1] if self.commands else None
            if cmd is not None and phase == EXEC:
                cmd.n_frames += 1
                cmd.first_frame = rec.i if cmd.first_frame is None else cmd.first_frame
        return out

    def set_menu(self, menu: list) -> None:
        self.menu = list(menu or [])

    def note_segment(self, segment: str) -> None:
        self.segments.append(segment or "")

    def chose(self, command: dict | None, menu: list) -> CommandRec:
        self._close()
        menu = list(menu or self.menu)
        command = command if isinstance(command, dict) else None
        label = None if command is None or command.get("choice") is None else str(command.get("choice"))
        option = next((o for o in menu if str(o.get("label")) == label), {})
        raw = None if command is None else command.get("point")
        try:
            point = None if raw is None else [float(raw[0]), float(raw[1])]
        except (TypeError, ValueError, IndexError, KeyError):
            point = None
        rec = CommandRec(len(self.commands), label, str(option.get("action", "?")), point,
                         self.object_at(point) if point else None, self.frames[-1].t if self.frames else -1, menu)
        if label is None or (raw is not None and point is None):
            rec.flags.add("unparsed")
        self.commands.append(rec)
        return rec

    def executed(self, result: str, status: str) -> None:
        if not self.commands or self.commands[-1].result is not None:
            return
        cmd = self.commands[-1]
        cmd.result, cmd.status = "" if result is None else str(result), None if status is None else str(status)
        if not cmd.ok:
            cmd.flags.add("failed")

    def _close(self) -> None:
        """A command is complete when the next one is chosen: only then is `no_time` known."""
        for cmd in self.commands[-1:]:
            if cmd.result is not None and cmd.n_frames == 0:
                cmd.flags.add("no_time")

    # ---- reads ----------------------------------------------------------------------------------------------------
    @property
    def now(self) -> FrameRec | None:
        return self.frames[-1] if self.frames else None

    def phase_frames(self, phase: str | None = None) -> list[FrameRec]:
        return [f for f in self.frames if phase is None or f.phase == phase]

    def object_at(self, point) -> str | None:
        """The visible object nearest to pixel [y, x] in the current frame, within `point_r_px`; markers excluded."""
        if point is None or self.now is None:
            return None
        yx = np.asarray(point, float)[:2]
        best = None
        for oid, o in self.now.obs.objects.items():
            if o.visible and o.uv is not None:
                d = float(np.hypot(o.uv[1] - yx[0], o.uv[0] - yx[1]))
                if d <= self.point_r_px and (best is None or d < best[0]):
                    best = (d, oid)
        return None if best is None else best[1]

    def pending_no_time(self) -> bool:
        """True when the last command has returned and no frame has arrived since (its clock did not advance)."""
        cmd = self.commands[-1] if self.commands else None
        return cmd is not None and cmd.result is not None and cmd.n_frames == 0

    def issues(self) -> list[dict]:
        """Every data-quality flag, oldest first: {"t", "where": "frame" | "command", "flag", "index"}."""
        out = [{"t": f.t, "where": "frame", "flag": flag, "index": f.i}
               for f in self.frames for flag in sorted(f.flags) if flag != "phase_start"]
        for c in self.commands:
            flags = set(c.flags) | ({"no_time"} if c is self.commands[-1] and self.pending_no_time() else set())
            out += [{"t": c.t, "where": "command", "flag": flag, "index": c.index} for flag in sorted(flags)]
        return sorted(out, key=lambda r: (r["t"], r["where"], r["index"]))
