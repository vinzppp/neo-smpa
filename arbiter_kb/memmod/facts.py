"""L2: facts derived from the timeline. Task-agnostic and deterministic; nothing here knows a goal or a menu.

Streaming part (one step per frame): the frozen change detectors, one instance per phase, give the events
appear, disappear, move_start, move_stop, near_pass, grip_close, grip_open, hand_pause, pick_up, release, press,
hold_above (detectors.py, actions.py, motion.py). pick_up and release get the object the hand was at.

Lazy part (computed from the timeline when asked): paths cut at events (never by time), arrivals of an object at a
place, lifts, and command statistics.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..detectors import Detectors
from ..params import Params
from .timeline import DEMO, EXEC, FrameRec, Timeline

FIXED_CLASSES = {"target", "button", "waypoint", "highlighted target", "highlighted area"}  # never held


@dataclass
class Event:
    t: int
    phase: str
    kind: str
    obj: str | None  # the object it is about (for pick_up / release: the object at the hand), or None
    args: tuple = ()
    data: dict = field(default_factory=dict)
    conf: float = 1.0


@dataclass
class Segment:
    """One piece of a path between two cut points. xyz in world metres (+x forward, +y robot's left, +z up)."""

    t0: int
    t1: int
    pts: np.ndarray  # [N, 3]
    start: str | None = None  # name of the place it leaves (segments(by="visits")), else None
    end: str | None = None  # name of the place it reaches, else None

    @property
    def displacement(self) -> np.ndarray:
        """End point minus start point, [3]."""
        return self.pts[-1] - self.pts[0]

    @property
    def dy(self) -> float:
        """> 0: it ends further to the robot's left than it starts."""
        return float(self.pts[-1][1] - self.pts[0][1])

    @property
    def length(self) -> float:
        """Path length in the xy plane, m."""
        return float(np.linalg.norm(np.diff(self.pts[:, :2], axis=0), axis=1).sum()) if len(self.pts) > 1 else 0.0

    def swept(self, center=None) -> float:
        """Signed area (m^2) the path sweeps about `center` (xy; default: the midpoint of its end points), seen from
        above: > 0 counterclockwise, < 0 clockwise."""
        xy = self.pts[:, :2]
        if len(xy) < 2:
            return 0.0
        c = (xy[0] + xy[-1]) / 2 if center is None else np.asarray(center, float)[:2]
        r, d = xy[:-1] - c, np.diff(xy, axis=0)
        return float(np.sum(r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]) / 2)

    def rotation(self, center=None, min_area: float = 1e-6) -> int:
        """+1 counterclockwise, -1 clockwise (seen from above), 0 if the path is too straight to tell."""
        s = self.swept(center)
        return 0 if abs(s) < min_area else 1 if s > 0 else -1


@dataclass
class Path:
    """Positions over time of the end effector or of one object, in continuous pieces: a piece ends where the
    timeline flags a jump, so no chord ever spans a teleport."""

    who: str
    pieces: list  # list of (ts [N], pts [N, 3])
    dropped: list  # (t, reason) of frames left out by clean=True

    @property
    def ts(self) -> np.ndarray:
        """Times of all kept points, [N]."""
        return np.concatenate([p[0] for p in self.pieces]) if self.pieces else np.zeros(0, int)

    @property
    def pts(self) -> np.ndarray:
        """All kept points, [N, 3]."""
        return np.concatenate([p[1] for p in self.pieces]) if self.pieces else np.zeros((0, 3))

    def segments(self, by: str = "stops", places: dict | None = None, radius: float | None = None,
                 v_stop: float = 0.002, n_stop: int = 3, min_move: float = 0.02) -> list[Segment]:
        """Cut the path at events.

        by="stops":  at pauses (speed below `v_stop` m/frame for `n_stop` frames); moves shorter than `min_move`
                     are left out.
        by="visits": at visits to `places` ({name: xy}); a visit is a run of frames within `radius` of a place
                     (default: 0.3 x the smallest distance between two places, kept within 1.5 - 5 cm). One
                     segment per pair of consecutive visits to different places, plus the approach to the first
                     visited place when the path starts away from it.
        """
        out = []
        for ts, pts in self.pieces:
            out += _by_visits(ts, pts, places or {}, radius) if by == "visits" else \
                _by_stops(ts, pts, v_stop, n_stop, min_move)
        return out


def _by_stops(ts, pts, v_stop, n_stop, min_move) -> list[Segment]:
    if len(pts) < 2:
        return []
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    out, start, still = [], None, 0
    for k, v in enumerate(speed):
        if v >= v_stop:
            start, still = k if start is None else start, 0
        elif start is not None:
            still += 1
            if still >= n_stop:
                out.append((start, k - still + 1))
                start, still = None, 0
    if start is not None:
        out.append((start, len(pts) - 1 - still))
    return [Segment(int(ts[a]), int(ts[b]), pts[a:b + 1]) for a, b in out
            if b > a and float(np.linalg.norm(pts[b] - pts[a])) >= min_move]


def _by_visits(ts, pts, places: dict, radius) -> list[Segment]:
    names = list(places)
    if len(pts) < 2 or not names:
        return []
    P = np.array([np.asarray(places[n], float)[:2] for n in names])
    if radius is None:
        dd = np.linalg.norm(P[:, None] - P[None], axis=2)
        gap = float(dd[dd > 0].min()) if (dd > 0).any() else 0.1
        radius = max(0.015, min(0.05, 0.3 * gap))
    runs = []  # [place index, first k, last k]
    for k in range(len(pts)):
        d = np.linalg.norm(P - pts[k, :2], axis=1)
        i = int(np.argmin(d))
        if d[i] >= radius:
            continue
        if runs and runs[-1][0] == i:
            runs[-1][2] = k
        else:
            runs.append([i, k, k])
    out = []
    if runs and runs[0][1] > 0:
        out.append(Segment(int(ts[0]), int(ts[runs[0][1]]), pts[:runs[0][1] + 1], None, names[runs[0][0]]))
    for a, b in zip(runs, runs[1:]):
        out.append(Segment(int(ts[a[2]]), int(ts[b[1]]), pts[a[2]:b[1] + 1], names[a[0]], names[b[0]]))
    return out


@dataclass
class Lift:
    obj: str
    t0: int
    t1: int
    dz: float  # highest rise above its resting height, m
    ongoing: bool  # still up at the last frame


class Facts:
    def __init__(self, timeline: Timeline, params: Params, grasp_r: float = 0.10):
        self.tl, self.params, self.grasp_r = timeline, params, grasp_r
        self.reset()

    def reset(self) -> None:
        self.det = {DEMO: Detectors(self.params.detect), EXEC: Detectors(self.params.detect)}
        self.events: list[Event] = []
        self.holding: dict[str, str | None] = {DEMO: None, EXEC: None}  # object id, "unknown", or None

    # ---- streaming ------------------------------------------------------------------------------------------------
    def step(self, rec: FrameRec) -> list[Event]:
        new = []
        for ev in self.det[rec.phase].step(rec.obs):
            obj = ev.args[0] if ev.args else None
            if ev.kind == "pick_up":
                obj = self._at_hand(ev.data.get("ee", rec.obs.ee_xyz)) or "unknown"
                self.holding[rec.phase] = obj
            elif ev.kind == "release":
                obj, self.holding[rec.phase] = self.holding[rec.phase], None
            new.append(Event(int(ev.t), rec.phase, ev.kind, obj, tuple(ev.args), dict(ev.data)))
        self.events += new
        return new

    def _at_hand(self, ee) -> str | None:
        ee, best = np.asarray(ee, float), None
        for oid, rec in self.tl.last_seen.items():
            if self.tl.classes.get(oid) in FIXED_CLASSES:
                continue
            d = float(np.linalg.norm(rec.obs.objects[oid].xyz - ee))
            if d <= self.grasp_r and (best is None or d < best[0]):
                best = (d, oid)
        return None if best is None else best[1]

    # ---- lazy -----------------------------------------------------------------------------------------------------
    def select(self, kind=None, phase=None, obj=None) -> list[Event]:
        kinds = None if kind is None else {kind} if isinstance(kind, str) else set(kind)
        return [e for e in self.events if (kinds is None or e.kind in kinds) and (phase is None or e.phase == phase)
                and (obj is None or e.obj == obj or obj in e.args)]

    def path(self, who: str = "ee", phase: str | None = None, clean: bool = True, min_piece: int = 3) -> Path:
        pieces, cur, dropped = [], [], []
        jump = "jump" if who == "ee" else f"obj_jump:{who}"
        for f in self.tl.phase_frames(phase):
            if who == "ee":
                xyz = np.asarray(f.obs.ee_xyz, float)
            else:
                o = f.obs.objects.get(who)
                xyz = None if o is None or not o.visible or o.xyz is None else np.asarray(o.xyz, float)
            if xyz is None:
                continue
            if clean and cur and (jump in f.flags or "phase_start" in f.flags):
                pieces.append(cur)
                cur = []
            cur.append((f.t, xyz))
        if cur:
            pieces.append(cur)
        if clean:  # a short piece after a jump is an orphan (e.g. one reset frame at the end of a demonstration)
            keep = [p for k, p in enumerate(pieces) if k == 0 or len(p) >= min_piece]
            dropped = [(t, "orphan after a jump") for k, p in enumerate(pieces) if k > 0 and len(p) < min_piece
                       for t, _ in p]
            pieces = keep
        return Path(who, [(np.array([t for t, _ in p], int), np.array([x for _, x in p], float)) for p in pieces],
                    dropped)

    def mean_xy(self, obj: str, phase: str | None = None) -> np.ndarray | None:
        pts = self.path(obj, phase, clean=False).pts
        return None if len(pts) == 0 else pts[:, :2].mean(axis=0)

    def arrivals(self, obj: str, place, radius: float = 0.03, phase: str | None = EXEC) -> list[int]:
        """Times at which `obj` enters the disc of `radius` (xy) around `place` (an object id or an xy); it has
        left again once it is beyond 1.5 x radius. An object that starts inside is not an arrival."""
        c = self.mean_xy(place, None) if isinstance(place, str) else np.asarray(place, float)[:2]
        if c is None:
            return []
        path, out, inside, seen_out = self.path(obj, phase, clean=False), [], False, False
        for t, p in zip(path.ts, path.pts):
            d = float(np.linalg.norm(p[:2] - c))
            if not inside and d < radius:
                inside = True
                if seen_out:
                    out.append(int(t))
            elif inside and d > 1.5 * radius:
                inside = False
            seen_out = seen_out or d > 1.5 * radius
        return out

    def lifts(self, phase: str | None = None, min_dz: float = 0.03, cls: str | None = None) -> list[Lift]:
        """Intervals in which an object is more than `min_dz` above its resting height (its lowest decile of z in
        the phase), oldest first. Independent of the gripper detectors."""
        out = []
        last_t = self.tl.now.t if self.tl.now is not None else -1
        for oid, c in self.tl.classes.items():
            if c in FIXED_CLASSES or (cls is not None and c != cls):
                continue
            p = self.path(oid, phase, clean=False)
            if len(p.pts) < 2:
                continue
            z, rest = p.pts[:, 2], float(np.percentile(p.pts[:, 2], 10))
            up, k0 = z > rest + min_dz, None
            for k, flag in enumerate(up):
                if flag and k0 is None:
                    k0 = k
                if k0 is not None and (not flag or k == len(up) - 1):
                    k1 = k if flag else k - 1
                    out.append(Lift(oid, int(p.ts[k0]), int(p.ts[k1]), float(z[k0:k1 + 1].max() - rest),
                                    bool(flag and int(p.ts[k1]) == last_t)))
                    k0 = None
        return sorted(out, key=lambda l: l.t0)

    def counts(self, ok_only: bool = True) -> Counter:
        return Counter(c.label for c in self.tl.commands if c.label is not None and (c.ok or not ok_only))

    def stalled(self) -> int:
        """How many of the latest commands in a row had the same label and made no progress (failed, or no frame
        recorded while they ran)."""
        n, label = 0, None
        for k, c in enumerate(reversed(self.tl.commands)):
            if c.result is None:
                continue
            dead = (not c.ok) or (c.n_frames == 0 and (k > 0 or self.tl.pending_no_time()))
            if not dead or (label is not None and c.label != label):
                break
            n, label = n + 1, c.label
        return n
