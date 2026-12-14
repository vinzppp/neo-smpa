"""When will a moving object reach a place for the n-th time? (ai/plans/pi05_exec.md, rule T1.)

Everything is measured on the observed positions: the line the object moves on, where it turned, how fast it goes,
when it crossed the place. Nothing is taken from a task's source (no period, no path length). Used by
primitives.run for a wait step in the modes with `evidence`.
"""
from __future__ import annotations

import numpy as np

from . import anchors

TURN_M = 3 * anchors.MOVE_M  # m: back from its farthest point by this much, the object has turned (3 x the perceived
#                              jitter of a still object, anchors.MOVE_M)
HOLD = 3  # frames over which the start is judged at rest (anchors.HOLD_FRAMES)
MOVER_M = 0.08  # m: a mover covered more than two object widths (2 x 0.04 m) on the table without being carried
ON_TABLE_Z = 0.05  # m: on the table: under the benchmark's line between on the table and lifted (is_obj_pickup)


def line(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a point, the unit direction) of the straight line through the positions (their main axis)."""
    mean = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - mean, full_matrices=False)
    return mean, vt[0]


def _cross(t, s, i: int, level: float) -> float:
    """The time between samples i-1 and i at which the line through them is at `level`."""
    d = s[i] - s[i - 1]
    return float(t[i]) if d == 0 else float(t[i - 1] + (t[i] - t[i - 1]) * min(1.0, max(0.0, (level - s[i - 1]) / d)))


def legs(t: np.ndarray, s: np.ndarray) -> tuple[list, int]:
    """(anchors, direction): anchors = [(time, s)] of the start and of every turn seen so far; direction = +1 / -1
    now, 0 while the object has not yet moved TURN_M from its start. A turn is seen once the object is back by
    TURN_M from its farthest point. It is dated half way between the two times the object was at one same place,
    going and coming (the mean over every place seen on both sides of the turn): the object slows down at a turn,
    so the farthest sample itself is not sharp."""
    idx, d, k = [0], 0, 0  # k: index of the farthest point of the current leg
    m = np.asarray(s, float).copy()  # turns are looked for on the median of HOLD samples: one outlier is no turn
    if len(m) >= HOLD:
        m[1:-1] = np.median(np.stack([m[:-2], m[1:-1], m[2:]]), axis=0)
    for i in range(1, len(m)):
        if d == 0:
            if abs(m[i] - m[0]) > TURN_M:
                d, k = (1 if m[i] > m[0] else -1), i
            continue
        if d * (m[i] - m[k]) > 0:
            k = i
        elif d * (m[k] - m[i]) > TURN_M:
            idx.append(k)
            d, k = -d, i
    out = [(float(t[0]), float(s[0]))]
    for j in range(1, len(idx)):
        k, a, b = idx[j], idx[j - 1], idx[j + 1] if j + 1 < len(idx) else len(s) - 1
        mids, far = [], 0.5 * TURN_M  # one estimate for each sample after the turn that is farther from it than
        for i in range(k + 1, b + 1):  # any before (an object that stands still adds none): half way between that
            if abs(s[k] - s[i]) <= far or abs(s[k] - s[i]) > abs(s[k] - s[a]):  # sample and the same place before
                continue
            far = abs(s[k] - s[i])
            going = next((g for g in range(k, a, -1) if (s[g - 1] - s[i]) * (s[g] - s[i]) <= 0), None)
            if going is not None:
                mids.append(0.5 * (_cross(t, s, going, s[i]) + float(t[i])))
        when = float(np.mean(mids)) if mids else float(t[k])
        out.append((when, float(s[k])))
    return out, d


def _start(t: np.ndarray, s: np.ndarray, turn: tuple) -> float | None:
    """When an object that started at an end of its path began to move, or None if it was already under way when
    first seen. An object leaves an end as it leaves a turn: it is TURN_M away from the end as long after it began
    as it is TURN_M back from a turn after that turn (`turn`: (time, s) of the first turn seen); call that time T.
    Seen TURN_M from its first place after less than half of T: it was under way (in the middle of a leg an object
    that slows down at its ends is several times faster). After more than twice T: it rested first, and began T
    before it was seen TURN_M away. In between: it began at the first frame (exact, where the other is a
    measurement of a slow stretch)."""
    t, s = np.asarray(t, float), np.asarray(s, float)
    out = next((i for i in range(1, len(s)) if abs(s[i] - s[0]) > TURN_M), None)
    k = next((i for i in range(len(t)) if t[i] >= turn[0]), None)
    back = None if k is None else next((i for i in range(max(k, 1), len(s)) if abs(s[i] - turn[1]) > TURN_M), None)
    if out is None or back is None:
        return None
    d = 1.0 if s[out] > s[0] else -1.0
    left = _cross(t, s, out, s[0] + d * TURN_M)
    takes = _cross(t, s, back, turn[1] + (1.0 if s[back] > turn[1] else -1.0) * TURN_M) - turn[0]
    if takes <= 0 or left - float(t[0]) < 0.5 * takes:
        return None
    return float(t[0]) if left - float(t[0]) <= 2 * takes else left - takes


def crossings(t: np.ndarray, s: np.ndarray, c: float) -> list[float]:
    """Times at which the object passed `c`: it goes from more than TURN_M on one side to more than TURN_M on the
    other (jitter on the place itself is one pass, not several); the time is where the samples cross `c` (the
    middle of the first and the last such crossing in between)."""
    out, side, signs = [], 0, []
    for i in range(len(s)):
        if i and (s[i - 1] - c) * (s[i] - c) <= 0 and s[i - 1] != s[i]:
            signs.append(_cross(t, s, i, c))
        now = 0 if abs(s[i] - c) <= TURN_M else (1 if s[i] > c else -1)
        if now:
            if side and now != side and signs:
                out.append(0.5 * (signs[0] + signs[-1]))
            side, signs = now, []
    return out


def nth_pass(t, xy, place, n: int) -> tuple[float | None, dict]:
    """(the time of the n-th pass over `place`: seen, or predicted; None while it cannot be told, facts for the log).

    The object goes to and fro on a line and need not move at an even speed, so nothing is extrapolated from a
    speed. What is used is that the way back is the way out reversed: the next pass comes as long after a turn as
    the last pass came before it. A turn not yet seen is one leg after the turn before it; a leg is the time
    between two turns seen, or, before the second turn, between the start and the first turn if the object started
    from rest (so at an end of its path). It needs one pass seen and the turn after it (seen, or placed by a leg).
    `place` None: not known (the middle of the path is not taken for it)."""
    t, xy = np.asarray(t, float), np.asarray(xy, float)
    facts = {"n": int(n), "frames": int(len(t))}
    if place is None or len(t) < 3 or float(np.ptp(xy, axis=0).max()) < MOVER_M:
        return None, facts
    origin, axis = line(xy)
    s = (xy - origin) @ axis
    c = float((np.asarray(place, float).reshape(-1)[:2] - origin) @ axis)
    seen = crossings(t, s, c)
    facts["passes"] = len(seen)
    if len(seen) >= n:
        return seen[n - 1], facts
    marks, d = legs(t, s)
    turns = [m[0] for m in marks[1:]]
    if not seen or not turns:
        return None, facts
    leg = float(np.mean(np.diff(turns))) if len(turns) > 1 else None
    if leg is None:
        began = _start(t, s, marks[1])  # it started at an end: the first leg is a whole one, from when it began
        leg = None if began is None else turns[0] - began
    facts.update(turns=[round(u, 1) for u in turns], leg=None if leg is None else round(leg, 1))
    last, k = seen[-1], len(seen)
    after = [u for u in turns if u > last]
    turn = after[0] if after else None if leg is None else turns[-1] + leg
    while turn is not None:
        last, k = 2 * turn - last, k + 1
        if k == n:
            facts["predicted"] = round(last, 1)
            return last, facts
        turn = None if leg is None else turn + leg
    return None, facts


def _tracks(mem) -> dict:
    """object id -> [N, 4] (t, x, y, z) of its sightings with a position, oldest first."""
    out: dict = {}
    for f in mem.frames():
        for k, o in f.obs.objects.items():
            if o.visible and o.xyz is not None and np.isfinite(np.asarray(o.xyz, float)).all():
                out.setdefault(k, []).append((f.t, *np.asarray(o.xyz, float).reshape(-1)[:3]))
    return {k: np.asarray(v, float) for k, v in out.items()}


def mover(mem, tracks: dict | None = None) -> str | None:
    """The one thing that moves by itself on the table: at table height (so not carried), over more than MOVER_M,
    smoothly (the median step between frames that follow each other at most anchors.FOLLOW_M: a track that jumps
    is a wrong match), and seen in at least half of the frames since it was first seen. None or several: None."""
    tracks = _tracks(mem) if tracks is None else tracks
    frames = mem.frames()
    found = []
    for k, v in tracks.items():
        if len(v) < 3 or float(np.median(v[:, 3])) >= ON_TABLE_Z or float(np.ptp(v[:, 1:3], axis=0).max()) <= MOVER_M:
            continue
        since = sum(1 for f in frames if f.t >= v[0, 0])
        near = np.diff(v[:, 0]) == 1
        steps = np.linalg.norm(np.diff(v[:, 1:3], axis=0), axis=1)[near]
        if len(v) >= 0.5 * since and len(steps) and float(np.median(steps)) <= anchors.FOLLOW_M:
            found.append(k)
    return found[0] if len(found) == 1 else None


def place(mem, moving: str, tracks: dict | None = None) -> str | None:
    """The still thing on the table that lies on the mover's line (within anchors.MERGE_M of it). Several: the one
    the detector calls a target. None, or still several: None."""
    tracks = _tracks(mem) if tracks is None else tracks
    if moving not in tracks:
        return None
    origin, axis = line(tracks[moving][:, 1:3])
    found = []
    for k, v in tracks.items():
        if k == moving or len(v) < anchors.TABLE_MIN_N or float(np.median(v[:, 3])) >= ON_TABLE_Z:
            continue
        centre = np.median(v[:, 1:3], axis=0)
        if float(np.median(np.linalg.norm(v[:, 1:3] - centre, axis=1))) > anchors.STILL_M:
            continue
        off = centre - origin
        if float(np.linalg.norm(off - (off @ axis) * axis)) <= anchors.MERGE_M:
            found.append(k)
    if len(found) > 1:
        found = [k for k in found if mem.cls(k) == "target"]
    return found[0] if len(found) == 1 else None


def event(mem, n: int) -> dict:
    """{"time": when the mover passes the place for the n-th time (None: not known), "mover": id, "place": id}."""
    tracks = _tracks(mem)
    moving = mover(mem, tracks)
    at = place(mem, moving, tracks) if moving is not None else None
    when = None
    if at is not None:
        v = tracks[moving]
        when, _ = nth_pass(v[:, 0], v[:, 1:3], np.median(tracks[at][:, 1:3], axis=0), n)
    return {"time": when, "mover": moving, "place": at}
