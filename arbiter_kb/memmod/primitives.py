"""Five task-agnostic memory primitives and one interpreter; a task is a recipe (data) that composes them.

P1 bind     which object plays which role: by goal colour, by extreme position, by the demo's grasp, by what hides
            a goal-coloured cube.
P2 locate   where a bound object is now: its last pixel (static objects), its last execution pixel (movable
            objects), or a position-only tracker through swaps.
P3 progress which recipe step comes next: a step pointer walked over the executed commands, with visits verified by
            the hand's final position and holds verified by the facts layer.
P4 replay   a step list read from the demo path (moves between places, side and rotation).
P5 timing   a wait step that ends when the environment refuses it.

Recipe keys (all data): labels {name: [[word, ...], ...]} (the first alternative found on the menu);
roles {name: {"bind": kind, ...}}; need [role, ...] (bound before any step, else "cannot tell");
steps [step | {"repeat": "goal_number", "body": [step, ...]} | {"replay": "demo_path"}];
hold {"verify": bool, "lift": "role" | "class"}. A step is {"do": label name, "role": role or absent,
"visit": radius (a move that counts only if the hand ends near the role), "wait": True (P5), "terminal": True,
"pre": [[check, {params}], ...], "done": [[check, {params}], ...]} (judged only with checks on; see CHECKS).
A {"replay": "demo_path", "done": [...]} gives its `done` to every move read from the demo path (checks on only).

`programs/prim/<Task>.py` holds the five recipes. Written to reproduce `programs/d1` decision for decision;
`scripts/sm_prim_check.py` checks that on recorded episodes.

Commit-once mode, run(mem, recipe, commit=True) (programs "prim1", module.MODES; ai/notes/prim_commit_once.md): roles
are bound once and kept; a colour role only to an object of the goal's colour; an extremes role is a 3D place on the
support plane (bound at the first decision after the robot's first grasp), a demo_grasp role is anchored at the
hand's releases (anchors.RepickMachine); a visit is judged once, when its command is first walked with the role
placed, and stored. The listed ambiguities (no or several candidates for a role, a new more extreme place, a pick
with no sighting near the anchor) are logged as events in mem.cache["events"], never resolved by rebinding.

Modes on top of commit (module.MODES; ai/plans/stage_monitor.md), set only through options(), never by a recipe:
places="flat" (prim1f, primc) also takes any flat, still track as a target place (anchors.flat_places); checks=True
(primc, recipes in programs/primc) judges each step's `pre` and `done` with the six CHECKS. Both are off by default,
and off they change nothing.
"""
from __future__ import annotations

import contextlib
import contextvars
import itertools

import numpy as np

from . import anchors, motion
from .api import TaskView


def _pt(p):
    return None if p is None else [int(round(float(p[0]))), int(round(float(p[1])))]


def label(mem, alternatives) -> str | None:
    for words in alternatives:
        found = mem.label(*words)
        if found:
            return found
    return None


# ---- P1 bind ----------------------------------------------------------------------------------------------------------
def _xy(mem, oid):
    xy = mem.mean_xy(oid)
    if xy is None:
        xy = mem.xyz(oid)
    return None if xy is None else np.asarray(xy, float).reshape(-1)[:2]


def bind_colour(mem, cls: str):
    colors = mem.goal_colors()
    objs = (mem.objects(cls=cls, color=colors[0]) if colors else []) or mem.objects(cls=cls)
    return objs[0] if objs else None


def bind_extremes(mem, cls: str):
    """{'right': obj with the smallest y, 'left': the largest} over objects with a position; None if fewer than 2."""
    pos = {o: xy for o in mem.objects(cls=cls) if (xy := _xy(mem, o)) is not None}
    if len(pos) < 2:
        return None, {}
    return {"right": min(pos, key=lambda k: pos[k][1]), "left": max(pos, key=lambda k: pos[k][1])}, pos


def bind_demo_grasp(mem, cls: str):
    """The object the demo picked: votes from grasp closings near it, pick-up events and the largest lift."""
    if "demo_grasp" in mem.cache:
        return mem.cache["demo_grasp"]
    demo = mem.frames("demo")
    by_t = {f.t: f for f in demo}
    votes = {}
    for e in mem.events("grip_close", phase="demo"):
        f, ee = by_t.get(e.t), (e.data.get("ee") if e.data else None)
        if f is None or ee is None:
            continue
        ee = np.asarray(ee, float)[:2]
        best, bd = None, None
        for oid, o in f.obs.objects.items():
            if not o.visible or o.xyz is None or str(o.cls).lower() != cls:
                continue
            d = float(np.linalg.norm(np.asarray(o.xyz, float)[:2] - ee))
            if bd is None or d < bd:
                best, bd = oid, d
        if best is not None and bd < 0.04:
            votes[best] = votes.get(best, 0.0) + 1.5
    for e in mem.events("pick_up", phase="demo"):
        if e.obj and e.obj != "unknown" and mem.cls(e.obj) == cls:
            votes[e.obj] = votes.get(e.obj, 0.0) + 1.0
    try:
        lifts = [lf for lf in mem.lifts(phase="demo") if mem.cls(lf.obj) == cls]
    except Exception:
        lifts = []
    if lifts:
        lo = max(lifts, key=lambda lf: lf.dz).obj
        votes[lo] = votes.get(lo, 0.0) + 1.0
    best = max(sorted(votes), key=lambda k: votes[k]) if votes else None
    if demo:
        mem.cache["demo_grasp"] = best
    return best


# ---- P2 locate --------------------------------------------------------------------------------------------------------
def where(mem, obj, static: bool):
    return _pt(mem.pixel(obj)) if static else _pt(mem.pixel(obj, "exec") or mem.pixel(obj))


def track_by_position(mem, cls: str, colour_cls: str = "cube"):
    """Containers tracked by position only (ids may be wrong), best one-to-one assignment per frame; each track gets
    the colour of the cube it covered in the demo. Incremental: mem.cache keeps the state."""
    c, frames = mem.cache, mem.frames()
    subset = _OPTIONS.get().get("tracker") == "subset"
    c.setdefault("tracks", None)
    c.setdefault("tracks_i", 0)
    tr, i = c["tracks"], c["tracks_i"]
    while i < len(frames):
        P = [(np.asarray(o.xyz, float)[:2], None if o.uv is None else [float(o.uv[1]), float(o.uv[0])], oid)
             for oid, o in frames[i].obs.objects.items()
             if o.visible and o.xyz is not None and str(o.cls).lower() == cls]
        i += 1
        if tr is None:
            if len(P) >= 2:
                tr = [{"xy": p[0], "uv": p[1], "id": p[2], "color": None, **({"last": i} if subset else {})}
                      for p in P]
                for col, cxy in (_colour_xys(mem, colour_cls) if subset else _colour_xy(mem, colour_cls).items()):
                    j = min(range(len(tr)), key=lambda k: np.linalg.norm(tr[k]["xy"] - cxy))
                    if np.linalg.norm(tr[j]["xy"] - cxy) < 0.06:
                        tr[j]["color"] = col
            continue
        if subset:
            _match_subset(tr, P, c, i)
            _colour_at_covering(mem, tr, frames[i - 1].obs, colour_cls, c, i)
            continue
        if not P or len(P) > len(tr):
            continue
        best = min(itertools.permutations(range(len(tr)), len(P)),
                   key=lambda perm: sum(float(np.linalg.norm(tr[perm[a]]["xy"] - P[a][0])) for a in range(len(P))))
        for a in range(len(P)):
            t = tr[best[a]]
            t["xy"] = P[a][0]
            if P[a][1] is not None:
                t["uv"] = P[a][1]
            t["id"] = P[a][2]
    c["tracks"], c["tracks_i"] = tr, i
    return tr or []


# ---- tracker="subset": ported from the branch claude/robomme-plus-8d27f8 (commits 3e26248, dbf1742, 9797a82), where it
# was written and reviewed; the plan named there is that branch's ai/plans/robomme_plus.md
EXACT_MAX = 6  # tracker="subset": exhaustive matching up to this many tracks (6! = 720 orders); greedy above
NEW_TRACK_FRAMES = 3  # an unmatched detection seen this many frames running, at one place, becomes a track
NEW_TRACK_M = 0.03  # "at one place": within the follow distance of a moving object (anchors.FOLLOW_M)
SWAP_STEP_M = 0.12  # E20: a container moves at most this far per frame; above the largest per-frame step the old
#   tracker matched on the original train 60-64 VideoUnmaskSwap episodes (max 0.109 m, p99 0.046 m)
SWAP_SPAN_M = 0.31  # E20: the gate's cap: 1.1 x the largest distance between two positions of one container over an
#   original train 60-64 episode (0.279 m); scripts/memory_checks/vus_container_motion.py measures both


def _gates(tr, i) -> np.ndarray:
    """E20: how far a track may be from the position where it was last matched: SWAP_STEP_M per frame since then,
    at most SWAP_SPAN_M (no container moves farther over a whole episode). A track matched every frame has a gate of
    SWAP_STEP_M; the cap acts only for a track that was not matched for several frames."""
    return np.minimum(SWAP_STEP_M * np.array([max(1, i - t.get("last", i - 1)) for t in tr], float), SWAP_SPAN_M)


def _match_subset(tr, P, c, i: int) -> None:
    """tracker="subset" (plan section 9, item 3): one-to-one matching of tracks and detections in which either side
    may be left over: a false detection is left unmatched instead of freezing the frame, an unseen track keeps its
    place. A pair farther apart than the track's gate (_gates) is never matched. Exhaustive over the smaller side
    when the larger has at most EXACT_MAX, else greedy by distance. `i`: the frame's index (1-based)."""
    if not P:  # no detection in this frame: a run of unmatched detections (new tracks) is broken
        c["unmatched"] = []
        return
    D = np.array([[float(np.linalg.norm(t["xy"] - p[0])) for p in P] for t in tr])
    ok = D <= _gates(tr, i)[:, None]
    D = np.where(ok, D, 1e6)  # a pair beyond its gate is chosen only when nothing else fits, then dropped below
    pairs = []
    if max(len(tr), len(P)) <= EXACT_MAX:
        if len(P) <= len(tr):
            best = min(itertools.permutations(range(len(tr)), len(P)), key=lambda q: sum(D[q[a], a] for a in range(len(P))))
            pairs = [(best[a], a) for a in range(len(P))]
        else:
            best = min(itertools.permutations(range(len(P)), len(tr)), key=lambda q: sum(D[k, q[k]] for k in range(len(tr))))
            pairs = [(k, best[k]) for k in range(len(tr))]
    else:
        used_t, used_p = set(), set()
        for k, a in sorted(np.ndindex(D.shape), key=lambda ka: D[ka]):
            if k not in used_t and a not in used_p:
                pairs.append((k, a))
                used_t.add(k)
                used_p.add(a)
    pairs = [(k, a) for k, a in pairs if ok[k, a]]
    for k, a in pairs:
        t = tr[k]
        t["last"] = i
        t["xy"] = P[a][0]
        if P[a][1] is not None:
            t["uv"] = P[a][1]
        t["id"] = P[a][2]
    left = [P[a] for a in range(len(P)) if a not in {a for _, a in pairs}]
    seen = c.get("unmatched", [])
    now = []
    for p in left:  # a new track only after NEW_TRACK_FRAMES frames in a row at one place
        prev = next((n for xy, n in seen if np.linalg.norm(xy - p[0]) < NEW_TRACK_M), 0)
        if prev + 1 >= NEW_TRACK_FRAMES:
            tr.append({"xy": p[0], "uv": p[1], "id": p[2], "color": None, "last": i})
        else:
            now.append((p[0], prev + 1))
    c["unmatched"] = now


def _colour_at_covering(mem, tr, obs, colour_cls: str, c, i: int) -> None:
    """new1 (tracker="subset"): a track without a colour takes the colour of a cube that was last seen within
    NEW_TRACK_M of it and has not been seen for NEW_TRACK_FRAMES frames (the container now stands on it). Written
    once; each cube gives its colour once."""
    seen = c.setdefault("cube_seen", {})  # cube id -> (xy, frame index)
    for oid, o in obs.objects.items():
        if o.visible and o.xyz is not None and str(o.cls).lower() == colour_cls:
            seen[oid] = (np.asarray(o.xyz, float)[:2], i)
    given = c.setdefault("cube_given", set())
    free = [t for t in tr if t["color"] is None]
    if not free:
        return
    colours = None
    for oid, (xy, last) in seen.items():
        if oid in given or i - last < NEW_TRACK_FRAMES:
            continue
        t = min(free, key=lambda t: np.linalg.norm(t["xy"] - xy))
        if np.linalg.norm(t["xy"] - xy) < NEW_TRACK_M:
            if colours is None:
                colours = {d.get("id"): d.get("color") for d in mem.inventory()}
            if colours.get(oid):
                t["color"] = colours[oid]
                given.add(oid)
                free = [f for f in free if f is not t]
                if not free:
                    return


def _colour_xys(mem, cls) -> list:
    """(colour, xy) of every object of `cls` with a colour: several objects can share one (tracker="subset")."""
    res = []
    for obj in mem.objects(cls=cls):
        col = next((d.get("color") for d in reversed(mem.inventory()) if d.get("id") == obj), None)
        xy = mem.mean_xy(obj, "demo")
        if xy is None:
            xy = mem.mean_xy(obj)
        if col and xy is not None:
            res.append((col, np.asarray(xy, float).reshape(-1)[:2]))
    return res


def _colour_xy(mem, cls):
    res = {}
    for obj in mem.objects(cls=cls):
        col = next((d.get("color") for d in reversed(mem.inventory()) if d.get("id") == obj), None)
        xy = mem.mean_xy(obj, "demo")
        if xy is None:
            xy = mem.mean_xy(obj)
        if col and xy is not None:
            res[col] = np.asarray(xy, float).reshape(-1)[:2]
    return res


def locate_hider(mem, colour, cls: str, pick_label):
    """(point, confidence, alternatives) of the container hiding the `colour` cube: the position tracker, checked
    against the belief provider's Inside answer."""
    mine = [t for t in track_by_position(mem, cls) if t["color"] == colour]
    bel = {}
    for cube in mem.objects(cls="cube", color=colour):
        try:
            a = mem.belief("Inside", cube)
        except Exception:
            continue
        if a is None:
            continue
        if a.probs:
            for k, v in a.probs.items():
                if k and mem.cls(k) == cls:
                    bel[k] = bel.get(k, 0.0) + float(v)
        elif a.value and mem.cls(a.value) == cls:
            bel[a.value] = bel.get(a.value, 0.0) + float(a.conf)
    bel_best = max(bel, key=lambda k: bel[k]) if bel else None
    if mine:
        t = mine[0]
        point = _pt(t["uv"]) if t["uv"] is not None else _pt(mem.pixel(t["id"]))
        if bel_best is None or bel_best == t["id"]:
            return point, 0.95 if bel_best else 0.85, []
        return point, 0.75, [(pick_label, _pt(mem.pixel(bel_best)), 0.25)]
    if bel_best is not None:
        return _pt(mem.pixel(bel_best)), 0.6, []
    return None, 0.0, []


# ---- P4 replay --------------------------------------------------------------------------------------------------------
def _signed_area(seg):
    x, y = seg[:, 0], seg[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _places(mem, start_xy, cls):
    raw = []
    for oid in mem.objects():
        if (mem.cls(oid) or "").lower() != cls:
            continue
        xy = mem.mean_xy(oid, "demo")
        if xy is None:
            xy = mem.mean_xy(oid)
        if xy is not None:
            raw.append(np.asarray(xy, float).reshape(-1)[:2])
    if start_xy is not None:
        raw.append(np.asarray(start_xy, float)[:2])
    out = []
    for p in raw:
        if all(np.linalg.norm(p - q) > 0.02 for q in out):
            out.append(p)
    return out


def demo_path_moves(mem, cls: str = "target", r_visit: float = 0.03, to: bool = False):
    """The demo hand path cut into moves between places (targets and the start): side of the next place and the
    rotation sense of the swept area. Falls back to cutting at stops. to=True (checks on): each move between places
    also gets "to", the index of its place in mem.cache["route_places"] (for K3); with stream so does each move cut
    at stops, its place being where the demo hand stopped (STREAM_SAME_PLACE_M)."""
    if "path_moves" in mem.cache:
        return mem.cache["path_moves"]
    if not mem.frames("demo"):
        return []
    try:
        path = mem.path("ee", phase="demo")
    except Exception:
        return []
    moves = []
    pieces = [(np.asarray(ts), np.asarray(pts, float)) for ts, pts in path.pieces if len(ts) >= 5]
    if pieces:
        ts, pts = max(pieces, key=lambda q: len(q[0]))
        xy = pts[:, :2]
        places = _places(mem, xy[0], cls)
        if len(places) >= 2:
            P = np.array(places)
            d = np.linalg.norm(xy[:, None, :] - P[None, :, :], axis=2)
            near = np.where(d.min(axis=1) < r_visit, d.argmin(axis=1), -1)
            visits = []
            for i, n in enumerate(near):
                if n < 0:
                    continue
                if visits and visits[-1][0] == n:
                    visits[-1][2] = i
                else:
                    visits.append([int(n), i, i])
            for a, b in zip(visits, visits[1:]):
                seg = np.vstack([P[a[0]][None, :], xy[a[2]:b[1] + 1], P[b[0]][None, :]])
                area = _signed_area(seg)
                moves.append({"side": "left" if P[b[0]][1] - P[a[0]][1] > 0 else "right",
                              "rot": "ccw" if area > 0 else "cw", "area": abs(area), **({"to": int(b[0])} if to else {})})
            if to:
                mem.cache["route_places"] = P
    if not moves:
        try:
            segs = path.segments(by="stops")
        except Exception:
            segs = []
        stops = []  # (start xy, end xy) of each move kept
        for s in segs:
            try:
                r, dy = s.rotation(), float(s.dy)
            except Exception:
                continue
            if abs(dy) < 0.05:
                continue
            pts = np.asarray(s.pts, float)
            moves.append({"side": "left" if dy > 0 else "right", "rot": "ccw" if r > 0 else "cw",
                          "area": abs(_signed_area(pts[:, :2])) if r != 0 else 0.0})
            stops.append((pts[0, :2], pts[-1, :2]))
        if to and moves and _stream():  # no places were seen: a move ends where the demo hand stopped
            P = [stops[0][0]]  # the start is a place too
            for m, (_, end) in zip(moves, stops):
                near = [k for k, q in enumerate(P) if np.linalg.norm(end - q) < STREAM_SAME_PLACE_M]
                m["to"] = near[0] if near else len(P)
                if not near:
                    P.append(end)
            mem.cache["route_places"], mem.cache["route_stops"] = np.array(P), True
    mem.cache["path_moves"] = moves
    return moves


def route_labels(mem) -> dict:
    out = {}
    for o in mem.menu():
        a = str(o.get("action", "")).lower()
        side = "left" if "left" in a else ("right" if "right" in a else None)
        rot = "ccw" if any(w in a for w in ("counterclockwise", "counter-clockwise", "anticlockwise")) else (
            "cw" if "clockwise" in a else None)
        if side and rot and (side, rot) not in out:
            out[(side, rot)] = o.get("label")
    return out


# ---- P3 progress, P5 timing and the interpreter ----------------------------------------------------------------------
def _expand(mem, steps, checks: bool = False) -> list:
    flat = []
    for s in steps:
        if "repeat" in s:
            n = max(1, int(mem.goal_number(1))) if s["repeat"] == "goal_number" else int(s["repeat"])
            flat += _expand(mem, s["body"], checks) * n
        elif s.get("replay") == "demo_path":
            routes = route_labels(mem)
            for m in demo_path_moves(mem, to=checks):
                other = routes.get((m["side"], "cw" if m["rot"] == "ccw" else "ccw"))
                flat.append({"route": routes.get((m["side"], m["rot"])), "alt": other, "small": m["area"] < 2e-4,
                             **({"to": m["to"], "done": s["done"]} if "done" in s and "to" in m else {})})
        else:
            flat.append(s)
    return flat


def _visited(mem, c, role, places: dict, objs: dict, radius: float) -> bool:
    """P3: a move counts as a visit to `role` if the hand ended within `radius` of it and nearer to it than to any
    other place of the recipe (stream: see primitives.run); without frames, if the point selected it."""
    fr = mem.frames_of(c)
    if fr:
        ee = np.asarray(fr[-1].obs.ee_xyz, float)[:2]
        best = min(places, key=lambda k: np.linalg.norm(ee - places[k]))
        if _strict():  # the benchmark's rule on any frame of the slice, and the hand no longer on its way there
            return role in places and _closed_in(fr, places[role]) and any(
                np.linalg.norm(np.asarray(f.obs.ee_xyz, float)[:2] - places[role]) <= STREAM_VISIT_M
                and float(f.obs.ee_xyz[2]) < STREAM_CARRY_Z for f in fr)
        return best == role and np.linalg.norm(ee - places[best]) < radius
    return c.obj is not None and c.obj == objs.get(role)


def _event(mem, kind: str, **detail) -> None:
    mem.cache.setdefault("events", []).append({"t": mem.now(), "decision": len(mem.commands()), "kind": kind,
                                               **detail})


def _new_frames(mem, key: str) -> list:
    """FrameObs not yet seen by the incremental consumer `key` (its position is kept in mem.cache)."""
    frames = mem.frames()
    i = mem.cache.get(key, 0)
    mem.cache[key] = len(frames)
    return [f.obs for f in frames[i:]]


def bind_once(mem, recipe, flat: bool = False, geometry: bool = False) -> tuple[dict, dict, bool]:
    """P1 in commit mode: (bound, places, ready). A role, once bound, is never changed. `ready` is False while an
    extremes role still waits for its binding event (the robot's first grasp). `flat`: extremes places by the
    semantics rule too (anchors.flat_places). `geometry`: a demo_grasp role is followed by detections of any class
    and its profile carries `stale` (anchors.RepickMachine(geometry=True))."""
    c = mem.cache
    bound, places, ready = c.setdefault("bound", {}), c.setdefault("places", {}), True
    for name, spec in recipe.get("roles", {}).items():
        if spec["bind"] == "colour":
            if bound.get(name) is None:  # the goal's colour only: no fallback to an object of another colour
                colors = mem.goal_colors()
                objs = mem.objects(cls=spec["cls"], color=colors[0]) if colors else mem.objects(cls=spec["cls"])
                if len(objs) > 1:
                    _event(mem, "bind_ambiguous", role=name, n=len(objs))
                elif not objs and name not in c.setdefault("missing", set()):  # tried again at the next decision
                    c["missing"].add(name)
                    _event(mem, "bind_missing", role=name, n=0)
                bound[name] = objs[0] if objs else None
        elif spec["bind"] == "extremes":
            ready = _bind_places(mem, spec, flat) and ready
        elif spec["bind"] == "demo_grasp":
            if "anchor" not in c:
                c["anchor"] = anchors.RepickMachine(1, follow=True, project=True, eligible=True,
                                                    **({"geometry": True} if geometry else {}))
            m = c["anchor"]
            for f in _new_frames(mem, "anchor_i"):
                m.step(f)
            if m.est is None:
                bound[name] = None
                continue
            bound[name] = {"cls": spec["cls"], "xy": m.est.copy(), "px": m.pick_point()[0],
                           "unsure": m.last_det is None or not m.last_det[2],  # no sighting near the anchor yet
                           "lost": m.lost, "last_seen": m.last_seen}
            if geometry:
                bound[name]["stale"] = m.stale
            places[name] = m.est.copy()
    return bound, places, ready


def _bind_places(mem, spec, flat: bool = False) -> bool:
    """Extremes on 3D places: bound at the first decision after the robot's first grasp, then kept. Later places
    are watched: one more extreme than a bound side is an event, not a rebinding."""
    c, cls, sides = mem.cache, spec["cls"], spec["sides"]
    frames = [f.obs for f in mem.frames()]
    if "z_table" not in c:
        z = anchors.support_z(frames)
        if z is None:
            return False
        c["z_table"] = z
    cl = anchors.flat_places(frames, c["z_table"], cls) if flat else \
        anchors.table_clusters(frames, cls, c["z_table"] + anchors.TABLE_DZ)
    if flat and _evidence():  # R1: places with the class and the geometry first; geometry alone only fills the gap
        both = anchors.table_clusters(frames, cls, c["z_table"] + anchors.TABLE_DZ)
        cl = both if len(both) >= len(sides) else cl
    bound = c["bound"]
    if not any(s in bound for s in sides):  # the binding event
        if len(cl) < 2:  # cannot tell yet; tried again at the next decision (logged when the count changes)
            if c.get("missing_n") != len(cl):
                c["missing_n"] = len(cl)
                _event(mem, "bind_missing", role=cls, n=len(cl))
            return True
        if len(cl) > 2:
            _event(mem, "bind_ambiguous", role=cls, n=len(cl), ys=[round(float(p[0][1]), 3) for p in cl])
        for s, (xy, px) in anchors.extremes(cl).items():
            if s in sides:
                bound[s] = {"cls": cls, "xy": xy, "px": px}
                c["places"][s] = xy
        return True
    held = [bound[s] for s in sides if bound.get(s) is not None]
    seen = c.setdefault("seen_new", [])
    for xy, _ in cl:
        if all(np.linalg.norm(xy - b["xy"]) > anchors.MERGE_M for b in held) \
                and all(np.linalg.norm(xy - q) > anchors.MERGE_M for q in seen):
            seen.append(xy)
            ys = [float(b["xy"][1]) for b in held]
            if ys and (xy[1] > max(ys) or xy[1] < min(ys)):
                _event(mem, "new_candidate", role=cls, xy=[round(float(v), 3) for v in xy])
    return True


_OPTIONS = contextvars.ContextVar("run_options", default={})


@contextlib.contextmanager
def options(**keywords):
    """The mode switches for run(), set by module.load_program around a recipe's view(): places ("flat" or None),
    checks (bool) and follow ("geometry" or None: bind_once). The only way to set them: a recipe cannot. A program
    file that sets some itself (programs/rci) keeps the ones a mode set around it."""
    token = _OPTIONS.set({**_OPTIONS.get(), **keywords})  # nested: the inner keywords added to the outer ones
    try:
        yield
    finally:
        _OPTIONS.reset(token)


def run(mem, recipe, commit: bool = False) -> TaskView:
    """Switches (options()): places None (the target places of the role's semantics only) or "flat" (also any flat,
    still track: anchors.flat_places; commit mode only); checks: judge the steps' `pre` and `done` (CHECKS); off, they
    are ignored; stream: the commands are short slices of one continuous motion (an executor that is asked again
    every few steps and never stops by itself: stress/pi05_episode.py), not whole motions. With stream a step is
    passed only by its `done` check, judged on the last frame of every slice that recorded frames: a step without
    one (the final step; a demo-path move read without its place, logged once as "stream_no_done") is given until
    the episode ends, a failed `done` is not counted towards REDO_MAX, a demo-path move passes only when the hand is
    on some frame of the slice within STREAM_ROUTE_M of its place and under STREAM_ROUTE_Z (a visit: the same with
    STREAM_VISIT_M and STREAM_CARRY_Z, and no longer closing in at the slice's end), the checks K1 and K3 use the STREAM_*
    thresholds below, a step given for the STREAM_STEP_SLICES slices of its kind is judged by the
    least definitions from then on, a held object that leaves the hand (_lost; tables with hold.verify) is picked up
    again before step i goes on (instead of the hold block below), and a step's `pre` is not judged
    again once a slice of the step has failed its `done` (a visit step fails its visit first, so its `pre` is judged
    at every slice)."""
    opts = _OPTIONS.get()
    flat, checks, geometry = opts.get("places") == "flat", bool(opts.get("checks")), opts.get("follow") == "geometry"
    stream = bool(opts.get("stream"))
    labs = {k: label(mem, v) for k, v in recipe["labels"].items()}
    route_set = set(route_labels(mem).values())
    bound, places, ready = {}, {}, True  # places: xy of the visit roles
    if commit:
        bound, places, ready = bind_once(mem, recipe, flat, geometry)
    for name, spec in ({} if commit else recipe.get("roles", {})).items():  # P1 at every decision except lazy roles
        if spec["bind"] == "colour":
            bound[name] = bind_colour(mem, spec["cls"])
        elif spec["bind"] == "extremes":
            ext, pos = bind_extremes(mem, spec["cls"])
            for side in spec["sides"]:
                bound[side] = None if ext is None else ext[side]
                if ext is not None:
                    places[side] = pos[ext[side]]
        elif spec["bind"] == "demo_grasp":
            bound[name] = bind_demo_grasp(mem, spec["cls"])
    if ready and any(bound.get(r) is None for r in recipe.get("need", [])) and not _evidence():  # U1: said, not ended
        return TaskView(state=["cannot bind the roles " + ", ".join(recipe["need"])], choice=None, confidence=0.0,
                        why="roles not found")
    steps = _expand(mem, recipe["steps"], checks)
    if not steps:
        return TaskView(state=["no steps could be read"], choice=None, confidence=0.0, why="no steps")
    terminal = {labs[s["do"]] for s in steps if s.get("terminal")}
    if checks:
        _validate(steps)

    # P3: walk the executed commands through the step list
    i, hold_role, achieved, failed = 0, None, 0, 0  # failed: commands that walked step i and failed its `done`
    ok = mem.commands(ok_only=True)
    verdicts = mem.cache.setdefault("verdicts", {}) if commit or checks else None
    # stream: given = slices given to step i (or to the pick-again) without passing it; lost = the held object is gone
    given, lost, strict_verdicts = 0, False, verdicts
    began: dict = {}  # T2: step -> the first command given for it
    watch = stream and recipe.get("hold", {}).get("verify")
    for c in ok:
        if c.label in terminal and not stream:
            return TaskView(state=["the final step is done"], choice=None, confidence=0.2, why="all steps done")
        if i >= len(steps):
            continue
        if stream and _timed():  # T1: a wait that ended (latched below) is over for the commands that began after it
            while i < len(steps) and steps[i].get("wait") and i in mem.cache.get("wait_over", {}) \
                    and mem.frames_of(c) and mem.frames_of(c)[0].t >= mem.cache["wait_over"][i]:
                i, given = i + 1, 0
            if i >= len(steps):
                continue
        s, least = steps[i], False
        if stream:  # past its STREAM_STEP_SLICES the step is judged by the least definitions, stored apart
            kind = "pick" if lost else "route" if "route" in s else s.get("do")
            least = given >= STREAM_STEP_SLICES.get(kind, float("inf")) and (
                lost or bool(s.get("done")) or "visit" in s)  # a step that no check can pass has no limit
            verdicts = mem.cache.setdefault("verdicts_least", {}) if least and strict_verdicts is not None \
                else strict_verdicts
            if least and ("step_limit", i, lost) not in mem.cache.setdefault("pre_logged", set()):
                mem.cache["pre_logged"].add(("step_limit", i, lost))
                _event(mem, "stream_step_limit", step=i, step_kind=kind, pick_again=lost)
            if watch and hold_role is not None and s.get("do") in ("move", "put"):
                if not lost and _lost(mem, c, s["do"] == "move"):
                    lost, given = True, 0
                    if ("lost", c.index) not in mem.cache.setdefault("pre_logged", set()):  # run() walks c again
                        mem.cache["pre_logged"].add(("lost", c.index))
                        _event(mem, "stream_object_lost", step=i, command=c.index)
                    continue
                if lost:  # the pick-again: the same K1 as a pick step, then back to step i
                    with _least(least):
                        again = c.label == labs["pick"] and bool(mem.frames_of(c)) and _grasped(mem, c, s, places, bound)
                    lost, given = not again, 0 if again else given + 1
                    continue
            given += 1
        with _least(least):
            if "route" in s:
                hit = c.label in route_set
            elif s.get("wait"):
                hit = False  # P5: a wait ends only when refused (below)
            elif "visit" in s:
                if commit:  # judged once, at the first walk with the role placed; never judged again
                    key = (c.index, s["role"])
                    if key not in verdicts and s["role"] in places:
                        verdicts[key] = _visited(mem, c, s["role"], places, bound, s["visit"])
                    hit = c.label == labs[s["do"]] and verdicts.get(key, False)
                else:
                    hit = c.label == labs[s["do"]] and _visited(mem, c, s["role"], places, bound, s["visit"])
            else:
                hit = c.label == labs[s["do"]]
            if hit and stream and not mem.frames_of(c):
                hit = False  # a slice that recorded no frame shows nothing: it cannot pass a step
            if hit and checks and s.get("done"):
                # a demo-path move is judged against its own move only and passes even if it fails (logged): giving it
                # again cannot undo the hand's path, and the next route command would be judged against the same move
                hit = _done(mem, c, i, s, places, bound, verdicts) or ("route" in s and not stream)
                failed += verdicts.get((c.index, i)) is False and not hit
            elif hit and stream:
                # no `done` to judge: the step cannot be passed, it is given until the episode ends. T2 (timed): a
                # step that is not the last one is over when the hand has come to rest at the slice's end
                hit = _timed() and not s.get("terminal") and _rest(mem, c, began.setdefault(i, c))
                if not hit and not s.get("terminal") \
                        and ("stream_no_done", i) not in mem.cache.setdefault("pre_logged", set()):
                    mem.cache["pre_logged"].add(("stream_no_done", i))
                    _event(mem, "stream_no_done", step=i)
        verdicts = strict_verdicts
        if hit:
            failed = given = 0
            if s.get("do") == "pick":
                hold_role, achieved = s.get("role"), 0
            elif s.get("do") == "put":
                hold_role = None
            else:
                achieved += 1
            i += 1
    cmds = mem.commands()
    while i < len(steps) and steps[i].get("wait") and cmds and cmds[-1].label == labs[steps[i]["do"]] \
            and not cmds[-1].ok:  # P5: refused by the environment: the wait is over
        i += 1
    if stream and _timed():  # T1: a wait ends `lead` steps before the event the goal names
        mem.cache.pop("wait_until", None)
        over = mem.cache.setdefault("wait_over", {})
        while i < len(steps) and steps[i].get("wait"):
            if i not in over:
                mem.cache["event"] = ev = motion.event(mem, mem.goal_ordinal())
                due = None if ev["time"] is None else ev["time"] - float(_OPTIONS.get().get("lead", 0))
                if due is None or not mem.frames() or mem.frames()[-1].t < due:
                    mem.cache["wait_until"] = due
                    break
                over[i] = due
                _event(mem, "timed_wait_over", step=i, due=due, **{k: ev[k] for k in ("time", "mover", "place")})
            i += 1
    if i >= len(steps):
        return TaskView(state=["all steps done"], choice=None, confidence=0.3, why="all steps done")
    s = steps[i]
    n_done = f"step {i + 1} of {len(steps)}"
    if failed >= REDO_MAX and not stream:  # giving the step again did not help: say so and stop, do not repeat it to the budget
        if ("redo", i) not in mem.cache.setdefault("pre_logged", set()):
            mem.cache["pre_logged"].add(("redo", i))
            _event(mem, "redo_limit", step=i, failed=failed)
        return TaskView(state=[n_done, f"the step failed its check {failed} times"], choice=None, confidence=0.0,
                        why="blocked by a check")

    # holds: a step inside a hold needs the object still held
    hold = recipe.get("hold", {})
    if lost:  # stream: the object left the hand (_lost): pick it up again, then go on with step i
        alt = (labs[s["do"]], _point(mem, s, bound), 0.3)
        return TaskView(state=[n_done, "the object seems not held"], choice=labs["pick"],
                        point=_point(mem, {"do": "pick", "role": hold_role}, bound), confidence=0.6,
                        why="pick it up again", alternatives=[alt])
    if hold.get("verify") and hold_role is not None and s.get("do") in ("move", "put") and not stream:
        if hold.get("lift") == "role":
            lift_on = any(lf.ongoing and lf.obj == bound.get(hold_role) for lf in mem.lifts(phase="exec"))
        else:
            cls = _cls(mem, bound.get(hold_role)) if bound.get(hold_role) else None
            lift_on = any(lf.ongoing for lf in mem.lifts(phase="exec") if mem.cls(lf.obj) == cls)
        if mem.held("exec") is None and not lift_on:
            if s["do"] == "put" and achieved > 0:  # released after doing its work: the put is done
                i += 1
                if i >= len(steps):
                    return TaskView(state=["all steps done"], choice=None, confidence=0.3, why="all steps done")
                s = steps[i]
            else:  # the grasp failed or was lost: pick again; the step it was trying is the alternative
                alt = (labs[s["do"]], _point(mem, s, bound), 0.3)
                return TaskView(state=[n_done, "the object seems not held"], choice=labs["pick"],
                                point=_point(mem, {"do": "pick", "role": hold_role}, bound), confidence=0.6,
                                why="pick it up again", alternatives=[alt])
    if checks and s.get("pre") and not (stream and failed):  # stream: not while the step is under way
        blocked = _pre(mem, i, s, bound)
        if blocked and _evidence() and s.get("role") is not None:  # U1: the step is given without a point
            return TaskView(state=[n_done, f"check {blocked} failed"], choice=labs[s["do"]], confidence=0.3,
                            why=f"{s['do']} {s['role']}")
        if blocked:
            return TaskView(state=[n_done, f"check {blocked} failed"], choice=None, confidence=0.0,
                            why="blocked by a check")
    if "route" in s:
        alts = [(s["alt"], None, 0.2)] if s["alt"] else []
        return TaskView(state=[n_done], choice=s["route"], confidence=0.5 if s["small"] else 0.9,
                        why=f"move {i + 1} of the demo path", alternatives=alts)
    role = s.get("role")
    if role is None:
        point = None
        if stream and _timed() and i and steps[i - 1].get("wait"):  # the step after a timed wait acts on the
            at = (mem.cache.get("event") or {}).get("place")  # event: its point is the event's place
            point = mem.pixel(at) if at is not None else None
        return TaskView(state=[n_done], choice=labs[s["do"]], point=point, confidence=0.92, why=s["do"])
    spec = recipe["roles"].get(role, {})
    if spec.get("bind") == "hider":  # lazy: evaluated only when a step needs it (the tracker is incremental)
        colours = list(dict.fromkeys(mem.goal_colors()))
        k = spec["index"]
        if k >= len(colours):
            return TaskView(state=[n_done], choice=None, confidence=0.0, why="no such colour in the goal")
        point, conf, alts = locate_hider(mem, colours[k], spec["cls"], labs[s["do"]])
        if point is None and _evidence():  # U1
            return TaskView(state=[n_done, "hiding container unknown"], choice=labs[s["do"]], confidence=0.3,
                            why=s["do"])
        if point is None:
            return TaskView(state=[n_done], choice=None, confidence=0.0, why="hiding container unknown")
        return TaskView(state=[n_done], choice=labs[s["do"]], point=point, confidence=conf, why=s["do"],
                        alternatives=alts)
    if bound.get(role) is None and _evidence():  # U1: said (no point), not ended
        return TaskView(state=[n_done, f"role {role} not bound"], choice=labs[s["do"]], confidence=0.3,
                        why=f"{s['do']} {role}")
    if bound.get(role) is None:
        return TaskView(state=[n_done, f"role {role} not bound"], choice=None, confidence=0.0, why="role unknown")
    if isinstance(bound[role], dict):  # commit mode: a 3D profile
        mem.cache["est"] = (len(mem.commands()), role, bound[role]["xy"])  # (decision, role, xy): for scoring
        if bound[role].get("unsure") and s.get("do") == "pick":
            _event(mem, "pick_unsure", role=role)
        if bound[role].get("lost") is not None and s.get("do") == "pick":  # logged only: nothing acts on it yet
            _event(mem, "track_lost", role=role, since=bound[role]["lost"], last_seen=bound[role]["last_seen"])
        if bound[role].get("stale") is not None and s.get("do") == "pick":  # logged only: the pick is still given
            _event(mem, "track_stale", role=role, last_seen=bound[role]["stale"])
    return TaskView(state=[n_done], choice=labs[s["do"]], point=_point(mem, s, bound), confidence=0.9,
                    why=f"{s['do']} {role}")


# ---- checks: a step's `pre` (judged on the latest frame before the step is given) and `done` (judged once on the
# last frame of the command that walked the step, then stored in mem.cache["verdicts"] under (command index, step
# index)). Design: ai/plans/stage_monitor.md sections 2-4. Whether a failed check blocks (NEXT empty) or lets the
# step pass (given anyway; for `done`: the step is not passed, so it is given again) is fixed here, not in a recipe.
# Every failure is an event "check_<K>_<block|pass>". A check returns True, False, or None (cannot be judged yet).
def _grasped(mem, c, s, places, bound, **_):
    """K1 (pass). With `stream` the second half is replaced: the hand STREAM_LIFT_M above its lowest height in the
    current closed run, and (strict) the width on those frames inside STREAM_HELD_W. Checks: the gripper width in GRIP_CLOSED on the HOLD_FRAMES frames of the stream ending at the
    command's last frame (a command may record fewer frames than that), and an object lifted (facts layer, dz >= 0.03
    m) at that frame or held now (when that frame is now). The second half adds almost nothing: mem.held() is
    "unknown" (not None) whenever the gripper closed on something it cannot identify, so at the latest frame K1 is
    about "HOLD_FRAMES frames with the width in the band". Cannot check which object is held, that the closed width is
    an object and not a near-closed empty gripper inside the band, nor a slip after that frame. The 3 frames have no
    physical basis; 0.03 m: source unchecked."""
    fr = mem.frames_of(c)
    if not fr:
        return True  # no frame recorded while it ran: nothing to judge, as prim1
    j = fr[-1].i
    last = mem.frames()[max(0, j + 1 - anchors.HOLD_FRAMES):j + 1]
    if len(last) < anchors.HOLD_FRAMES or not all(anchors.GRIP_CLOSED[0] < f.obs.gripper_width < anchors.GRIP_CLOSED[1]
                                                  for f in last):
        return False
    if _strict() and not all(STREAM_HELD_W[0] <= f.obs.gripper_width <= STREAM_HELD_W[1] for f in last):
        return False  # closed on something that is not as wide as an object
    if _stream():  # the hand rose STREAM_LIFT_M above its lowest height since the fingers closed
        seen = mem.frames()[:j + 1]  # back to where this closed run began (never into the demonstration)
        k = len(seen) - 1
        while k > 0 and seen[k - 1].phase == seen[k].phase \
                and anchors.GRIP_CLOSED[0] < seen[k - 1].obs.gripper_width < anchors.GRIP_CLOSED[1]:
            k -= 1
        z = [float(f.obs.ee_xyz[2]) for f in seen[k:]]
        return z[-1] - min(z) >= (STREAM_LIFT_M if _strict() else STREAM_LIFT_MIN_M)
    t = fr[-1].t
    return any(lf.t0 <= t <= lf.t1 for lf in mem.lifts(phase="exec")) or (t == mem.now() and mem.held("exec") is not None)


def _released(mem, c, s, places, bound, **_):
    """K2 (pass). Checks: the gripper width above GRIP_OPEN at the command's last frame. Cannot check where the object
    landed, whether it fell off the table or over."""
    fr = mem.frames_of(c)
    return True if not fr else float(fr[-1].obs.gripper_width) > anchors.GRIP_OPEN


def _arrived(mem, c, s, places, bound, r=None, **_):
    """K3 (pass). With a role: the hand's xy at the command's last frame within `r` of the role's place and nearer to
    it than to any other committed place (the prim1 visit). A demo-path move: the hand nearer to the move's place than
    to any other place of the demo path (no radius; stream: see primitives.run). Cannot check whether the place itself is the true one, nor the
    path the hand took (its rotation sense). SwingXtimes r = 0.1 m: under half the closest target spacing (0.299 m)."""
    if "to" in s:
        P, fr = mem.cache.get("route_places"), mem.frames_of(c)
        if P is None or not fr:
            return True
        if _strict() and mem.cache.get("route_stops"):  # places = where the demo hand stopped (millimetres from the
            # true targets): the benchmark's rule, on any frame of the slice (the stick sweeps through its targets)
            place = np.asarray(P, float)[s["to"]][:2]
            return any(np.linalg.norm(np.asarray(f.obs.ee_xyz, float)[:2] - place) <= STREAM_ROUTE_M
                       and float(f.obs.ee_xyz[2]) < STREAM_ROUTE_Z for f in fr)
        ee = np.asarray(fr[-1].obs.ee_xyz, float)[:2]
        d = np.linalg.norm(np.asarray(P) - ee, axis=1)
        return int(np.argmin(d)) == s["to"] and (not _strict() or (  # perceived target places: no radius
            _closed_in(fr, np.asarray(P)[s["to"]]) and float(fr[-1].obs.ee_xyz[2]) < STREAM_ROUTE_Z))
    if s.get("role") not in places:
        return None  # not placed yet: judged once it is (as the prim1 visit)
    return _visited(mem, c, s["role"], places, bound, r)


def _places_ok(mem, s, bound, k=2, cls="target", **_):
    """K4 (block). Checks: at least `k` roles of `cls` are bound to places (anchors.table_clusters, and with
    places="flat" anchors.flat_places). It counts bound roles, not the places seen: an extremes role binds at most
    its sides, so k is at most 2 (the design's "places >= k" for k <= 2: both sides are bound only if 2 places were
    seen). A bound place implies the table height is known (a grasp happened). Cannot check that a place is a target:
    anything flat and still passes the semantics rule; nor that the grasp that set the table was on a cube."""
    return sum(1 for b in bound.values() if isinstance(b, dict) and b.get("cls") == cls) >= k


def _anchor_seen(mem, s, bound, **_):
    """K5 (pass). Checks: on the latest frame, a visible detection of the role's class (b["cls"]; "cube" if the
    profile has none) with a 3D position that passes anchors.eligible (not in the hand's column; on the support plane
    once its height is known) lies within PICK_NEAR_M of the anchored role's current estimate. Unlike the detections
    RepickMachine follows, it needs no pixel (uv). Not RepickMachine.last_det, which stays True once a sighting was
    near (prim1's pick_unsure). No estimate yet (or no frame): not judged, True, as K6. Cannot check that the object
    near the estimate is the anchored one (any one within PICK_NEAR_M counts), nor see an occluded cube (an occlusion
    fails it); one frame, so a single missed detection fails it."""
    b = bound.get(s.get("role"))
    frames = mem.frames()
    if not isinstance(b, dict) or not frames:
        return True
    f, m, cls = frames[-1].obs, mem.cache.get("anchor"), b.get("cls", "cube")
    z = None if m is None else m.z_table
    return any(np.linalg.norm(np.asarray(o.xyz, float)[:2] - b["xy"]) <= anchors.PICK_NEAR_M
               for o in f.objects.values() if o.cls == cls and o.visible and o.xyz is not None
               and anchors.eligible(o.xyz, f.ee_xyz, z))


def _follow_kept(mem, s, bound, **_):
    """K6 (pass, event only). Checks: no other detection moved at the anchor while the anchored cube was unseen
    (RepickMachine.lost). No estimate yet: not judged, True. Cannot tell whether the identity really changed; a settling cube's jitter may trigger it.
    Did not meet its pre-registered standard, so it never blocks."""
    b = bound.get(s.get("role"))
    return not isinstance(b, dict) or b.get("lost") is None


# With `stream` (slices of one continuous motion) a `done` check must hold only once the step's physical result is
# there: a late verdict costs a few slices, an early one cuts the motion short. The thresholds are the benchmark's
# own subgoal definitions (RoboMME subgoal_evaluate_func.py) and object sizes; ai/plans/pi05_exec.md, round 3.
STREAM_LIFT_M = 0.10  # picked up: a container counts above 0.15 m (about 0.10 m up), a cube above 0.05 m; the larger
# at a place: inside the table's own radius the hand must also have stopped closing in on the place, i.e. over the
# slice's last STREAM_CLOSING_FRAMES frames the distance fell by less than STREAM_CLOSING_M a frame (the speed under
# which the memory calls a hand still, Params.v_pause; travel is 5 to 15 mm a frame). With a place perceived by
# HODOR or taken from the demo hand's stops the benchmark's own radius is used as well (STREAM_VISIT_M, STREAM_ROUTE_M).
STREAM_CLOSING_FRAMES, STREAM_CLOSING_M = 5, 0.002
# at a place the hand must also be under the benchmark's height limit for that kind of arrival: an object carried
# over a target counts below 0.12 m, the stick at a target of the demo path below 0.15 m (the benchmark measures the
# object; a held cube's centre is at the hand's height)
STREAM_CARRY_Z, STREAM_ROUTE_Z = 0.12, 0.15
STREAM_VISIT_M = 0.03  # the benchmark's radius for an object carried over a target (the place as perceived is within
#                        a few millimetres of the true one: ai/plans/pi05_exec.md, "修法 3")
STREAM_ROUTE_M = 0.03  # the benchmark's radius for the stick at a target of the demo path (judged at every step there)
# a demo path read without target places (cut at stops): the place of a move is where the demo hand stopped at its
# end (the demonstration's end-effector positions, which the benchmark gives with the video: obs["eef_state_list"]);
# stops nearer than the benchmark's arrival radius are one place
STREAM_SAME_PLACE_M = 0.03


STREAM_HELD_W = (0.035, 0.040)  # m: the finger opening around a held object. The benchmark's graspable objects are 0.04 m
# wide; over the 32 picks the simulator accepted on train 60-69 the opening was 0.0368 to 0.0380 m, 2 mm added each way
STREAM_LIFT_MIN_M = 0.03  # the benchmark's least "picked up": a cube's centre from 0.02 m to above 0.05 m
# a step given for this many slices without passing is judged by the benchmark's least definitions from then on (lift
# STREAM_LIFT_MIN_M; at a place without _closed_in). By kind of step: twice the longest step of that kind under the
# simulator's own sentences (pick 9, move to a target 3, demo-path move 7 slices; ai/plans/pi05_exec.md). A kind
# that is not listed has no limit: a put (its least definition is its only one) and the steps without `done`.
STREAM_STEP_SLICES = {"pick": 18, "move": 6, "route": 14}


def _rest(mem, c, first) -> bool:
    """T2: at the last frame of the command's slice the hand has come to rest: over the anchors.HOLD_FRAMES frames
    before it, it was never farther than anchors.MOVE_M from where it is at that frame; and it has moved: it is
    farther than that from where it was when the step was first given (`first`: the step's first command)."""
    fr, fr0 = mem.frames_of(c), mem.frames_of(first)
    if not fr or not fr0 or np.linalg.norm(np.asarray(fr[-1].obs.ee_xyz, float)
                                           - np.asarray(fr0[0].obs.ee_xyz, float)) <= anchors.MOVE_M:
        return False
    frames, j = mem.frames(), fr[-1].i
    if j < anchors.HOLD_FRAMES:
        return False
    end = np.asarray(frames[j].obs.ee_xyz, float)
    return all(np.linalg.norm(np.asarray(f.obs.ee_xyz, float) - end) <= anchors.MOVE_M
               for f in frames[j - anchors.HOLD_FRAMES:j])


def _timed() -> bool:
    """The mode times its wait steps by the motion it measured (rules T1, T2)."""
    return bool(_OPTIONS.get().get("timed")) and _evidence()


def _evidence() -> bool:
    return bool(_OPTIONS.get().get("evidence"))


def _stream() -> bool:
    return bool(_OPTIONS.get().get("stream"))


def _strict() -> bool:
    """stream, and the step is still inside its STREAM_STEP_SLICES."""
    return _OPTIONS.get().get("stream") is True


@contextlib.contextmanager
def _least(on: bool):
    """Judge the checks inside by the least definitions (a step past STREAM_STEP_SLICES)."""
    token = _OPTIONS.set({**_OPTIONS.get(), "stream": "least"}) if on else None
    try:
        yield
    finally:
        if token is not None:
            _OPTIONS.reset(token)


def _lost(mem, c, moving: bool) -> bool:
    """stream: on the HOLD_FRAMES frames ending at the slice's last frame the fingers are shut on nothing, or (in a
    move) open: the object is not in the hand."""
    fr = mem.frames_of(c)
    if not fr:
        return False
    j = fr[-1].i
    w = [float(f.obs.gripper_width) for f in mem.frames()[max(0, j + 1 - anchors.HOLD_FRAMES):j + 1]]
    return len(w) == anchors.HOLD_FRAMES and (all(x <= anchors.GRIP_CLOSED[0] for x in w)
                                              or (moving and all(x > anchors.GRIP_OPEN for x in w)))


def _closed_in(frames, place) -> bool:
    """stream: at the end of the slice the hand's distance to `place` is no longer falling by STREAM_CLOSING_M a
    frame: it is not on its way to the place. A hand that is leaving counts: it has been there (under the simulator's
    own sentences the arm is already leaving at 2 of the 10 slice ends where a swing was judged done)."""
    last = frames[-STREAM_CLOSING_FRAMES:]
    d = [float(np.linalg.norm(np.asarray(f.obs.ee_xyz, float)[:2] - np.asarray(place, float)[:2])) for f in last]
    return len(d) >= 2 and d[0] - d[-1] < STREAM_CLOSING_M * (len(d) - 1)


REDO_MAX = 3  # a step whose `done` failed on this many commands in a row (given once, again twice) gives no NEXT

CHECKS = {  # name: (K, "block" | "pass", "pre" | "done", function)
    "grasped": ("K1", "pass", "done", _grasped),
    "released": ("K2", "pass", "done", _released),
    "arrived": ("K3", "pass", "done", _arrived),
    "places": ("K4", "block", "pre", _places_ok),
    "anchor_seen": ("K5", "pass", "pre", _anchor_seen),
    "follow_kept": ("K6", "pass", "pre", _follow_kept),
}


def _validate(steps) -> None:
    for s in steps:
        for at in ("pre", "done"):
            for name, params in s.get(at, []):
                if name not in CHECKS or CHECKS[name][2] != at or not isinstance(params, dict):
                    raise ValueError(f"check {name!r} cannot be a {at!r} check (primitives.CHECKS)")
                if name == "places" and params.get("k", 2) > 2:  # K4 counts bound sides: at most 2 (_places_ok)
                    raise ValueError(f"check 'places' with k={params['k']}: k is at most 2")


def _done(mem, c, i, s, places, bound, verdicts) -> bool:
    key = (c.index, i)
    if key not in verdicts:
        res = [(name, CHECKS[name][3](mem, c, s, places, bound, **params)) for name, params in s["done"]]
        if any(v is None for _, v in res):
            return False  # cannot be judged yet: not stored, judged again at the next decision
        verdicts[key] = all(v for _, v in res)
        for name, v in res:
            if not v:
                _event(mem, f"check_{CHECKS[name][0]}_pass", check=name, at="done", step=i, command=c.index)
    return verdicts[key]


def _pre(mem, i, s, bound) -> str | None:
    """The name of the first failed blocking check of the step's `pre` (None: give the step). A failure is logged
    once per decision."""
    logged = mem.cache.setdefault("pre_logged", set())
    for name, params in s["pre"]:
        k, action, _, fn = CHECKS[name]
        if fn(mem, s, bound, **params):
            continue
        key = (len(mem.commands()), i, name)
        if key not in logged:
            logged.add(key)
            _event(mem, f"check_{k}_{action}", check=name, at="pre", step=i)
        if action == "block":
            return f"{k} {name}"
    return None


def _cls(mem, b):
    return b["cls"] if isinstance(b, dict) else mem.cls(b)


def _point(mem, s, bound):
    role = s.get("role")
    if role is None or bound.get(role) is None:
        return None
    if isinstance(bound[role], dict):  # commit mode: the profile's pixel
        if _evidence() and (bound[role].get("lost") is not None or bound[role].get("stale") is not None):
            return None  # U1: the followed object is gone from where it was; no point is better than an old one
        return bound[role]["px"]
    static = s.get("do") == "move"  # a place to move to is static; an object to pick is where it was last seen
    return where(mem, bound[role], static)
