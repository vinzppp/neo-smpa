# file: RouteStick.py
import numpy as np
from arbiter_kb.memmod import TaskView

R_VISIT = 0.03
ROT_NAME = {"cw": "clockwise", "ccw": "counterclockwise"}


def _menu_map(mem):
    out = {}
    for o in mem.menu():
        a = str(o.get("action", "")).lower()
        side = "left" if "left" in a else ("right" if "right" in a else None)
        if "counterclockwise" in a or "counter-clockwise" in a or "anticlockwise" in a:
            rot = "ccw"
        elif "clockwise" in a:
            rot = "cw"
        else:
            rot = None
        if side and rot and (side, rot) not in out:
            out[(side, rot)] = o.get("label")
    return out


def _places(mem, start_xy):
    raw = []
    for oid in mem.objects():
        if (mem.cls(oid) or "").lower() != "target":
            continue
        xy = mem.mean_xy(oid, "demo")
        if xy is None:
            xy = mem.mean_xy(oid)
        if xy is None:
            continue
        raw.append(np.asarray(xy, float).reshape(-1)[:2])
    if start_xy is not None:
        raw.append(np.asarray(start_xy, float)[:2])
    out = []
    for p in raw:
        if all(np.linalg.norm(p - q) > 0.02 for q in out):
            out.append(p)
    return out


def _signed_area(seg):
    x, y = seg[:, 0], seg[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _plan_from_visits(mem, path):
    pieces = []
    for ts, pts in path.pieces:
        ts = np.asarray(ts)
        pts = np.asarray(pts, float)
        if len(ts) >= 5:
            pieces.append((ts, pts))
    if not pieces:
        return []
    ts, pts = max(pieces, key=lambda q: len(q[0]))
    xy = pts[:, :2]
    places = _places(mem, xy[0])
    if len(places) < 2:
        return []
    P = np.array(places)
    d = np.linalg.norm(xy[:, None, :] - P[None, :, :], axis=2)
    near = np.where(d.min(axis=1) < R_VISIT, d.argmin(axis=1), -1)
    visits = []
    for i, n in enumerate(near):
        if n < 0:
            continue
        if visits and visits[-1][0] == n:
            visits[-1][2] = i
        else:
            visits.append([int(n), i, i])
    moves = []
    for a, b in zip(visits, visits[1:]):
        seg = xy[a[2]:b[1] + 1]
        seg = np.vstack([P[a[0]][None, :], seg, P[b[0]][None, :]])
        area = _signed_area(seg)
        dy = float(P[b[0]][1] - P[a[0]][1])
        moves.append({"side": "left" if dy > 0 else "right",
                      "rot": "ccw" if area > 0 else "cw",
                      "area": abs(area), "end": P[b[0]].copy()})
    return moves


def _plan_from_stops(path):
    moves = []
    try:
        segs = path.segments(by="stops")
    except Exception:
        return []
    for s in segs:
        try:
            r = s.rotation()
            dy = float(s.dy)
        except Exception:
            continue
        if abs(dy) < 0.05:
            continue
        pts = np.asarray(s.pts, float)
        moves.append({"side": "left" if dy > 0 else "right",
                      "rot": "ccw" if r > 0 else "cw",
                      "area": abs(_signed_area(pts[:, :2])) if r != 0 else 0.0,
                      "end": pts[-1, :2].copy()})
    return moves


def _plan(mem):
    if "plan" in mem.cache:
        return mem.cache["plan"]
    if not mem.frames("demo"):
        return []
    try:
        path = mem.path("ee", phase="demo")
    except Exception:
        return []
    moves = _plan_from_visits(mem, path)
    if not moves:
        moves = _plan_from_stops(path)
    mem.cache["plan"] = moves
    return moves


def _view(mem):
    mm = _menu_map(mem)
    plan = _plan(mem)
    if not plan:
        return TaskView(state=["could not read the path from the video"], choice=None,
                        confidence=0.0, why="the video path is unreadable")
    desc = ", ".join(f"{i + 1}) {m['side']} {ROT_NAME[m['rot']]}" for i, m in enumerate(plan))
    k = sum(1 for c in mem.commands(ok_only=True) if c.label in mm.values())
    state = [f"video path: {len(plan)} moves: {desc}",
             f"moves done so far: {k} of {len(plan)}"]
    if k >= len(plan):
        state.append("the whole path of the video is done")
        return TaskView(state=state, choice=None, confidence=0.3,
                        why="all moves of the video are done")
    conf = 0.9
    if k > 0 and mem.exec_start() is not None:
        ee = mem.ee()
        exp = plan[k - 1]["end"]
        if ee is not None and np.linalg.norm(np.asarray(ee, float)[:2] - exp) > 0.05:
            state.append("warning: the stick may not be at the expected target")
            conf = 0.5
    m = plan[k]
    if m["area"] < 2e-4:
        conf = min(conf, 0.5)
    label = mm.get((m["side"], m["rot"]))
    other = mm.get((m["side"], "cw" if m["rot"] == "ccw" else "ccw"))
    state.append(f"next: move {k + 1} goes to the {m['side']} target, {ROT_NAME[m['rot']]}")
    alts = [(other, None, 0.2)] if other else []
    if label is None:
        return TaskView(state=state, choice=None, confidence=0.0,
                        why="no matching menu option", alternatives=alts)
    return TaskView(state=state, choice=label, point=None, confidence=conf,
                    why=f"move {k + 1} of the video: {m['side']}, {ROT_NAME[m['rot']]}",
                    alternatives=alts)


def view(mem):
    try:
        return _view(mem)
    except Exception:
        return TaskView(state=["memory program error"], choice=None, confidence=0.0,
                        why="internal error")
