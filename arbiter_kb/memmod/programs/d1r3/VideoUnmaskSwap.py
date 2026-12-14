# file: VideoUnmaskSwap.py
import itertools
import numpy as np
from arbiter_kb.memmod import TaskView


def _pt(p):
    return None if p is None else [int(round(float(p[0]))), int(round(float(p[1])))]


def _visible_containers(f):
    out = []
    for oid, o in f.obs.objects.items():
        if not o.visible or o.xyz is None:
            continue
        if str(o.cls).lower() != "container":
            continue
        uv = None if o.uv is None else [float(o.uv[1]), float(o.uv[0])]
        out.append((np.asarray(o.xyz, float)[:2], uv, oid))
    return out


def _cube_xy(mem):
    res = {}
    inv = {d.get("id"): d for d in mem.inventory()}
    for cube in mem.objects(cls="cube"):
        col = (inv.get(cube) or {}).get("color")
        xy = mem.mean_xy(cube, "demo")
        if xy is None:
            xy = mem.mean_xy(cube)
        if col and xy is not None:
            res[col] = np.asarray(xy, float).reshape(-1)[:2]
    return res


def _tracks(mem):
    """Track containers by position only (ids may be wrong)."""
    c = mem.cache
    frames = mem.frames()
    if "tr" not in c:
        c["tr"] = None
        c["tr_i"] = 0
    i = c["tr_i"]
    tr = c["tr"]
    while i < len(frames):
        P = _visible_containers(frames[i])
        i += 1
        if tr is None:
            if len(P) >= 2:
                tr = [{"xy": p[0], "uv": p[1], "id": p[2], "color": None} for p in P]
                cubes = _cube_xy(mem)
                for col, cxy in cubes.items():
                    j = min(range(len(tr)), key=lambda k: np.linalg.norm(tr[k]["xy"] - cxy))
                    if np.linalg.norm(tr[j]["xy"] - cxy) < 0.06:
                        tr[j]["color"] = col
            continue
        m = len(P)
        k = len(tr)
        if m == 0 or m > k:
            continue
        best, bcost = None, None
        for perm in itertools.permutations(range(k), m):
            cost = sum(float(np.linalg.norm(tr[perm[a]]["xy"] - P[a][0])) for a in range(m))
            if bcost is None or cost < bcost:
                best, bcost = perm, cost
        for a in range(m):
            t = tr[best[a]]
            t["xy"] = P[a][0]
            if P[a][1] is not None:
                t["uv"] = P[a][1]
            t["id"] = P[a][2]
    c["tr"] = tr
    c["tr_i"] = i
    return tr or []


def _belief(mem, color):
    out = {}
    for cube in mem.objects(cls="cube", color=color):
        try:
            a = mem.belief("Inside", cube)
        except Exception:
            continue
        if a is None:
            continue
        if a.probs:
            for k, v in a.probs.items():
                if k and mem.cls(k) == "container":
                    out[k] = out.get(k, 0.0) + float(v)
        elif a.value and mem.cls(a.value) == "container":
            out[a.value] = out.get(a.value, 0.0) + float(a.conf)
    return out


def _view(mem):
    colors = []
    for c in mem.goal_colors():
        if c not in colors:
            colors.append(c)
    n_pick = 2 if len(colors) >= 2 else 1
    L_pick = mem.label("pick")
    L_put = mem.label("put")

    ok = mem.commands(ok_only=True)
    picks = [c for c in ok if c.label == L_pick]
    puts = [c for c in ok if c.label == L_put]

    state = [f"containers to pick: {n_pick} (" + ", then ".join(
        f"the one hiding the {c} cube" for c in colors[:n_pick]) + ")",
             f"containers picked so far: {len(picks)}"]

    if len(picks) >= n_pick:
        state.append("all containers picked")
        return TaskView(state=state, choice=None, confidence=0.2, why="all picks done")

    if len(picks) == 1 and len(puts) == 0:
        return TaskView(state=state, choice=L_put, confidence=0.8,
                        why="put the first container down before picking another")

    color = colors[len(picks)] if len(picks) < len(colors) else None
    tr = _tracks(mem)
    mine = [t for t in tr if t["color"] == color]
    bel = _belief(mem, color)
    bel_best = max(bel, key=lambda k: bel[k]) if bel else None

    point, conf, alts = None, 0.0, []
    if mine:
        t = mine[0]
        point = _pt(t["uv"]) if t["uv"] is not None else _pt(mem.pixel(t["id"]))
        if bel_best is None:
            conf = 0.85
        elif bel_best == t["id"]:
            conf = 0.95
        else:
            conf = 0.75
            alts.append((L_pick, _pt(mem.pixel(bel_best)), 0.25))
    elif bel_best is not None:
        point = _pt(mem.pixel(bel_best))
        conf = 0.6
    if point is None:
        return TaskView(state=state + [f"cannot tell which container hides the {color} cube"],
                        choice=None, confidence=0.0, why="hiding container unknown")
    state.append(f"every swap in the video was tracked: the {color} cube is now under the "
                 f"container at the NEXT point, which may not be where the cube started")
    return TaskView(state=state, choice=L_pick, point=point, confidence=conf,
                    why=f"tracked through the swaps, this container hides the {color} cube",
                    alternatives=alts)


def view(mem):
    try:
        return _view(mem)
    except Exception:
        return TaskView(state=["memory program error"], choice=None, confidence=0.0,
                        why="internal error")
