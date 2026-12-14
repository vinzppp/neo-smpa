# file: VideoUnmaskSwap.py
import numpy as np
from arbiter_kb.memmod import TaskView


def _pt(p):
    return None if p is None else [int(round(float(p[0]))), int(round(float(p[1])))]


def _first_pos(mem):
    if "first" in mem.cache:
        return mem.cache["first"]
    first = {}
    for f in mem.frames("demo"):
        for oid, o in f.obs.objects.items():
            if oid in first or not o.visible or o.xyz is None:
                continue
            if str(o.cls).lower() == "container":
                first[oid] = np.asarray(o.xyz, float)
    if mem.frames("demo"):
        mem.cache["first"] = first
    return first


def _rank(mem, color, exclude):
    cubes = mem.objects(cls="cube", color=color) if color else []
    scores = {}
    had_belief = False
    first = _first_pos(mem)
    for cube in cubes:
        try:
            a = mem.belief("Inside", cube)
        except Exception:
            a = None
        if a is not None:
            if a.probs:
                for k, v in a.probs.items():
                    if k and mem.cls(k) == "container":
                        scores[k] = scores.get(k, 0.0) + float(v)
                        had_belief = True
            elif a.value and mem.cls(a.value) == "container":
                scores[a.value] = scores.get(a.value, 0.0) + float(a.conf)
                had_belief = True
        cx = mem.xyz(cube)
        if cx is not None and first:
            cx = np.asarray(cx, float)[:2]
            own = min(first, key=lambda k: np.linalg.norm(first[k][:2] - cx))
            if np.linalg.norm(first[own][:2] - cx) < 0.06:
                scores[own] = scores.get(own, 0.0) + 0.3
    for e in exclude:
        scores.pop(e, None)
    total = sum(scores.values())
    if total <= 0:
        return []
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    for k, v in ranked:
        c = v / total
        if not had_belief:
            c = min(c, 0.6)
        out.append((k, c))
    return out


def view(mem):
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

    state = [f"containers to pick: {n_pick} (" + ", then ".join(f"the one hiding the {c} cube" for c in colors[:n_pick]) + ")",
             f"containers picked so far: {len(picks)}"]

    if len(picks) >= n_pick:
        state.append("all containers picked")
        return TaskView(state=state, choice=None, confidence=0.2, why="all picks done")

    if len(picks) == 1 and len(puts) == 0:
        return TaskView(state=state, choice=L_put, confidence=0.75,
                        why="put the first container down before picking another")

    idx = len(picks)
    color = colors[idx] if idx < len(colors) else None
    exclude = set()
    for c in picks:
        if c.obj and mem.cls(c.obj) == "container":
            exclude.add(c.obj)
    ranked = _rank(mem, color, exclude)
    if not ranked:
        return TaskView(state=state + [f"cannot tell which container hides the {color} cube"],
                        choice=None, confidence=0.0, why="hiding container unknown")
    best, conf = ranked[0]
    p = _pt(mem.pixel(best))
    alts = [(L_pick, _pt(mem.pixel(k)), c) for k, c in ranked[1:3]]
    state.append(f"the {color} cube is under the container at the chosen point")
    return TaskView(state=state, choice=L_pick, point=p, confidence=float(max(0.3, min(0.95, conf))),
                    why=f"this container hides the {color} cube", alternatives=alts)
