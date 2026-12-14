# file: RouteStick.py
import numpy as np
from arbiter_kb.memmod import TaskView


def _options(mem):
    """Map (side, rotation) -> label. rotation: +1 counterclockwise, -1 clockwise."""
    out = {}
    for o in mem.menu():
        a = str(o.get("action", "")).lower()
        side = "left" if "left" in a else ("right" if "right" in a else None)
        if "counterclockwise" in a or "anticlockwise" in a or "counter-clockwise" in a:
            rot = 1
        elif "clockwise" in a:
            rot = -1
        else:
            rot = 0
        out[(side, rot)] = o.get("label")
    return out


def _plan(mem):
    if "plan" in mem.cache:
        return mem.cache["plan"]
    if not mem.frames("demo"):
        return None
    path = mem.path("ee", phase="demo")
    places = {}
    for t in mem.objects("target"):
        xy = mem.mean_xy(t, "demo")
        if xy is not None:
            places[t] = np.asarray(xy)[:2]
    segs = []
    if len(places) >= 2:
        try:
            for s in path.segments(by="visits", places=places):
                if s.end is None:
                    continue
                if s.start is None:
                    # approach to the first place: keep only if it is a real move
                    if s.length > 0.05:
                        segs.append(s)
                    continue
                if s.start != s.end:
                    segs.append(s)
        except Exception:
            segs = []
    if not segs:
        try:
            segs = [s for s in path.segments(by="stops") if s.length > 0.04]
        except Exception:
            segs = []
    plan = []
    for s in segs:
        dy = float(s.dy)
        side = "left" if dy > 0 else "right"
        try:
            rot = int(s.rotation())
        except Exception:
            rot = 0
        sure = 0.85
        if abs(dy) < 0.01:
            sure -= 0.3
        if rot == 0:
            sure -= 0.4
        plan.append((side, rot, max(sure, 0.1)))
    if mem.exec_start() is not None:
        mem.cache["plan"] = plan
    return plan


def _name(side, rot):
    r = "counterclockwise" if rot > 0 else ("clockwise" if rot < 0 else "?")
    return f"{side} {r}"


def view(mem):
    opts = _options(mem)
    plan = _plan(mem)
    if not plan:
        return TaskView(state=["Could not read the route from the video."], choice=None,
                        confidence=0.0, why="no demo route")
    done = sum(1 for c in mem.commands(ok_only=True) if c.label in opts.values())
    route = ", ".join(_name(s, r) for s, r, _ in plan)
    state = [f"Video route: {len(plan)} moves: {route}.",
             f"Moves done: {done} of {len(plan)}."]

    def lab(side, rot):
        if rot == 0:
            rot = -1
        return opts.get((side, rot))

    if done >= len(plan):
        side, rot, _ = plan[-1]
        state.append("Route finished.")
        return TaskView(state=state, choice=lab(side, rot), confidence=0.2,
                        why="route already completed")
    side, rot, sure = plan[done]
    choice = lab(side, rot)
    alts = []
    other = lab(side, -rot if rot else 1)
    if other and other != choice:
        alts.append((other, None, 0.2))
    oside = "right" if side == "left" else "left"
    o2 = lab(oside, rot)
    if o2 and o2 != choice:
        alts.append((o2, None, 0.1))
    return TaskView(state=state, choice=choice, confidence=sure,
                    why=f"move {done + 1} of the video route is {_name(side, rot)}",
                    alternatives=alts)
