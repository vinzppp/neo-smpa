# file: VideoRepick.py
import numpy as np
from arbiter_kb.memmod import TaskView


def _pt(p):
    return None if p is None else [int(round(float(p[0]))), int(round(float(p[1])))]


def _target(mem):
    if "target" in mem.cache:
        return mem.cache["target"]
    demo = mem.frames("demo")
    by_t = {f.t: f for f in demo}
    votes = {}

    for e in mem.events("grip_close", phase="demo"):
        f = by_t.get(e.t)
        ee = e.data.get("ee") if e.data else None
        if f is None or ee is None:
            continue
        ee = np.asarray(ee, float)[:2]
        best, bd = None, None
        for oid, o in f.obs.objects.items():
            if not o.visible or o.xyz is None or str(o.cls).lower() != "cube":
                continue
            d = float(np.linalg.norm(np.asarray(o.xyz, float)[:2] - ee))
            if bd is None or d < bd:
                best, bd = oid, d
        if best is not None and bd < 0.04:
            votes[best] = votes.get(best, 0.0) + 1.5

    for e in mem.events("pick_up", phase="demo"):
        if e.obj and e.obj != "unknown" and mem.cls(e.obj) == "cube":
            votes[e.obj] = votes.get(e.obj, 0.0) + 1.0

    try:
        lifts = [l for l in mem.lifts(phase="demo") if mem.cls(l.obj) == "cube"]
    except Exception:
        lifts = []
    if lifts:
        lo = max(lifts, key=lambda l: l.dz).obj
        votes[lo] = votes.get(lo, 0.0) + 1.0

    if not votes:
        return (None, 0.0)
    best = max(sorted(votes), key=lambda k: votes[k])
    total = sum(votes.values())
    share = votes[best] / total
    conf = 0.95 if share > 0.99 else (0.75 if share >= 0.6 else 0.5)
    res = (best, conf)
    if demo:
        mem.cache["target"] = res
    return res


def view(mem):
    n_rep = max(1, int(mem.goal_number(1)))
    L_pick = mem.label("pick")
    L_put = mem.label("put")
    L_press = mem.label("press")
    target, tconf = _target(mem)

    holding_cmd = False
    cycles = 0
    pressed = False
    for c in mem.commands(ok_only=True):
        if c.label == L_pick:
            holding_cmd = True
        elif c.label == L_put:
            if holding_cmd:
                cycles += 1
            holding_cmd = False
        elif c.label == L_press:
            pressed = True

    lift_on = False
    try:
        lift_on = any(l.ongoing for l in mem.lifts(phase="exec") if mem.cls(l.obj) == "cube")
    except Exception:
        lift_on = False
    holding = holding_cmd and (mem.held("exec") is not None or lift_on)

    left = max(0, n_rep - cycles)
    state = [f"required: pick up and put down the cube from the video exactly {n_rep} time(s), "
             f"and only then press the button",
             f"pick-and-put-down cycles done: {min(cycles, n_rep)} of {n_rep}",
             "a cube is held" if holding else "no cube is held"]

    if pressed:
        state.append("button already pressed")
        return TaskView(state=state, choice=None, confidence=0.2, why="all steps done")
    if holding:
        return TaskView(state=state, choice=L_put, confidence=0.93, why="put the cube down")
    if cycles >= n_rep:
        state.append("all cycles are done: press the button now")
        return TaskView(state=state, choice=L_press, confidence=0.95,
                        why="all cycles done, press the button")
    if cycles > 0:
        state.append(f"NOT finished: {left} more pick-up and put-down cycle(s) are required "
                     f"before the button; pressing now fails the task")
    if target is None:
        return TaskView(state=state + ["cannot tell which cube the video picked"], choice=None,
                        confidence=0.0, why="picked cube unknown")
    p = _pt(mem.pixel(target, "exec") or mem.pixel(target))
    conf = tconf
    why = f"pick up the same cube the video picked (cycle {cycles + 1} of {n_rep})"
    alts = []
    if holding_cmd:
        why = "the last pick seems to have failed, pick the cube again"
        conf = min(conf, 0.55)
        alts = [(L_put, None, 0.3)]
    state.append("the hand closed on the cube at the NEXT point in the video: that is the cube "
                 "to pick, not a neighbouring one")
    return TaskView(state=state, choice=L_pick, point=p, confidence=conf, why=why,
                    alternatives=alts)
