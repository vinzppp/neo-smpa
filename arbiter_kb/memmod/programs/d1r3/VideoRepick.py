# file: VideoRepick.py
import numpy as np
from arbiter_kb.memmod import TaskView


def _pt(p):
    return None if p is None else [int(round(float(p[0]))), int(round(float(p[1])))]


def _uv_at(frame, oid):
    o = frame.obs.objects.get(oid)
    if o is None or not o.visible or o.uv is None:
        return None
    return [float(o.uv[1]), float(o.uv[0])]


def _target(mem):
    if "target" in mem.cache:
        return mem.cache["target"]
    demo = mem.frames("demo")
    by_t = {f.t: f for f in demo}
    votes = {}
    pick_t = None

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
            if pick_t is None:
                pick_t = e.t

    for e in mem.events("pick_up", phase="demo"):
        if e.obj and e.obj != "unknown" and mem.cls(e.obj) == "cube":
            votes[e.obj] = votes.get(e.obj, 0.0) + 1.0
            if pick_t is None:
                pick_t = e.t

    try:
        lifts = [l for l in mem.lifts(phase="demo") if mem.cls(l.obj) == "cube"]
    except Exception:
        lifts = []
    if lifts:
        lo = max(lifts, key=lambda l: l.dz).obj
        votes[lo] = votes.get(lo, 0.0) + 1.0
        if pick_t is None:
            pick_t = min(l.t0 for l in lifts)

    if not votes:
        return (None, 0.0, None)
    best = max(sorted(votes), key=lambda k: votes[k])
    total = sum(votes.values())
    share = votes[best] / total
    conf = 0.95 if share > 0.99 else (0.75 if share >= 0.6 else 0.5)

    pick_uv = None
    if pick_t is not None:
        cand = [f for f in demo if f.t <= pick_t]
        for f in reversed(cand[-40:]):
            pick_uv = _uv_at(f, best)
            if pick_uv is not None:
                break
    res = (best, conf, pick_uv)
    if demo:
        mem.cache["target"] = res
    return res


def _view(mem):
    n_rep = max(1, int(mem.goal_number(1)))
    L_pick = mem.label("pick")
    L_put = mem.label("put")
    L_press = mem.label("press")
    target, tconf, pick_uv = _target(mem)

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
    state = [f"required in execution: {n_rep} pick-up-and-put-down cycle(s) of the cube from "
             f"the video (the video's own pick does NOT count), and only then the button",
             f"cycles done by you: {min(cycles, n_rep)} of {n_rep}; still to do: {left}",
             "a cube is held" if holding else "no cube is held"]

    if pressed:
        state.append("button already pressed")
        return TaskView(state=state, choice=None, confidence=0.2, why="all steps done")
    if holding:
        why = "put the cube down"
        if cycles + 1 < n_rep:
            why = f"put the cube down (then {n_rep - cycles - 1} more cycle(s) before the button)"
        return TaskView(state=state, choice=L_put, confidence=0.93, why=why)
    if cycles >= n_rep:
        state.append(f"all {n_rep} cycles are done: press the button now")
        return TaskView(state=state, choice=L_press, confidence=0.95,
                        why="all cycles done, press the button")
    if cycles > 0:
        state.append(f"NOT finished: {left} more cycle(s) required. Do NOT choose the button "
                     f"yet; pressing now fails the task")
    if target is None:
        return TaskView(state=state + ["cannot tell which cube the video picked"], choice=None,
                        confidence=0.0, why="picked cube unknown")
    p = _pt(mem.pixel(target, "exec") or mem.pixel(target))
    if p is not None and pick_uv is not None:
        if np.hypot(p[0] - pick_uv[0], p[1] - pick_uv[1]) > 12:
            state.append(f"IMPORTANT: after the video's pick the cubes were rearranged; the picked "
                         f"cube is no longer at {_pt(pick_uv)} where the hand went down, it is now "
                         f"at the NEXT point. The cube now at the old spot is a different cube")
    conf = tconf
    why = (f"only {cycles} of {n_rep} cycles done: pick up the same cube the video picked "
           f"(cycle {cycles + 1} of {n_rep})")
    alts = []
    if holding_cmd:
        why = "the last pick seems to have failed, pick the cube again"
        conf = min(conf, 0.55)
        alts = [(L_put, None, 0.3)]
    state.append("the cube the video picked is tracked: it is at the NEXT point now")
    return TaskView(state=state, choice=L_pick, point=p, confidence=conf, why=why,
                    alternatives=alts)


def view(mem):
    try:
        return _view(mem)
    except Exception:
        return TaskView(state=["memory program error"], choice=None, confidence=0.0,
                        why="internal error")
