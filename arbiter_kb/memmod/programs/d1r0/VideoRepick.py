# file: VideoRepick.py
import numpy as np
from arbiter_kb.memmod import TaskView


def _pt(p):
    return None if p is None else [int(round(float(p[0]))), int(round(float(p[1])))]


def _target(mem):
    if "target" in mem.cache:
        return mem.cache["target"]
    picks = []
    for e in mem.events("pick_up", phase="demo"):
        if e.obj and e.obj != "unknown" and mem.cls(e.obj) == "cube":
            picks.append(e.obj)
    lifts = []
    try:
        lifts = [l for l in mem.lifts(phase="demo") if mem.cls(l.obj) == "cube"]
    except Exception:
        lifts = []
    lift_obj = max(lifts, key=lambda l: l.dz).obj if lifts else None
    pick_obj = picks[0] if picks else None
    if pick_obj and lift_obj:
        res = (pick_obj, 0.9) if pick_obj == lift_obj else (lift_obj, 0.55)
    elif pick_obj or lift_obj:
        res = (pick_obj or lift_obj, 0.7)
    else:
        res = (None, 0.0)
    if mem.frames("demo") and res[0] is not None:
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

    state = [f"pick up and put down the cube from the video {n_rep} time(s), then press the button",
             f"pick-and-put-down cycles done: {min(cycles, n_rep)} of {n_rep}",
             "a cube is held" if holding else "no cube is held"]

    if pressed:
        state.append("button already pressed")
        return TaskView(state=state, choice=None, confidence=0.2, why="all steps done")
    if holding:
        return TaskView(state=state, choice=L_put, confidence=0.9, why="put the cube down")
    if cycles >= n_rep:
        return TaskView(state=state, choice=L_press, confidence=0.9,
                        why="all cycles done, press the button")
    if target is None:
        return TaskView(state=state + ["cannot tell which cube the video picked"], choice=None,
                        confidence=0.0, why="picked cube unknown")
    p = _pt(mem.pixel(target, "exec") or mem.pixel(target))
    conf = tconf
    why = "pick up the same cube the video picked"
    alts = []
    if holding_cmd:
        why = "the last pick seems to have failed, pick the cube again"
        conf = min(conf, 0.55)
        alts = [(L_put, None, 0.3)]
    state.append("the cube from the video is at the chosen point")
    return TaskView(state=state, choice=L_pick, point=p, confidence=conf, why=why,
                    alternatives=alts)
