# file: SwingXtimes.py
import numpy as np
from arbiter_kb.memmod import TaskView


def _pt(p):
    return None if p is None else [int(round(float(p[0]))), int(round(float(p[1])))]


def _xy(mem, oid):
    xy = mem.mean_xy(oid)
    if xy is None:
        v = mem.xyz(oid)
        if v is None:
            return None
        xy = v
    return np.asarray(xy, float).reshape(-1)[:2]


def _view(mem):
    n_rep = max(1, int(mem.goal_number(1)))
    colors = mem.goal_colors()
    color = colors[0] if colors else None
    cubes = mem.objects(cls="cube", color=color) if color else []
    if not cubes:
        cubes = mem.objects(cls="cube")
    cube = cubes[0] if cubes else None

    tpos = {}
    for t in mem.objects(cls="target"):
        xy = _xy(mem, t)
        if xy is not None:
            tpos[t] = xy
    L_pick = mem.label("pick")
    L_move = mem.label("top", "target") or mem.label("target")
    L_put = mem.label("put")
    L_press = mem.label("press")

    if len(tpos) < 2:
        return TaskView(state=["cannot find both targets"], choice=None, confidence=0.0,
                        why="targets not found")
    right = min(tpos, key=lambda k: tpos[k][1])
    left = max(tpos, key=lambda k: tpos[k][1])
    side_of = {right: "R", left: "L"}

    held_cmd = False
    pressed = False
    put_done = False
    sides = []
    for c in mem.commands(ok_only=True):
        if c.label == L_pick:
            held_cmd = True
            put_done = False
        elif c.label == L_put:
            held_cmd = False
            put_done = True
        elif c.label == L_press:
            pressed = True
        elif c.label == L_move and held_cmd:
            side = None
            fr = mem.frames_of(c)
            if fr:
                ee = np.asarray(fr[-1].obs.ee_xyz, float)[:2]
                best = min((right, left), key=lambda k: np.linalg.norm(ee - tpos[k]))
                if np.linalg.norm(ee - tpos[best]) < 0.1:
                    side = side_of[best]
            elif c.obj in side_of:
                side = side_of[c.obj]
            if side:
                sides.append(side)

    swings = 0
    expect = "R"
    seq = []
    for s in sides:
        if s == expect and swings < n_rep:
            seq.append("right" if s == "R" else "left")
            if s == "L":
                swings += 1
            expect = "L" if s == "R" else "R"

    held_now = mem.held("exec")
    lift_on = False
    if cube is not None:
        try:
            lift_on = any(l.ongoing and l.obj == cube for l in mem.lifts(phase="exec"))
        except Exception:
            lift_on = False
    holding = (held_now is not None or lift_on) and not put_done

    state = [f"goal: exactly {n_rep} swing(s), each = right-side target then left-side target; "
             f"then put the cube down, then press the button",
             "target visits done: " + (", ".join(seq) if seq else "none"),
             f"swings done: {swings} of {n_rep}",
             "cube is held" if holding else "cube is not held"]

    if pressed:
        state.append("button already pressed: task should be finished")
        return TaskView(state=state, choice=None, confidence=0.2, why="all steps done")

    if swings >= n_rep:
        if holding:
            state.append(f"ALL {n_rep} SWINGS ARE COMPLETE. Do not move to any target again: "
                         "an extra move ruins the count. Put the cube down now.")
            return TaskView(state=state, choice=L_put, confidence=0.97,
                            why=f"all {n_rep} swings are complete, put the cube down now")
        state.append("swings complete and the cube is down: only the button press is left")
        return TaskView(state=state, choice=L_press, confidence=0.95,
                        why="swings done and cube put down, press the button")

    if not holding:
        p = _pt(mem.pixel(cube, "exec") or mem.pixel(cube)) if cube else None
        conf = 0.9 if p else 0.3
        why = "pick up the cube first"
        if held_cmd:
            why = "the cube seems not held, pick it up again"
            conf = 0.6
        alts = [(L_move, _pt(mem.pixel(right if expect == "R" else left)), 0.3)] if held_cmd else []
        return TaskView(state=state, choice=L_pick, point=p, confidence=conf, why=why,
                        alternatives=alts)

    tgt = right if expect == "R" else left
    name = "right-side" if expect == "R" else "left-side"
    state.append(f"next stop: the {name} target (swing {swings + 1} of {n_rep})")
    return TaskView(state=state, choice=L_move, point=_pt(mem.pixel(tgt)), confidence=0.92,
                    why=f"move the cube above the {name} target")


def view(mem):
    try:
        return _view(mem)
    except Exception:
        return TaskView(state=["memory program error"], choice=None, confidence=0.0,
                        why="internal error")
