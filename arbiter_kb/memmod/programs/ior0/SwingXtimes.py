# file: SwingXtimes.py
import numpy as np
from arbiter_kb.memmod import TaskView


def _px(mem, obj):
    if obj is None:
        return None
    p = mem.pixel(obj, phase="exec")
    if p is None:
        p = mem.pixel(obj)
    return [int(round(p[0])), int(round(p[1]))] if p is not None else None


def _xy(mem, obj):
    xy = mem.mean_xy(obj, "exec")
    if xy is None:
        xy = mem.xyz(obj)
    return None if xy is None else np.asarray(xy)[:2]


def view(mem):
    n = max(1, mem.goal_number(1))
    pick = mem.label("pick")
    move = mem.label("top", "target") or mem.label("move")
    put = mem.label("put")
    press = mem.label("press") or mem.label("button")

    colors = mem.goal_colors()
    cubes = mem.objects("cube", colors[0]) if colors else []
    if not cubes:
        cubes = mem.objects("cube")
    cube = cubes[0] if cubes else None

    tg = []
    for t in mem.objects("target"):
        xy = _xy(mem, t)
        if xy is not None:
            tg.append((float(xy[1]), t))
    tg.sort()
    right = tg[0][1] if tg else None      # robot's right: smaller y
    left = tg[-1][1] if len(tg) >= 2 else None
    tpix = {t: _px(mem, t) for _, t in tg}

    def side_of(c):
        if c.obj in (left, right) and c.obj is not None:
            return "L" if c.obj == left else "R"
        if c.point is None:
            return None
        best, bd = None, 1e9
        for t, p in tpix.items():
            if p is None:
                continue
            d = (p[0] - c.point[0]) ** 2 + (p[1] - c.point[1]) ** 2
            if d < bd:
                bd, best = d, t
        if best is None:
            return None
        return "L" if best == left else "R"

    cmds = mem.commands(ok_only=True)
    picked = any(c.label == pick for c in cmds)
    swings, expected, last_move_i = 0, "R", -1
    for i, c in enumerate(cmds):
        if c.label == move:
            last_move_i = i
            s = side_of(c)
            if s == expected:
                swings += 1
                expected = "L" if expected == "R" else "R"
    put_after = any(c.label == put for c in cmds[last_move_i + 1:]) if last_move_i >= 0 else False
    pressed = any(c.label == press for c in cmds)

    held = mem.held()
    lifted = cube is not None and any(l.ongoing for l in mem.lifts(phase="exec") if l.obj == cube)
    holding = held is not None or lifted

    state = [f"Goal: {n} back-and-forth swings (right then left), then put down and press the button.",
             f"Target moves done: {swings} of {2 * n}.",
             "Cube in hand." if holding else "Cube not in hand."]

    if pressed:
        state.append("Button already pressed.")
        return TaskView(state=state, choice=press, confidence=0.2, why="task should be finished")
    if not picked:
        return TaskView(state=state, choice=pick, point=_px(mem, cube), confidence=0.9,
                        why="first pick up the cube")
    if swings < 2 * n:
        tgt = right if expected == "R" else left
        name = "right" if expected == "R" else "left"
        if not holding and cmds and cmds[-1].label != pick:
            return TaskView(state=state, choice=pick, point=_px(mem, cube), confidence=0.55,
                            why="the cube seems not to be held",
                            alternatives=[(move, tpix.get(tgt), 0.4)])
        return TaskView(state=state, choice=move, point=tpix.get(tgt), confidence=0.85,
                        why=f"next swing goes to the {name}-side target",
                        alternatives=[(pick, _px(mem, cube), 0.1)])
    if not put_after:
        return TaskView(state=state, choice=put, confidence=0.8,
                        why="swings complete, put the cube down",
                        alternatives=[(press, None, 0.3)])
    return TaskView(state=state, choice=press, confidence=0.9, why="cube down, press the button to stop")
