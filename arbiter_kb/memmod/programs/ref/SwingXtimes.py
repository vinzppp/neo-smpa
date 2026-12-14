"""Reference task program (not a blind design). Pick the named cube, carry it right then left N times, put it down,
press the button. A swing counts only for a move executed while the cube is held; its side is the target the hand
ended nearest to."""
import re

import numpy as np

from arbiter_kb.memmod import TaskView


def view(mem):
    n = mem.goal_number(1)
    m = re.search(r"pick up the (\w+) cube", mem.goal().lower())
    cube = next(iter(mem.objects("cube", m.group(1)) if m else []), None) or next(iter(mem.objects("cube")), None)
    targets = sorted((t for t in mem.objects("target") if mem.xyz(t) is not None), key=lambda t: mem.xyz(t)[1])
    if cube is None or len(targets) < 2:
        return TaskView(["The cube or the two targets were not found."], None)
    side_of = {"R": targets[0], "L": targets[-1]}  # the robot's right is -y
    pick, move, put, press = mem.label("pick"), mem.label("move"), mem.label("put"), mem.label("press")
    holding = picked = put_after = pressed = False
    visits = []
    for c in mem.commands(ok_only=True):
        frames = mem.frames_of(c)
        if c.label == pick:
            zs = [f.obs.objects[cube].xyz[2] for f in frames if cube in f.obs.objects and f.obs.objects[cube].xyz is not None]
            holding = picked = (not frames) or (len(zs) >= 2 and zs[-1] - min(zs) > 0.02) or 0.004 < frames[-1].obs.gripper_width < 0.075
        elif c.label == move and holding and frames:
            ee = np.asarray(frames[-1].obs.ee_xyz, float)[:2]
            visits.append(min(side_of, key=lambda s: np.linalg.norm(ee - mem.xyz(side_of[s])[:2])))
        elif c.label == put:
            holding, put_after = False, picked
        elif c.label == press:
            pressed = True
    pairs, expect = 0, "R"
    for v in visits:
        if v == expect:
            pairs += v == "L"
            expect = "L" if v == "R" else "R"
    state = [f"Goal: swing the cube right then left {n} times, then put it down and press the button.",
             f"Holding the cube: {'yes' if holding else 'no'}. Targets visited while holding: {''.join(visits) or 'none'}. "
             f"Completed right-then-left swings: {pairs} of {n}."]
    if pressed:
        return TaskView(state + ["The button was pressed."], None)
    if not picked or (not holding and not put_after):
        return TaskView(state, pick, mem.pixel(cube), 1.0, "pick up the cube")
    if holding and pairs < n:
        name = "RIGHT" if expect == "R" else "LEFT"
        return TaskView(state, move, mem.pixel(side_of[expect]), 1.0, f"swing {pairs + 1} of {n}: move to the {name} target")
    if holding:
        return TaskView(state, put, None, 1.0, "all swings done: put the cube on the table")
    return TaskView(state, press, None, 1.0, "press the button")
