# file: StopCube.py
import numpy as np
from arbiter_kb.memmod import TaskView

R_IN = 0.03
R_OUT = 0.045
LEAD = 12  # frames of lead for a press


def _track(mem, cube, txy):
    ts, ds, xy = [], [], []
    for f in mem.frames("exec"):
        o = f.obs.objects.get(cube)
        if o is None or not o.visible or o.xyz is None:
            continue
        p = np.asarray(o.xyz, float)[:2]
        ts.append(f.t)
        xy.append(p)
        ds.append(float(np.linalg.norm(p - txy)))
    return ts, ds, xy


def view(mem):
    N = max(1, int(mem.goal_ordinal(1)))
    L_prep = mem.label("prepare") or mem.label("top", "button")
    L_static = mem.label("static") or mem.label("remain")
    L_press = mem.label("press", "stop") or mem.label("press")

    cmds = mem.commands()
    ok = [c for c in cmds if c.ok]
    prepared = any(c.label == L_prep for c in ok)
    pressed = any(c.label == L_press for c in ok)
    last = cmds[-1] if cmds else None
    static_refused = last is not None and last.label == L_static and not last.ok

    cubes = mem.objects(cls="cube")
    targets = mem.objects(cls="target")
    state = [f"press when the cube reaches the target for visit number {N}"]

    if pressed:
        state.append("button already pressed")
        return TaskView(state=state, choice=None, confidence=0.2, why="already pressed")
    if not prepared:
        return TaskView(state=state, choice=L_prep, confidence=0.9,
                        why="first move above the button")
    if not cubes or not targets:
        return TaskView(state=state, choice=L_static, confidence=0.3, why="cube or target not found",
                        alternatives=[(L_press, None, 0.2)])

    cube = cubes[0]
    t_xy = mem.mean_xy(targets[0])
    if t_xy is None:
        t_xy = mem.xyz(targets[0])
    t_xy = np.asarray(t_xy, float).reshape(-1)[:2]
    ts, ds, xy = _track(mem, cube, t_xy)

    k = 0
    inside = False
    for i, d in enumerate(ds):
        if i == 0:
            inside = d < R_IN
            continue
        if not inside and d < R_IN:
            k += 1
            inside = True
        elif inside and d > R_OUT:
            inside = False

    tau = None
    if len(ds) >= 3 and ts[-1] > ts[-3]:
        rate = (ds[-3] - ds[-1]) / float(ts[-1] - ts[-3])  # > 0: approaching
        if rate > 1e-4 and not inside:
            tau = max(0.0, (ds[-1] - R_IN) / rate)

    state.append(f"visits so far: {k} of {N}")
    if inside:
        state.append("the cube is at the target now")
    elif tau is not None:
        state.append("the cube is moving toward the target")
    else:
        state.append("the cube is moving away from the target")

    if static_refused:
        return TaskView(state=state, choice=L_press, confidence=0.75,
                        why="waiting is no longer possible, press now")
    if inside and k == N:
        return TaskView(state=state, choice=L_press, confidence=0.85,
                        why=f"the cube is at the target on visit {N}",
                        alternatives=[(L_static, None, 0.1)])
    if not inside and k == N - 1 and tau is not None and tau <= LEAD:
        return TaskView(state=state, choice=L_press, confidence=0.7,
                        why=f"the cube is about to make visit {N}",
                        alternatives=[(L_static, None, 0.3)])
    if k >= N:
        return TaskView(state=state, choice=L_press, confidence=0.25,
                        why="the target visit may already have passed",
                        alternatives=[(L_static, None, 0.2)])
    return TaskView(state=state, choice=L_static, confidence=0.75,
                    why=f"wait: visit {N} has not come yet",
                    alternatives=[(L_press, None, 0.2)])
