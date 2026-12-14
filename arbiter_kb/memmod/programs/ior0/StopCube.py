# file: StopCube.py
import numpy as np
from arbiter_kb.memmod import TaskView

PRESS_LEAD = 8      # assumed frames from the press command start to button contact
DEFAULT_WAIT = 10   # assumed frames per "remain static" before one is measured


def _eta_next(mem, cube, txy):
    try:
        p = mem.path(cube, phase="exec")
        ts, pts = np.asarray(p.ts), np.asarray(p.pts)
    except Exception:
        return None
    if len(ts) < 5:
        return None
    d = np.linalg.norm(pts[-5:, :2] - txy[None, :], axis=1)
    dt = float(ts[-1] - ts[-5])
    if dt <= 0:
        return None
    v = (d[0] - d[-1]) / dt
    if v <= 1e-5:
        return None
    return max(0.0, (d[-1] - 0.03) / v)


def view(mem):
    n = max(1, mem.goal_ordinal(1))
    prep = mem.label("prepare")
    static = mem.label("static") or mem.label("remain")
    press = mem.label("press")

    cmds = mem.commands(ok_only=True)
    if any(c.label == press for c in cmds):
        return TaskView(state=["Button already pressed."], choice=static, confidence=0.2,
                        why="task should be finished")
    prepared = any(c.label == prep for c in cmds)
    waits = [c.n_frames for c in cmds if c.label == static and c.n_frames > 0]
    W = float(np.median(waits)) if waits else float(DEFAULT_WAIT)

    cubes = mem.objects("cube")
    targets = mem.objects("target")
    cube = cubes[0] if cubes else None
    target = targets[0] if targets else None
    txy = None
    if target is not None:
        txy = mem.mean_xy(target)
        if txy is None and mem.xyz(target) is not None:
            txy = mem.xyz(target)
    arr = mem.arrivals(cube, target) if (cube is not None and target is not None) else []
    k = len(arr)
    state = [f"Stop on arrival number {n} at the target.", f"Arrivals so far: {k}."]

    if k >= n:
        state.append("The required arrival has happened: press now.")
        return TaskView(state=state, choice=press, confidence=0.6, why="the cube is at the target now")

    now = mem.now()
    r = n - k
    eta = None
    diffs = [b - a for a, b in zip(arr, arr[1:])]
    if diffs:
        pat = [diffs[-2], diffs[-1]] if len(diffs) >= 2 else [diffs[-1]]
        t = arr[-1]
        i = 0
        cnt = 0
        while cnt < r:
            t += pat[i % len(pat)]
            i += 1
            if t > now - 1:
                cnt += 1
            if i > 1000:
                break
        eta = t - now
    elif r == 1 and txy is not None:
        eta = _eta_next(mem, cube, np.asarray(txy)[:2])

    if not prepared:
        if eta is not None and eta <= PRESS_LEAD + W / 2:
            return TaskView(state=state, choice=press, confidence=0.5, why="no time to prepare",
                            alternatives=[(prep, None, 0.4)])
        return TaskView(state=state, choice=prep, confidence=0.9, why="get above the button first")

    if eta is None:
        state.append("Timing not known yet: keep watching.")
        return TaskView(state=state, choice=static, confidence=0.75, why="wait for the cube's rhythm",
                        alternatives=[(press, None, 0.2)])
    state.append(f"Arrivals still to wait for: {r}.")
    if eta <= PRESS_LEAD + W / 2:
        return TaskView(state=state, choice=press, confidence=0.75,
                        why=f"the cube reaches the target for time {n} very soon",
                        alternatives=[(static, None, 0.25)])
    return TaskView(state=state, choice=static, confidence=0.8,
                    why="too early, the cube is not about to make the required arrival",
                    alternatives=[(press, None, 0.2)])
