"""Reference task program (not a blind design). Count the cube's arrivals at the target, predict arrival N from the
interval between arrivals (or from the approach speed), and press when pressing now is closer to it than waiting
once more. If waiting does not advance the clock, waiting is useless: press."""
import numpy as np

from arbiter_kb.memmod import TaskView


def view(mem):
    n = mem.goal_ordinal(1)
    cube, targets = next(iter(mem.objects("cube")), None), mem.objects("target")
    prepare, wait, press = mem.label("prepare"), mem.label("static"), mem.label("press")
    ok = mem.commands(ok_only=True)
    if cube is None or not targets:
        return TaskView(["The cube or the target was not found."], None)
    path = mem.path(cube, "exec", clean=False)
    centers = {t: mem.mean_xy(t) for t in targets if mem.mean_xy(t) is not None}
    if not centers or len(path.pts) == 0:
        return TaskView(["The cube has not been observed yet."], prepare if not any(c.label == prepare for c in ok) else wait)
    target = min(centers, key=lambda t: np.linalg.norm(path.pts[:, :2] - centers[t], axis=1).min())
    arrivals, now = mem.arrivals(cube, target, 0.03), mem.now()
    dist = np.linalg.norm(path.pts[:, :2] - centers[target], axis=1)
    waits = [c.n_frames for c in ok if c.label == wait and c.n_frames > 0]
    step = float(np.median(waits)) if waits else 20.0  # how long one wait lasts
    latency = min(0.5 * step, 15.0) if waits else 10.0  # assumed delay of the press itself
    period = float(np.median(np.diff(arrivals))) if len(arrivals) >= 2 else None
    t_next = arrivals[-1] + period if period else None
    if len(dist) >= 3 and path.ts[-1] > path.ts[-3]:
        v = (dist[-3] - dist[-1]) / (path.ts[-1] - path.ts[-3])  # approach speed, m per step
        if v > 1e-5 and dist[-1] > 0.03:
            by_speed = now + (dist[-1] - 0.03) / v
            t_next = by_speed if t_next is None else 0.5 * (t_next + by_speed)
    while t_next is not None and period and t_next < now:
        t_next += period
    remaining = n - len(arrivals)
    state = [f"Goal: press as the cube reaches the target for time number {n}. Arrivals so far: {len(arrivals)}"
             + (f" (latest at t={arrivals[-1]})" if arrivals else "") + f"; now t={now}."]
    if any(c.label == press for c in ok):
        return TaskView(state + ["The button was pressed."], None)
    if not any(c.label == prepare for c in ok):
        return TaskView(state, prepare, None, 1.0, "move above the button first")
    if remaining <= 0:
        return TaskView(state, press, None, 0.6, f"arrival {n} already happened: press now")
    if mem.stalled() >= 2 and mem.commands()[-1].label == wait:
        return TaskView(state + ["Waiting no longer advances time."], press, None, 0.9,
                        "waiting does not advance time: press now")
    if t_next is None or (remaining > 1 and not period):
        return TaskView(state, wait, None, 0.9, "the arrival time cannot be predicted yet: wait")
    t_n = t_next + (remaining - 1) * (period or 0.0)
    r = t_n - now
    state.append(f"Arrival {n} is predicted in about {r:.0f} steps; one wait lasts about {step:.0f} steps.")
    if abs(r - latency) <= abs(r - step - latency):
        return TaskView(state, press, None, 0.9, "press now")
    return TaskView(state, wait, None, 0.9, "not yet: wait")
