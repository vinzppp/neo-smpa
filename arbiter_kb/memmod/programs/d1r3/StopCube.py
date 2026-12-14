# file: StopCube.py
from arbiter_kb.memmod import TaskView


def _view(mem):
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
    n_wait = sum(1 for c in ok if c.label == L_static)

    state = [f"goal: stop the cube at its visit number {N} to the target",
             "rule: keep choosing 'remain static' while it still runs; each wait is timed "
             "so the press comes at the right visit",
             "press the button only when 'remain static' is refused (no_op); "
             "pressing earlier stops the cube at a wrong visit"]

    if pressed:
        state.append("button already pressed")
        return TaskView(state=state, choice=None, confidence=0.2, why="already pressed")
    if not prepared:
        return TaskView(state=state, choice=L_prep, confidence=0.95,
                        why="first move above the button")
    if static_refused:
        state.append("'remain static' was just refused: this is the moment to press, NOW")
        return TaskView(state=state, choice=L_press, confidence=0.97,
                        why="waiting is no longer possible, so the right visit is now: press")
    state.append(f"waits done so far: {n_wait}; 'remain static' still runs, so keep waiting")
    return TaskView(state=state, choice=L_static, confidence=0.92,
                    why="not yet the right visit: remain static")


def view(mem):
    try:
        return _view(mem)
    except Exception:
        return TaskView(state=["memory program error"], choice=None, confidence=0.0,
                        why="internal error")
