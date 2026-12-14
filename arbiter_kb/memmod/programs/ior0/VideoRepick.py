# file: VideoRepick.py
from collections import Counter
import numpy as np
from arbiter_kb.memmod import TaskView


def _px(mem, obj):
    if obj is None:
        return None
    p = mem.pixel(obj, phase="exec")
    if p is None:
        p = mem.pixel(obj)
    return [int(round(p[0])), int(round(p[1]))] if p is not None else None


def _demo_block(mem):
    if "block" in mem.cache:
        return mem.cache["block"]
    cand = None
    try:
        lifts = mem.lifts(phase="demo", cls="cube")
        if lifts:
            cnt = Counter(l.obj for l in lifts)
            cand = max(cnt, key=lambda o: (cnt[o], max(l.dz for l in lifts if l.obj == o)))
    except Exception:
        cand = None
    if cand is None:
        ev = [e.obj for e in mem.events("pick_up", phase="demo") if e.obj and e.obj != "unknown"]
        if ev:
            cand = Counter(ev).most_common(1)[0][0]
    pos = None
    if cand is not None:
        for f in reversed(mem.frames("demo")):
            o = f.obs.objects.get(cand)
            if o is not None and o.visible and o.xyz is not None:
                pos = np.asarray(o.xyz)[:2]
                break
    if mem.exec_start() is not None:
        mem.cache["block"] = (cand, pos)
    return cand, pos


def _match_exec(mem, cand, pos):
    exec_cubes = [c for c in mem.objects("cube") if mem.pixel(c, phase="exec") is not None]
    if not exec_cubes:
        return cand, 0.4
    if pos is None:
        return (cand if cand in exec_cubes else exec_cubes[0]), 0.4
    best, bd = None, 1e9
    for c in exec_cubes:
        xy = mem.mean_xy(c, "exec")
        if xy is None:
            continue
        d = float(np.linalg.norm(np.asarray(xy)[:2] - pos))
        if c == cand and d < 0.05:
            return c, 0.9
        if d < bd:
            bd, best = d, c
    if best is None:
        return (cand if cand in exec_cubes else exec_cubes[0]), 0.4
    return best, (0.8 if bd < 0.05 else 0.5)


def view(mem):
    n = max(1, mem.goal_number(1))
    pick = mem.label("pick")
    put = mem.label("put")
    press = mem.label("press") or mem.label("button")

    cmds = mem.commands(ok_only=True)
    picks = [c for c in cmds if c.label == pick]
    puts = [c for c in cmds if c.label == put]
    if any(c.label == press for c in cmds):
        return TaskView(state=["Button already pressed."], choice=press, confidence=0.2,
                        why="task should be finished")
    state = [f"Goal: pick up and put down the video's block {n} time(s), then press the button.",
             f"Picks done: {len(picks)}, put-downs: {len(puts)}."]

    if len(picks) > len(puts):
        return TaskView(state=state, choice=put, confidence=0.85, why="the block is held, put it down")
    if len(picks) >= n:
        return TaskView(state=state, choice=press, confidence=0.85,
                        why="all repeats done, press the button")

    cand, pos = _demo_block(mem)
    if picks and picks[-1].obj and mem.pixel(picks[-1].obj, phase="exec") is not None:
        target, conf = picks[-1].obj, 0.85
    else:
        target, conf = _match_exec(mem, cand, pos)
    point = _px(mem, target)
    if point is None:
        return TaskView(state=state + ["The video's block was not found."], choice=pick,
                        confidence=0.1, why="block unknown")
    alts = []
    for c in mem.objects("cube"):
        if c != target and mem.pixel(c, phase="exec") is not None:
            alts.append((pick, _px(mem, c), 0.1))
    return TaskView(state=state, choice=pick, point=point, confidence=conf,
                    why="this is the block the video picked up", alternatives=alts[:2])
