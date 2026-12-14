# file: VideoUnmaskSwap.py
from arbiter_kb.memmod import TaskView


def _px(mem, obj):
    if obj is None:
        return None
    p = mem.pixel(obj, phase="exec")
    if p is None:
        p = mem.pixel(obj)
    return [int(round(p[0])), int(round(p[1]))] if p is not None else None


def view(mem):
    pick = mem.label("pick")
    put = mem.label("put")
    colors = []
    for c in mem.goal_colors():
        if c not in colors:
            colors.append(c)
    if not colors:
        colors = [None]

    cmds = mem.commands(ok_only=True)
    picks = [c for c in cmds if c.label == pick]
    puts = [c for c in cmds if c.label == put]
    k = len(picks)
    picked_objs = {c.obj for c in picks if c.obj}
    state = [f"Containers to pick: {len(colors)} ({', '.join(str(c) for c in colors)} cube).",
             f"Picked so far: {k}."]

    if k > len(puts):
        if k < len(colors):
            return TaskView(state=state, choice=put, confidence=0.85,
                            why="put this container down before the next one")
        state.append("All required containers picked.")
        return TaskView(state=state, choice=put, confidence=0.2, why="task should be finished")
    if k >= len(colors):
        state.append("All required containers picked.")
        return TaskView(state=state, choice=pick, confidence=0.1, why="task should be finished")

    color = colors[k]
    cubes = mem.objects("cube", color) if color else mem.objects("cube")
    containers = mem.objects("container")
    ranked = []
    if cubes:
        try:
            ans = mem.belief("Inside", cubes[0])
            probs = dict(ans.probs or {})
            if ans.value is not None and ans.value not in probs:
                probs[ans.value] = ans.conf
            ranked = sorted(((p, o) for o, p in probs.items() if o is not None and o not in picked_objs),
                            key=lambda x: -x[0])
        except Exception:
            ranked = []
    if not ranked:
        rest = [o for o in containers if o not in picked_objs]
        if not rest:
            return TaskView(state=state, choice=None, confidence=0.0, why="no container found")
        ranked = [(1.0 / len(rest), o) for o in rest]
    tot = sum(p for p, _ in ranked) or 1.0
    conf, best = ranked[0]
    conf = conf / tot
    alts = [(pick, _px(mem, o), p / tot) for p, o in ranked[1:3]]
    state.append(f"Now: the container hiding the {color or ''} cube.".replace("  ", " "))
    return TaskView(state=state, choice=pick, point=_px(mem, best), confidence=float(conf),
                    why=f"the video tracks the {color or 'target'} cube under this container",
                    alternatives=alts)
