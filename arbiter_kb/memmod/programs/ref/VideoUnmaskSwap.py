"""Reference task program (not a blind design). For each colour the goal names, in order: pick up the container
that belief("Inside", cube) says hides that cube, then put it down. The belief's probability is the confidence."""
import re

from arbiter_kb.memmod import TaskView


def view(mem):
    colors = re.findall(r"(?:hiding|hides) the (\w+) cube", mem.goal().lower())
    pick, put = mem.label("pick"), mem.label("put")
    ok = mem.commands(ok_only=True)
    picks, puts = [c for c in ok if c.label == pick], [c for c in ok if c.label == put]
    state = [f"Goal: pick up, in order, the containers hiding the {', '.join(colors)} cube(s). Pick-ups done: {len(picks)} of {len(colors)}."]
    if len(picks) > len(puts) and len(picks) < len(colors):
        return TaskView(state, put, None, 1.0, "put the container down before the next pick")
    if len(picks) >= len(colors):
        return TaskView(state + ["Every requested container has been picked up."], None)
    color = colors[len(picks)]
    cube = next(iter(mem.objects("cube", color)), None)
    used = {c.obj for c in picks}
    ans = mem.belief("Inside", cube) if cube else None
    ranked = sorted(((p, b) for b, p in (ans.probs.items() if ans else []) if b is not None and mem.pixel(b)), reverse=True)
    if not ranked:  # no belief: any container not picked yet, and say that it is a guess
        ranked = [(0.0, b) for b in mem.objects("container") if b not in used and mem.pixel(b)]
    if not ranked:
        return TaskView(state + [f"The container hiding the {color} cube is unknown."], None)
    p, best = ranked[0]
    state.append(f"The {color} cube is believed to be under container {best} (probability {p:.0%}).")
    return TaskView(state, pick, mem.pixel(best), float(p), f"pick up the container hiding the {color} cube",
                    [(pick, mem.pixel(b), float(q)) for q, b in ranked[1:3]])
