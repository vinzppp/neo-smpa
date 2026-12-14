"""Reference task program (written by the framework's author, who had read the RouteStick failure analysis: not a
blind design). The demonstration's hand path is cut at visits to the targets; each move is left/right by its
sideways displacement and clockwise/counterclockwise by the area it sweeps; executed commands tick moves off."""
import numpy as np

from arbiter_kb.memmod import TaskView


def plan(mem):
    if "plan" not in mem.cache:
        places = {o: mem.mean_xy(o, "demo") for o in mem.objects() if any(w in (mem.cls(o) or "") for w in ("target", "waypoint"))}
        places = {o: xy for o, xy in places.items() if xy is not None}
        moves = []
        for seg in mem.path("ee", "demo").segments(by="visits", places=places):
            a = seg.pts[0, :2] if seg.start is None else places[seg.start]
            b = places[seg.end]
            if abs(b[1] - a[1]) < (0.03 if seg.start is None else 0.01):
                continue
            rot = seg.rotation(center=(np.asarray(a) + np.asarray(b)) / 2)
            moves.append(("left" if b[1] > a[1] else "right", "counterclockwise" if rot > 0 else "clockwise"))
        mem.cache["plan"] = moves
    return mem.cache["plan"]


def view(mem):
    moves, done = plan(mem), len(mem.commands(ok_only=True))
    if not moves:
        return TaskView(["Demonstrated route: could not be decoded."], None)
    label = lambda side, rot: mem.label(side, " " + rot)
    state = [f"Demonstrated route, {len(moves)} moves (left = the robot's left):"]
    state += [f"  {k + 1}. {s.upper()}, {r} = option {label(s, r)}" + (" (done)" if k < done else " <- NEXT" if k == done else "")
              for k, (s, r) in enumerate(moves)]
    if done >= len(moves):
        return TaskView(state + ["All demonstrated moves are done."], None)
    side, rot = moves[done]
    return TaskView(state, label(side, rot), None, 1.0, f"move {done + 1} of {len(moves)} = {side.upper()}, {rot}")
