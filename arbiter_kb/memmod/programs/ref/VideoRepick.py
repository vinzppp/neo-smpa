"""Reference task program (not a blind design). The block to pick is the cube lifted highest in the demonstration
(by identity, never by place). A pick counts when that cube was lifted during the execution phase."""
from arbiter_kb.memmod import TaskView


def view(mem):
    n = mem.goal_number(1)
    pick, put, press = mem.label("pick"), mem.label("put"), mem.label("press")
    if "block" not in mem.cache:
        demo = sorted(mem.lifts("demo", cls="cube"), key=lambda l: -l.dz)
        grasped = [e.obj for e in mem.events("pick_up", "demo") if e.obj in mem.objects("cube")]
        mem.cache["block"] = demo[0].obj if demo else grasped[0] if grasped else None
    block = mem.cache["block"]
    if block is None:
        return TaskView(["The block picked up in the demonstration could not be identified."], None)
    lifts = mem.lifts("exec", cls="cube")
    good = [l for l in lifts if l.obj == block]
    wrong = [l for l in lifts if l.obj != block]
    ok = mem.commands(ok_only=True)
    last = next((c for c in reversed(ok) if c.label in (pick, put)), None)
    holding = bool(lifts and lifts[-1].ongoing) or (last is not None and last.label == pick and mem.held() is not None)
    state = [f"Goal: pick up and put down the demonstration's block {n} time(s), then press the button.",
             f"The demonstration's block is {block}. Correct pick-ups so far: {len(good)} of {n}. Holding now: {'yes' if holding else 'no'}."]
    if wrong:
        state.append(f"Warning: {len(wrong)} pick-up(s) lifted another block ({wrong[-1].obj}).")
    if any(c.label == press for c in ok):
        return TaskView(state + ["The button was pressed."], None)
    if holding:
        return TaskView(state, put, None, 1.0, "put it down")
    if len(good) < n:
        return TaskView(state, pick, mem.pixel(block), 1.0, f"pick up block {block}")
    return TaskView(state, press, None, 1.0, "all pick-ups done: press the button to finish")
