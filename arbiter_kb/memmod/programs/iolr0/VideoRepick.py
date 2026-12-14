# file: VideoRepick.py
from arbiter_kb.memmod import TaskView


def view(mem):
    def option(*words):
        labels = mem.labels(*words)
        return labels[0] if labels else None

    pick = option("pick", "cube")
    put_down = option("put", "down")
    finish = option("press", "button")

    repeat_count = max(1, mem.goal_number(default=1))
    counts = mem.counts(ok_only=True)
    picks_done = counts.get(pick, 0) if pick else 0
    puts_done = counts.get(put_down, 0) if put_down else 0

    # Identify the cube lifted in the demonstration, preferring direct lift
    # evidence and then a recorded demo pick-up event.
    lift_score = {}
    for lift in mem.lifts(phase="demo", cls="cube"):
        lift_score[lift.obj] = lift_score.get(lift.obj, 0.0) + max(lift.dz, 0.01)

    for event in mem.events("pick_up", phase="demo"):
        if event.obj and event.obj != "unknown":
            lift_score[event.obj] = lift_score.get(event.obj, 0.0) + 1.0

    candidates = mem.objects("cube")
    selected = max(lift_score, key=lift_score.get) if lift_score else None
    if selected not in candidates:
        selected = None

    if selected is None and candidates:
        inventory = {item["id"]: item for item in mem.inventory()}
        selected = max(
            candidates,
            key=lambda obj: (
                inventory.get(obj, {}).get("demo_frames", 0),
                inventory.get(obj, {}).get("moved_m", 0.0),
            ),
        )

    if picks_done < repeat_count and picks_done == puts_done:
        point = None
        if selected is not None and mem.visible(selected):
            point = mem.pixel(selected, phase="exec")
        confidence = 0.88 if selected in lift_score else 0.62
        return TaskView(
            state=[
                f"Repeat {picks_done + 1} of {repeat_count}.",
                "Pick the same cube that was lifted in the demonstration.",
            ],
            choice=pick if point is not None else None,
            point=point,
            confidence=confidence if point is not None else 0.25,
            why="pick up the demonstrated cube again",
        )

    if puts_done < picks_done:
        return TaskView(
            state=[
                f"Repeat {picks_done} of {repeat_count} picked up.",
                "Put the cube down before the next repetition.",
            ],
            choice=put_down,
            confidence=0.93 if put_down else 0.25,
            why="put down the cube to complete this repetition",
        )

    if picks_done >= repeat_count and puts_done >= repeat_count:
        return TaskView(
            state=["All requested pick-up and put-down repetitions are complete."],
            choice=finish,
            confidence=0.96 if finish else 0.2,
            why="finish by pressing the button",
        )

    return TaskView(
        state=["The demonstrated cube or its current state is unclear."],
        choice=None,
        confidence=0.25,
        why="cannot determine the next safe command",
    )
