# file: StopCube.py
from arbiter_kb.memmod import TaskView


def view(mem):
    def option(*words):
        labels = mem.labels(*words)
        return labels[0] if labels else None

    prepare = option("button", "prepare")
    remain = option("remain", "static")
    press = option("press", "button")

    ordinal = max(1, mem.goal_ordinal(default=1))
    counts = mem.counts(ok_only=True)

    if prepare and counts.get(prepare, 0) == 0:
        return TaskView(
            state=["The button has not yet been prepared."],
            choice=prepare,
            confidence=0.95,
            why="move to the button and prepare to stop the cube",
        )

    cubes = mem.objects("cube")
    targets = mem.objects("target")
    best_pair = None
    best_arrivals = []

    for cube in cubes:
        for target in targets:
            arrivals = mem.arrivals(cube, target, phase="exec")
            if len(arrivals) > len(best_arrivals):
                best_pair = (cube, target)
                best_arrivals = arrivals

    seen_count = len(best_arrivals)
    if seen_count >= ordinal and press:
        return TaskView(
            state=[
                f"The cube has reached the target {seen_count} times.",
                f"Stop it on target arrival {ordinal}.",
            ],
            choice=press,
            confidence=0.91,
            why="press now at the requested target arrival",
        )

    return TaskView(
        state=[
            f"The cube has reached the target {seen_count} of {ordinal} required times.",
            "Wait for the next target arrival.",
        ],
        choice=remain,
        confidence=0.82 if best_pair is not None else 0.55,
        why="remain still until the requested arrival",
    )
