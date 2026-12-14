# file: VideoUnmaskSwap.py
from arbiter_kb.memmod import TaskView


def view(mem):
    def option(*words):
        labels = mem.labels(*words)
        return labels[0] if labels else None

    pick = option("pick", "container")
    put_down = option("put", "container")
    colors = mem.goal_colors()
    if not colors:
        colors = []

    counts = mem.counts(ok_only=True)
    picks_done = counts.get(pick, 0) if pick else 0
    puts_done = counts.get(put_down, 0) if put_down else 0
    requested = len(colors)

    if requested == 0:
        return TaskView(
            state=["The requested hidden cube color is unclear."],
            choice=None,
            confidence=0.2,
            why="cannot identify which container to pick",
        )

    if picks_done >= requested:
        return TaskView(
            state=["All requested containers have been picked up."],
            choice=None,
            confidence=0.95,
            why="the requested container pickups are complete",
        )

    # Put down each container before proceeding to the next requested color.
    if picks_done > puts_done:
        return TaskView(
            state=[
                f"Container pickup {picks_done} of {requested} completed.",
                "Put this container down before searching for the next one.",
            ],
            choice=put_down,
            confidence=0.92 if put_down else 0.3,
            why="set down the current container before the next pickup",
        )

    color = colors[picks_done]
    cubes = mem.objects("cube", color=color)
    if not cubes:
        cubes = [
            obj for obj in mem.objects("cube")
            if color.lower() in obj.lower()
        ]

    best_container = None
    best_confidence = 0.0
    for cube in cubes:
        answer = mem.belief("Inside", cube)
        if answer.value is not None and answer.conf > best_confidence:
            best_container = answer.value
            best_confidence = answer.conf

    point = None
    if best_container is not None and mem.visible(best_container):
        point = mem.pixel(best_container, phase="exec")

    return TaskView(
        state=[
            f"Find the container hiding the {color} cube.",
            f"This is requested pickup {picks_done + 1} of {requested}.",
        ],
        choice=pick if point is not None else None,
        point=point,
        confidence=min(best_confidence, 0.98) if point is not None else 0.25,
        why=f"pick up the container believed to hide the {color} cube",
    )
