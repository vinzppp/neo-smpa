# file: RouteStick.py
from arbiter_kb.memmod import TaskView


def view(mem):
    menu = mem.menu()

    def option(*words):
        labels = mem.labels(*words)
        return labels[0] if labels else None

    path = mem.path("ee", phase="demo")
    rotation_score = 0.0
    dy_score = 0.0
    evidence = 0

    for segment in path.segments(by="stops"):
        if segment.length < 0.01:
            continue
        dy_score += segment.dy
        rot = segment.rotation()
        if rot:
            rotation_score += rot * max(segment.length, 0.01)
        evidence += 1

    if not rotation_score and len(path.pts) >= 3:
        pts = path.pts[:, :2]
        center = pts.mean(axis=0)
        centered = pts - center
        rotation_score = sum(
            centered[i, 0] * centered[i + 1, 1]
            - centered[i, 1] * centered[i + 1, 0]
            for i in range(len(centered) - 1)
        )

    direction = "left" if dy_score > 0 else "right"
    rotation = "counterclockwise" if rotation_score > 0 else "clockwise"
    choice = option(direction, rotation)

    if choice is None:
        choice = option("left", "clockwise") or option("right", "clockwise")
        direction, rotation = "left", "clockwise"

    confidence = 0.78 if evidence else 0.48
    return TaskView(
        state=[
            f"Demonstration suggests the route goes toward the {direction}.",
            f"Demonstration suggests circling {rotation}.",
        ],
        choice=choice,
        point=None,
        confidence=confidence,
        why=f"follow the demonstrated {direction}, {rotation} route",
    )
