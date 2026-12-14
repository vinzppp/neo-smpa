# file: SwingXtimes.py
from arbiter_kb.memmod import TaskView


def view(mem):
    menu = mem.menu()

    def option(*words):
        labels = mem.labels(*words)
        return labels[0] if labels else None

    pick = option("pick", "cube")
    move = option("move", "target")
    press = option("press", "button")
    put_down = option("put", "table")

    goal_count = max(1, mem.goal_number(default=1))
    counts = mem.counts(ok_only=True)
    picks_done = counts.get(pick, 0) if pick else 0
    moves_done = counts.get(move, 0) if move else 0

    if picks_done == 0 and pick:
        cubes = mem.objects("cube")
        colors = mem.goal_colors()
        matching = [
            obj for obj in cubes
            if colors and mem.cls(obj) == "cube"
            and any(color.lower() in obj.lower() for color in colors[:1])
        ]
        candidates = matching or cubes
        point = None
        if candidates:
            obj = candidates[0]
            if mem.visible(obj):
                point = mem.pixel(obj, phase="exec")
        return TaskView(
            state=["The cube has not yet been picked up."],
            choice=pick if point is not None else None,
            point=point,
            confidence=0.88 if matching else 0.62,
            why="pick up the requested cube",
        )

    if move and moves_done < 2 * goal_count:
        targets = mem.objects("target")
        located = []
        for obj in targets:
            xy = mem.mean_xy(obj, phase="exec")
            if xy is None:
                xy = mem.mean_xy(obj)
            if xy is not None:
                located.append((float(xy[1]), obj))

        if located:
            located.sort()
            # In the robot's world frame, +y is left; the smaller y is right.
            right_obj = located[0][1]
            left_obj = located[-1][1]
            target = right_obj if moves_done % 2 == 0 else left_obj
            point = mem.pixel(target, phase="exec") if mem.visible(target) else None
        else:
            point = None

        if point is not None:
            side = "right" if moves_done % 2 == 0 else "left"
            return TaskView(
                state=[
                    f"Cube picked up; {moves_done} of {2 * goal_count} target moves completed.",
                    f"Next destination is the {side}-side target.",
                ],
                choice=move,
                point=point,
                confidence=0.88,
                why=f"move the cube to the {side}-side target",
            )

        return TaskView(
            state=[f"Cube picked up; {moves_done} of {2 * goal_count} target moves completed."],
            choice=None,
            confidence=0.3,
            why="the target position is not available in the current view",
        )

    if press:
        return TaskView(
            state=["The back-and-forth target motions are complete."],
            choice=press,
            confidence=0.96,
            why="finish by pressing the button",
        )

    return TaskView(
        state=["The requested motions appear complete."],
        choice=put_down,
        confidence=0.2,
        why="no suitable finish command is available",
    )
