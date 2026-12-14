"""A menu command with its point -> the grounded subgoal sentence of RoboMME's pi0.5 checkpoint.

The checkpoint `symbolic-grounded-subgoal` (RoboMME/robomme_policy_learning) was trained on the sentences each task
file gives as `subgoal_segment`, with every `<>` filled by a pixel `<y, x>` of the 256 x 256 front image. It knows no
other wording, so the sentences are rebuilt here word for word from what the memory decided: the menu option's action
text, the point, and (where the sentence names them) the colour, the side and the ordinal. Nothing here reads the
simulator. Sources (robomme_env/<Task>.py): SwingXtimes, VideoRepick, VideoUnmaskSwap, RouteStick, StopCube (its
`point` is the place the cube must stop on, its `button` the button).
"""
from __future__ import annotations

import re

ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
COLOURS = r"\b(red|green|blue)\b"  # the cube colours RoboMME names
TASKS = ("SwingXtimes", "VideoRepick", "VideoUnmaskSwap", "RouteStick", "StopCube")


def ordinal(n: int) -> str:
    return ORDINALS[n - 1] if 1 <= n <= len(ORDINALS) else f"{n}th"


def pixel(point) -> str | None:
    """`<y, x>` as RoboMME writes it (DemonstrationWrapper: integers, y first), or None without a usable point."""
    try:
        y, x = int(round(float(point[0]))), int(round(float(point[1])))
    except (TypeError, ValueError, IndexError):
        return None
    return f"<{y}, {x}>"


def step_of(state: list) -> int | None:
    """The step number the step table reports as its first state line ("step 3 of 9")."""
    m = re.match(r"step (\d+) of \d+", str(state[0])) if state else None
    return int(m.group(1)) if m else None


def side_of(why: str) -> str | None:
    """The side a move goes to: the table's role of the step ("move right"; primitives.run's `why`)."""
    words = str(why or "").split()
    return words[-1] if words and words[-1] in ("left", "right") else None


class Translator:
    """One episode's sentences. It counts how many different steps of the table have asked for the same thing, which
    is the sentence's ordinal ("for the second time") and, for VideoUnmaskSwap, which goal colour is meant."""

    def __init__(self, task: str, goal: str, free: bool = False):
        """`free`: a sentence whose point is missing is given without coordinates, word for word the subgoal's
        `name` in the task file: what the benchmark itself says when it cannot place the object
        (DemonstrationWrapper, a placeholder without a centre). Off: such a sentence is None."""
        if task not in TASKS:
            raise ValueError(f"no pi0.5 subgoal sentences for {task}")
        self.task, self.colours, self.free = task, re.findall(COLOURS, str(goal).lower()), free
        self.steps: dict[str, list] = {}

    def nth(self, key: str, step, again: bool = False) -> int:
        """1-based count of the different steps that asked for `key`. A step given again (its check failed) keeps
        its number; `again` (the table re-picks an object it lost) adds no new one."""
        seen = self.steps.setdefault(key, [])
        if step not in seen and not (again and seen):
            seen.append(step)
        return seen.index(step) + 1 if step in seen else len(seen)

    def sentence(self, action: str, point=None, state: list | None = None, why: str = "", button=None) -> str | None:
        """The sentence for the menu option `action`, or None when a part it needs is missing (no point, no colour
        in the goal, no side, no button seen): the caller ends the episode there, as with a missing NEXT."""
        state = list(state or [])
        step, again = step_of(state), any("not held" in str(s) for s in state)
        at, press, colour = pixel(point), pixel(button), self.colours[0] if self.colours else None
        if self.task == "RouteStick":
            return action if action.startswith("move to the nearest ") else None
        if self.task == "SwingXtimes":
            if action == "pick up the cube":
                if self.free and colour and not at:
                    return f"pick up the {colour} cube"
                return f"pick up the {colour} cube at {at}" if at and colour else None
            if action == "move to the top of the target":
                side = side_of(why)
                if self.free and side and not at:
                    return f"move to the top of the {side}-side target for the {ordinal(self.nth(side, step))} time"
                if not (at and side):
                    return None
                return f"move to the top of the {side}-side target at {at} for the {ordinal(self.nth(side, step))} time"
            if action == "put the cube on the table":
                return f"put the {colour} cube on the table" if colour else None
            if action == "press the button":
                return f"press the button at {press}" if press else "press the button" if self.free else None
        if self.task == "VideoRepick":
            if action == "pick up the cube":
                if self.free and not at:
                    return f"pick up the correct cube for the {ordinal(self.nth('pick', step, again))} time"
                return f"pick up the correct cube at {at} for the {ordinal(self.nth('pick', step, again))} time" \
                    if at else None
            if action == "put it down":
                return "put it down"
            if action == "press the button to finish":
                return f"press the button at {press} to finish" if press else \
                    "press the button to finish" if self.free else None
        if self.task == "VideoUnmaskSwap":
            if action == "pick up the container":
                k = self.nth("pick", step, again)
                if self.free and not at and k <= len(self.colours):
                    return f"pick up the container that hides the {self.colours[k - 1]} cube"
                return f"pick up the container at {at} that hides the {self.colours[k - 1]} cube" \
                    if at and k <= len(self.colours) else None
            if action == "put down the container":
                return "put down the container"
        if self.task == "StopCube":
            if action == "move to the top of the button to prepare":
                return f"move to the top of the button at {press} to prepare" if press else \
                    action if self.free else None
            if action == "remain static":
                return action
            if action == "press button to stop the cube":
                return f"press the button to stop the cube on the target at {at}" if at else \
                    "press the button to stop the cube on the target" if self.free else None
        return None
