# Recipe: pick the goal-coloured cube, visit right then left target N times, put it down, press the button.
from arbiter_kb.memmod.primitives import run

RECIPE = {
    "labels": {"pick": [["pick"]], "move": [["top", "target"], ["target"]], "put": [["put"]], "press": [["press"]]},
    "roles": {"cube": {"bind": "colour", "cls": "cube"},
              "targets": {"bind": "extremes", "cls": "target", "sides": ["right", "left"]}},
    "need": ["right", "left"],
    "steps": [{"do": "pick", "role": "cube"},
              {"repeat": "goal_number", "body": [{"do": "move", "role": "right", "visit": 0.1},
                                                 {"do": "move", "role": "left", "visit": 0.1}]},
              {"do": "put"}, {"do": "press", "terminal": True}],
    "hold": {"verify": True, "lift": "role"},
}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
