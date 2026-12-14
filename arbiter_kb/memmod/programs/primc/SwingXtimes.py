# Recipe (prim + pre/done): pick the goal-coloured cube, visit right then left target N times, put it down, press.
# Check names and what each one blocks or lets pass: primitives.CHECKS (ai/plans/stage_monitor.md sections 2-4).
from arbiter_kb.memmod.primitives import run

RECIPE = {
    "labels": {"pick": [["pick"]], "move": [["top", "target"], ["target"]], "put": [["put"]], "press": [["press"]]},
    "roles": {"cube": {"bind": "colour", "cls": "cube"},
              "targets": {"bind": "extremes", "cls": "target", "sides": ["right", "left"]}},
    "steps": [{"do": "pick", "role": "cube", "done": [["grasped", {}]]},
              {"repeat": "goal_number", "body": [
                  {"do": "move", "role": "right", "pre": [["places", {"k": 2}]],
                   "done": [["arrived", {"r": 0.1}], ["grasped", {}]]},
                  {"do": "move", "role": "left", "pre": [["places", {"k": 2}]],
                   "done": [["arrived", {"r": 0.1}], ["grasped", {}]]}]},
              {"do": "put", "done": [["released", {}]]}, {"do": "press", "terminal": True}],
    "hold": {"verify": True, "lift": "role"},
}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
