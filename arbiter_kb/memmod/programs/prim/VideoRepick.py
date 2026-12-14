# Recipe: N times pick the cube the demo picked and put it down, then press the button.
from arbiter_kb.memmod.primitives import run

RECIPE = {
    "labels": {"pick": [["pick"]], "put": [["put"]], "press": [["press"]]},
    "roles": {"seen": {"bind": "demo_grasp", "cls": "cube"}},
    "steps": [{"repeat": "goal_number", "body": [{"do": "pick", "role": "seen"}, {"do": "put"}]},
              {"do": "press", "terminal": True}],
    "hold": {"verify": True, "lift": "class"},
}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
