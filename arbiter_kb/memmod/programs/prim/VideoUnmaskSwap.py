# Recipe: pick the container hiding the first goal colour, put it down, pick the one hiding the second.
from arbiter_kb.memmod.primitives import run

RECIPE = {
    "labels": {"pick": [["pick"]], "put": [["put"]]},
    "roles": {"hider0": {"bind": "hider", "index": 0, "cls": "container"},
              "hider1": {"bind": "hider", "index": 1, "cls": "container"}},
    "steps": [{"do": "pick", "role": "hider0"}, {"do": "put"}, {"do": "pick", "role": "hider1"}],
    "hold": {"verify": False},
}


def view(mem, commit=False):
    recipe = RECIPE
    if len(set(mem.goal_colors())) < 2:  # one colour named: one pick
        recipe = dict(RECIPE, steps=RECIPE["steps"][:1])
    return run(mem, recipe, commit=commit)
