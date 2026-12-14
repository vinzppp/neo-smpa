# Recipe: replay the demo's path, move by move (side and rotation from the menu).
from arbiter_kb.memmod.primitives import run

RECIPE = {"labels": {}, "steps": [{"replay": "demo_path"}]}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
