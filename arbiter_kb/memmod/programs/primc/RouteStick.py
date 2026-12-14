# Recipe (prim + pre/done): replay the demo's path, move by move; a move is done when the hand ends nearer its place
# than any other place of the demo path ("arrived" without a radius). The rotation sense cannot be checked.
from arbiter_kb.memmod.primitives import run

RECIPE = {"labels": {}, "steps": [{"replay": "demo_path", "done": [["arrived", {}]]}]}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
