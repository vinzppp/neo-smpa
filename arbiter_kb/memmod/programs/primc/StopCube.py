# Recipe (prim + pre/done): move above the button, wait while waiting is allowed, press when it is refused.
# No check: "arrived" above the button has no radius in the design (only SwingXtimes has one), the wait is P5 and
# the press ends the episode. Same steps as prim/StopCube.py.
from arbiter_kb.memmod.primitives import run

RECIPE = {
    "labels": {"prep": [["prepare"], ["top", "button"]], "wait": [["static"], ["remain"]],
               "press": [["press", "stop"], ["press"]]},
    "steps": [{"do": "prep"}, {"do": "wait", "wait": True}, {"do": "press", "terminal": True}],
}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
