# Recipe: move above the button, wait while waiting is allowed, press when it is refused.
from arbiter_kb.memmod.primitives import run

RECIPE = {
    "labels": {"prep": [["prepare"], ["top", "button"]], "wait": [["static"], ["remain"]],
               "press": [["press", "stop"], ["press"]]},
    "steps": [{"do": "prep"}, {"do": "wait", "wait": True}, {"do": "press", "terminal": True}],
}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
