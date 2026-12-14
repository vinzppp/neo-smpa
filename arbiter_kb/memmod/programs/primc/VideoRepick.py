# Recipe (prim + pre/done): N times pick the cube the demo picked and put it down, then press the button.
# Check names and what each one blocks or lets pass: primitives.CHECKS (ai/plans/stage_monitor.md sections 2-4).
from arbiter_kb.memmod.primitives import run

RECIPE = {
    "labels": {"pick": [["pick"]], "put": [["put"]], "press": [["press"]]},
    "roles": {"seen": {"bind": "demo_grasp", "cls": "cube"}},
    "steps": [{"repeat": "goal_number", "body": [
                  {"do": "pick", "role": "seen", "pre": [["anchor_seen", {}], ["follow_kept", {}]],
                   "done": [["grasped", {}]]},
                  {"do": "put", "done": [["released", {}]]}]},
              {"do": "press", "terminal": True}],
    "hold": {"verify": True, "lift": "class"},
}


def view(mem, commit=False):
    return run(mem, RECIPE, commit=commit)
