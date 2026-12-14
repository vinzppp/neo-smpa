"""E1 bsg2 view: goal parsing, identity through moves, no world coordinates, task progress, motion decoding."""
import re

import numpy as np

from arbiter_kb.bsg2_memory import BSG2Memory, parse_goal
from arbiter_kb.params import Params
from arbiter_kb.types import EpisodeMeta, FrameObs, ObjObs

COORDS = re.compile(r"-?\d+\.\d+\s*,\s*-?\d+\.\d+")  # an (x, y[, z]) world triple or pair


def obj(oid, cls, xyz, visible=True):
    xyz = np.asarray(xyz, float)
    uv = np.array([128 + 400 * xyz[1], 128 - 400 * xyz[0]])  # any fixed projection will do
    return ObjObs(oid, cls, visible, xyz if visible else None, uv if visible else None, 1.0)


def frame(t, objects, ee, width=0.08, video=False):
    return FrameObs(t, {o.id: o for o in objects}, np.asarray(ee, float), width, video)


def memory(task, goal, objects):
    m = BSG2Memory(Params(), task)
    m.reset(EpisodeMeta("robomme_common", 0, "val", goal, objects, None, None))
    return m


def test_parse_goal_templates():
    assert parse_goal("VideoRepick", "watch the video carefully, then repeatedly pick up and put down the same block "
                      "that was previously picked up for three times, finally ...")["cycles"] == 3
    assert parse_goal("VideoRepick", "... pick up the same cube that was previously picked up twice, and ...")[
        "cycles"] == 2
    assert parse_goal("VideoRepick", "... pick up the same block that was previously picked up again, ...")[
        "cycles"] == 1
    g = parse_goal("SwingXtimes", "pick up the red cube, move it to the top of the right-side target, then move it "
                   "to the top of the left-side target, repeating this back-and-forth motion two times, finally ...")
    assert g == {"repeats": 2, "color": "red"}
    assert parse_goal("SwingXtimes", "pick up the blue cube, move it to the right-side target and then put it down "
                      "on the left-side target, then press the button to stop")["repeats"] == 1
    assert parse_goal("StopCube", "press the button to stop the cube just as it reaches the target for the fourth "
                      "time")["ordinal"] == 4
    assert parse_goal("VideoUnmaskSwap", "watch the video carefully, then pick up the container hiding the blue "
                      "cube, finally pick up another container hiding the red cube")["colors"] == ["blue", "red"]


def _repick_episode():
    cubes = {"cube_0": [0.0, -0.1, 0.02], "cube_1": [0.0, 0.0, 0.02], "cube_2": [0.0, 0.1, 0.02]}
    m = memory("VideoRepick", "watch the video carefully, then repeatedly pick up and put down the same block that "
               "was previously picked up for two times, finally put it down and press the button to stop",
               [(k, "cube", {}) for k in cubes] + [("button_0", "button", {})])
    frames, t = [], 0

    def scene(over=None):
        pos = {**cubes, **(over or {})}
        return [obj(k, "cube", v) for k, v in pos.items()] + [obj("button_0", "button", [-0.2, 0.0, 0.0])]

    for _ in range(6):  # the hand comes down onto cube_1
        frames.append(frame(t, scene(), [0.0, 0.0, 0.03], video=True)); t += 1
    for w in (0.05, 0.04, 0.04, 0.04):  # closes on it and settles holding it
        frames.append(frame(t, scene(), [0.0, 0.0, 0.03], width=w, video=True)); t += 1
    for w in (0.04, 0.08, 0.08):  # puts it down again
        frames.append(frame(t, scene(), [0.0, 0.0, 0.03], width=w, video=True)); t += 1
    for i in range(1, 11):  # cube_1 and cube_0 swap places
        a = np.array(cubes["cube_1"]) + (np.array(cubes["cube_0"]) - cubes["cube_1"]) * i / 10
        b = np.array(cubes["cube_0"]) + (np.array(cubes["cube_1"]) - cubes["cube_0"]) * i / 10
        frames.append(frame(t, scene({"cube_1": a + [0.03 * np.sin(np.pi * i / 10), 0, 0], "cube_0": b}),
                            [0.0, 0.0, 0.3], video=True)); t += 1
    swapped = {"cube_1": cubes["cube_0"], "cube_0": cubes["cube_1"]}
    for _ in range(5):
        frames.append(frame(t, scene(swapped), [0.0, 0.0, 0.3], video=True)); t += 1
    m.feed(frames)
    return m, t, scene(swapped), swapped


def test_video_repick_identity_follows_the_swap_and_no_world_coordinates():
    m, _, _, _ = _repick_episode()
    text = m.text()
    assert "DEMONSTRATION-PICKED CUBE: cube_1" in text
    assert "cube_1 moved to the former place of cube_0" in text
    assert "cycles of cube_1: 0 of 2 required" in text
    assert not COORDS.search(text.split("Visible object-to-pixel lookup")[0])


def test_video_repick_counts_execution_cycles_only():
    m, t, scene_objs, swapped = _repick_episode()
    at = swapped["cube_1"]
    m.set_menu([{"label": "a", "action": "pick up the cube", "need_parameter": True}])
    uv = next(o.uv for o in scene_objs if o.id == "cube_1")
    m.chose({"choice": "a", "point": [uv[1], uv[0]]}, m.menu)
    frames = []
    for w in (0.08, 0.05, 0.04, 0.04, 0.04):
        frames.append(frame(t, scene_objs, at, width=w)); t += 1
    m.feed(frames)
    m.executed("executed", "ongoing")
    m.feed([frame(t + i, scene_objs, at, width=w) for i, w in enumerate((0.04, 0.08, 0.08))])
    text = m.text()
    assert "a: pick up the cube -> selected cube_1 -> executed" in text
    assert "cycles of cube_1: 1 of 2 required" in text


def test_stop_cube_passages_and_timing():
    m = memory("StopCube", "press the button to stop the cube just as it reaches the target for the fourth time",
               [("cube_0", "cube", {}), ("target_0", "target", {}), ("button_0", "button", {})])
    frames = []
    for t in range(0, 200):  # one way takes 60 steps; passes over the target at t = 30, 90, 150
        s = -0.3 * np.cos(np.pi * t / 60)
        frames.append(frame(t, [obj("cube_0", "cube", [s * 0.6, s * 0.8, 0.02]), obj("target_0", "target", [0, 0, 0]),
                                obj("button_0", "button", [-0.2, 0, 0])], [0, 0, 0.3]))
    m.feed(frames)
    passes = m.passages("target_0")
    assert np.allclose(passes, [30, 90, 150], atol=1)
    text = m.text()
    assert "arrivals so far: 3" in text and "next arrival (number 4) expected at t~210" in text
    assert not COORDS.search(text.split("Visible object-to-pixel lookup")[0])


def test_route_stick_decodes_side_and_turn():
    sticks = [("cube_0", [0.0, -0.035, 0.05]), ("cube_1", [0.0, 0.035, 0.05])]
    m = memory("RouteStick", "watch the video carefully, then use the stick attached to the robot to navigate around "
               "the sticks on the table, following the same path", [(k, "cube", {}) for k, _ in sticks])
    menu = [{"label": "a", "action": "move to the nearest left target by circling around the stick clockwise"},
            {"label": "b", "action": "move to the nearest right target by circling around the stick clockwise"},
            {"label": "c", "action": "move to the nearest left target by circling around the stick counterclockwise"},
            {"label": "d", "action": "move to the nearest right target by circling around the stick counterclockwise"}]
    m.set_menu(menu)
    scene = [obj(k, "cube", v) for k, v in sticks]
    frames = []
    # demo: from y=-0.07 to y=0 round cube_0 on the far side (x > 0), toward the robot's left
    for i, a in enumerate(np.linspace(-np.pi / 2, np.pi / 2, 20)):
        frames.append(frame(i, scene, [0.035 * np.cos(a), -0.035 + 0.035 * np.sin(a), 0.07], video=True))
    m.feed(frames)
    moves = m.route_moves(True)
    assert [(x["stick"], x["toward"], x["turn"]) for x in moves] == [("cube_0", "left", "counterclockwise")]
    assert "demonstrated path c" in m.text()


def test_swing_progress_counts_visits_in_the_required_order():
    m = memory("SwingXtimes", "pick up the red cube, move it to the top of the right-side target, then move it to the "
               "top of the left-side target, repeating this back-and-forth motion two times, finally press the button "
               "to stop", [("cube_red", "cube", {"color": "red"}), ("target_0", "target", {}),
                           ("target_1", "target", {}), ("button_0", "button", {})])
    scene = [obj("cube_red", "cube", [0.1, 0.0, 0.02]), obj("target_0", "target", [0.0, -0.15, 0.0]),
             obj("target_1", "target", [0.0, 0.15, 0.0]), obj("button_0", "button", [-0.2, 0.0, 0.0])]
    m.feed([frame(0, scene, [0, 0, 0.3])])
    px = {o.id: [o.uv[1], o.uv[0]] for o in scene}
    right = min(("target_0", "target_1"), key=lambda k: px[k][1])  # smaller image x
    left = ({"target_0", "target_1"} - {right}).pop()
    menu = [{"label": "a", "action": "pick up the cube"}, {"label": "b", "action": "move to the top of the target"}]
    m.set_menu(menu)
    for label, target in (("a", "cube_red"), ("b", right), ("b", right), ("b", left)):
        m.chose({"choice": label, "point": px[target]}, menu)
        m.executed("executed", "ongoing")
    text = m.text()
    assert f"right-side target = {right}" in text
    assert "target visits in the required order: 2 of 4" in text and "1 out of order or repeated" in text
    assert f"next target in the order: right-side target ({right})" in text
    assert not COORDS.search(text.split("Visible object-to-pixel lookup")[0])


def test_stop_cube_times_with_one_arrival_and_one_turnaround():
    m = memory("StopCube", "press the button to stop the cube just as it reaches the target for the second time",
               [("cube_0", "cube", {}), ("target_0", "target", {})])
    m.feed([frame(t, [obj("cube_0", "cube", [0.0, -0.3 * np.cos(np.pi * t / 120), 0.02]),
                      obj("target_0", "target", [0, 0, 0])], [0, 0, 0.3]) for t in range(151)])
    assert np.allclose(m.reversals(), [120], atol=2)
    text = m.text()
    assert "arrivals so far: 1 at t=60" in text
    assert "next arrival (number 2) expected at t~180, about 30 steps after now (t=150)" in text
