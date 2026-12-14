"""Memory module (arbiter_kb/memmod): L1 flags, L2 facts, belief providers, L3 rendering and guards, the reference
task programs on scripted episodes, replay. Synthetic frames only."""
import pickle
import re

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from arbiter_kb.detectors import Detectors
from arbiter_kb.memmod import MemoryModule, TaskView, render
from arbiter_kb.memmod import replay as rp
from arbiter_kb.params import Params
from arbiter_kb.sources.synthetic import SyntheticSource
from arbiter_kb.systems.arbiter_kb import ArbiterKBSystem
from arbiter_kb.types import EpisodeMeta, FrameObs, ObjObs

MENUS = {
    "RouteStick": [("a", "move to the nearest left target by circling around the stick clockwise", False),
                   ("b", "move to the nearest right target by circling around the stick clockwise", False),
                   ("c", "move to the nearest left target by circling around the stick counterclockwise", False),
                   ("d", "move to the nearest right target by circling around the stick counterclockwise", False)],
    "SwingXtimes": [("a", "pick up the cube", True), ("b", "move to the top of the target", True),
                    ("c", "put the cube on the table", False), ("d", "press the button", False)],
    "VideoUnmaskSwap": [("a", "pick up the container", True), ("b", "put down the container", False)],
    "StopCube": [("a", "move to the top of the button to prepare", False), ("b", "remain static", False),
                 ("c", "press button to stop the cube", False)],
    "VideoRepick": [("a", "pick up the cube", True), ("b", "put it down", False),
                    ("c", "press the button to finish", False)],
}
WORLD = re.compile(r"-?\d+\.\d{2,}")  # a number with two or more decimals: world metres never reach the text


def menu(task):
    return [{"label": l, "action": a, "need_parameter": p} for l, a, p in MENUS[task]]


def uv_of(xyz):
    return np.array([128 + 400 * xyz[1], 128 - 400 * xyz[0]])


def obj(oid, cls, xyz, visible=True):
    xyz = np.asarray(xyz, float)
    return ObjObs(oid, cls, visible, xyz if visible else None, uv_of(xyz) if visible else None, 1.0)


def frame(t, objects, ee, width=0.08, video=False):
    return FrameObs(t, {o.id: o for o in objects}, np.asarray(ee, float), width, video)


def module(task, goal, objects, **kw):
    m = MemoryModule(Params(), task, **kw)
    m.reset(EpisodeMeta("robomme_common", 0, "val", goal, objects, None, None))
    m.set_menu(menu(task))
    return m


def step(m, choice, point=None, frames=(), result="executed"):
    m.chose({"choice": choice, "point": point}, menu(m.task))
    m.executed(result, "ongoing")
    m.feed(list(frames))
    m.set_menu(menu(m.task))  # the harness sets the menu before every decision


def arc(a, b, bulge, n=20):
    """xy points from a to b bulging sideways toward +x (bulge > 0) or -x."""
    s = np.linspace(0, 1, n)
    return [np.array([a[0] + (b[0] - a[0]) * u + bulge * np.sin(np.pi * u), a[1] + (b[1] - a[1]) * u, 0.1]) for u in s]


# ---- L1 -------------------------------------------------------------------------------------------------------------

def test_timeline_flags_and_issues():
    m = module("StopCube", "press ... for the second time", [("cube_0", "cube", {})])
    c = [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(0, c, [0, 0, 0.2], video=True), frame(1, c, [0, 0.01, 0.2], video=True),
            frame(2, c, [0, 0.30, 0.2], video=True), frame(3, c, [0, 0.30, 0.2])])
    flags = [f.flags for f in m.timeline.frames]
    assert flags[0] == set() and flags[1] == set() and "jump" in flags[2] and flags[3] == {"phase_start"}
    step(m, "b", frames=[])  # no frame: the clock did not advance
    step(m, "b", result="no_op")
    kinds = [(r["where"], r["flag"]) for r in m.mem.issues()]
    assert ("frame", "jump") in kinds and ("command", "no_time") in kinds and ("command", "failed") in kinds
    assert m.timeline.commands[0].n_frames == 0 and not m.timeline.commands[1].ok


def test_object_at_point_and_track_jump():
    objs = [("cube_0", "cube", {}), ("cube_1", "cube", {})]
    m = module("VideoRepick", "again", objs)
    m.feed([frame(0, [obj("cube_0", "cube", [0, 0.1, 0.02]), obj("cube_1", "cube", [0, -0.1, 0.02])], [0, 0, 0.2]),
            frame(1, [obj("cube_0", "cube", [0, -0.1, 0.02]), obj("cube_1", "cube", [0, 0.1, 0.02])], [0, 0, 0.2])])
    assert {"obj_jump:cube_0", "obj_jump:cube_1"} <= m.timeline.frames[1].flags
    y, x = m.mem.pixel("cube_1")
    assert m.mem.object_at([y + 3, x - 2]) == "cube_1" and m.mem.object_at([0, 0]) is None


# ---- L2 -------------------------------------------------------------------------------------------------------------

def test_events_equal_the_frozen_detectors_per_phase():
    src = SyntheticSource()
    ep = src.episodes("train", 1)[0]
    m = MemoryModule(Params(), "VideoUnmaskSwap")
    m.reset(src.meta(ep))
    frames = list(src.frames(ep))
    m.feed(frames)
    det, want = {True: Detectors(Params().detect), False: Detectors(Params().detect)}, []  # one per phase
    for f in frames:
        want += [(e.t, e.kind, tuple(e.args)) for e in det[f.is_video].step(f)]
    assert [(e.t, e.kind, e.args) for e in m.mem.events()] == want and want
    assert {e.phase for e in m.mem.events()} == {"demo", "exec"}


def test_bsg_provider_equals_the_frozen_system_and_simple_provider_runs():
    src = SyntheticSource()
    for ep in src.episodes("train", 3):
        meta, frames = src.meta(ep), list(src.frames(ep))
        m = MemoryModule(Params(), "VideoUnmaskSwap", belief="bsg")
        s = MemoryModule(Params(), "VideoUnmaskSwap", belief="simple")
        m.reset(meta), s.reset(meta)
        m.feed(frames), s.feed(frames)
        ref = ArbiterKBSystem(Params())
        ref.reset(meta)
        for f in frames:
            ref.step(f)
        for cube in [o for o, c, _ in meta.objects if c == "cube"]:
            a = m.mem.belief("Inside", cube)
            assert a.probs == dict(ref.believe_inside(cube).probs) and a.source == "bsg"
            b = s.mem.belief("Inside", cube)
            assert b.source == "simple" and b.conf in (0.0, 1.0)
    with pytest.raises(ValueError):
        m.mem.belief("On", "cube_red")


def test_path_drops_the_orphan_frame_after_a_jump_and_cuts_at_visits():
    targets = {"target_0": [0, -0.2, 0], "target_1": [0, 0.0, 0], "target_2": [0, 0.2, 0]}
    objs = [obj(k, "target", v) for k, v in targets.items()]
    m = module("RouteStick", "follow the same path", [(k, "target", {}) for k in targets])
    pts = arc(targets["target_1"], targets["target_0"], +0.06)  # to the robot's right, far side: clockwise
    frames = [frame(t, objs, p, video=True) for t, p in enumerate(pts)]
    frames.append(frame(len(pts), objs, [0, 0.0, 0.1], video=True))  # the reset frame: back at the start
    m.feed(frames + [frame(len(pts) + 1, objs, [0, 0.0, 0.1])])
    places = {k: np.array(v[:2]) for k, v in targets.items()}
    clean = m.mem.path("ee", "demo").segments(by="visits", places=places)
    raw = m.mem.path("ee", "demo", clean=False).segments(by="visits", places=places)
    assert [(s.start, s.end) for s in clean] == [("target_1", "target_0")]
    assert clean[0].dy < 0 and clean[0].rotation() == -1
    assert len(raw) == 2 and raw[1].end == "target_1"  # without the flag the jump reads as a move back
    assert m.mem.path("ee", "demo").dropped == [(len(pts), "orphan after a jump")]
    assert "choose 'b', point null" in m.text().splitlines()[-1]


def test_arrivals_lifts_and_stops():
    m = module("StopCube", "for the third time", [("cube_0", "cube", {}), ("target_0", "target", {})])
    tgt = obj("target_0", "target", [0, 0, 0])
    ys = 0.15 * np.cos(np.arange(0, 120) * 2 * np.pi / 40)  # passes y = 0 every 20 steps
    m.feed([frame(t, [obj("cube_0", "cube", [0, y, 0.02 + (0.05 if 60 <= t < 70 else 0)]), tgt], [0.3, 0, 0.2])
            for t, y in enumerate(ys)])
    arr = m.mem.arrivals("cube_0", "target_0", 0.03)
    assert len(arr) == 6 and set(np.diff(arr)) == {20}
    lifts = m.mem.lifts("exec", cls="cube")
    assert [(l.obj, l.t0, l.t1, l.ongoing) for l in lifts] == [("cube_0", 60, 69, False)]
    segs = m.mem.path("cube_0", "exec").segments(by="stops", v_stop=0.004, n_stop=2)
    assert [(s.t0, s.t1) for s in segs][:2] == [(1, 19), (21, 39)]  # one per half swing, cut at the turning points


# ---- L3: rendering and guards ----------------------------------------------------------------------------------------

def test_render_guards_and_next_is_the_last_line():
    m = module("StopCube", "for the second time", [("cube_0", "cube", {}), ("target_0", "target", {})])
    m.feed([frame(0, [obj("cube_0", "cube", [0, 0.1, 0.02]), obj("target_0", "target", [0, 0, 0])], [0, 0, 0.2])])
    view = TaskView(["state line"], "b", None, 0.55, "wait", [("c", None, 0.45)])
    text = render(view, m.mem)
    assert text.splitlines()[-1] == "NEXT: wait -> choose 'b', point null"
    assert "UNCERTAIN" in text and "'c' point null (45%)" in text and "STALLED" not in text
    for _ in range(3):
        step(m, "b", frames=[])
    assert m.mem.stalled() == 3 and "STALLED: the last 3 commands 'b'" in render(view, m.mem)
    step(m, "a", frames=[frame(1, [obj("cube_0", "cube", [0, 0.1, 0.02])], [0, 0, 0.2])])
    assert m.mem.stalled() == 0
    assert "cannot tell" in render(TaskView(["x"], None), m.mem).splitlines()[-1]


def test_missing_or_failing_program_falls_back_and_is_recorded(tmp_path):
    (tmp_path / "StopCube.py").write_text("def view(mem):\n    return 1 / 0\n")
    objs = [("cube_0", "cube", {})]
    bad = module("StopCube", "second", objs, programs=tmp_path)
    none = module("VideoRepick", "again", objs, programs=tmp_path)
    for m in (bad, none):
        m.feed([frame(0, [obj("cube_0", "cube", [0, 0, 0.02])], [0, 0, 0.2])])
        assert "task-agnostic record only" in m.text() and "NEXT: the memory cannot tell" in m.text()
    assert "ZeroDivisionError" in bad.errors[0]["traceback"] and not none.errors


# ---- reference programs on scripted episodes --------------------------------------------------------------------------

def test_swing_program_runs_the_whole_sequence():
    tg = {"target_0": [0.0, -0.2, 0.0], "target_1": [0.0, 0.2, 0.0]}
    fixed = [obj(k, "target", v) for k, v in tg.items()] + [obj("button", "button", [0.2, 0, 0])]
    m = module("SwingXtimes", "pick up the blue cube, move it to the top of the right-side target, then move it to "
               "the top of the left-side target, repeating this back-and-forth motion two times, finally press the "
               "button to stop", [("cube_blue", "cube", {"color": "blue"}), ("cube_red", "cube", {"color": "red"}),
                                  *[(k, "target", {}) for k in tg], ("button", "button", {})])
    state = {"t": 0, "ee": np.array([0.0, 0.0, 0.2]), "cube": np.array([0.0, 0.0, 0.02]), "held": False}

    def frames(n=5):
        out = []
        for _ in range(n):
            state["t"] += 1
            cubes = [obj("cube_blue", "cube", state["cube"]), obj("cube_red", "cube", [0.1, 0.1, 0.02])]
            out.append(frame(state["t"], fixed + cubes, state["ee"], 0.036 if state["held"] else 0.08))
        return out

    m.feed(frames(1))
    seq = []
    for _ in range(12):
        choice, point = rp.next_of(m.text()) or (None, None)
        if choice is None:
            break
        seq.append(choice)
        if choice == "a":
            assert m.mem.object_at(point) == "cube_blue"
            state.update(held=True, ee=np.array([0, 0, 0.15]), cube=np.array([0, 0, 0.13]))
        elif choice == "b":
            where = np.array(tg[m.mem.object_at(point)])
            state.update(ee=where + [0, 0, 0.15], cube=where + [0, 0, 0.13])
        elif choice == "c":
            state.update(held=False, cube=np.array([state["cube"][0], state["cube"][1], 0.02]))
        step(m, choice, point, frames())
    assert "".join(seq) == "abbbbcd"
    assert [m.mem.commands()[k].obj for k in (1, 2, 3, 4)] == ["target_0", "target_1", "target_0", "target_1"]
    assert not WORLD.search(m.text())


def test_repick_program_picks_by_identity_and_counts_real_lifts():
    ids = [("cube_0", "cube", {}), ("cube_1", "cube", {}), ("button", "button", {})]
    m = module("VideoRepick", "watch the video carefully, then repeatedly pick up and put down the same block that "
               "was previously picked up for two times, finally put it down and press the button to stop", ids)
    pos = {"cube_0": np.array([0.0, -0.1, 0.02]), "cube_1": np.array([0.0, 0.1, 0.02])}
    t = [0]

    def frames(n, video=False, lift=None, ee=(0, 0, 0.2)):
        out = []
        for _ in range(n):
            t[0] += 1
            out.append(frame(t[0], [obj(k, "cube", v + ([0, 0, 0.1] if k == lift else [0, 0, 0])) for k, v in pos.items()]
                             + [obj("button", "button", [0.2, 0, 0])], ee, 0.08, video))
        return out

    m.feed(frames(5, True) + frames(8, True, lift="cube_1") + frames(5, True))
    pos["cube_0"], pos["cube_1"] = pos["cube_1"] + [0.1, 0, 0], pos["cube_0"] + [0.1, 0, 0]  # moved for execution
    m.feed(frames(2))
    choice, point = rp.next_of(m.text())
    assert choice == "a" and m.mem.object_at(point) == "cube_1"
    step(m, "a", point, frames(4, lift="cube_0"))  # the controller's pick lifted the wrong block
    assert "lifted another block (cube_0)" in m.text() and rp.next_of(m.text())[0] == "b"
    step(m, "b", None, frames(4))
    seq = []
    for _ in range(8):
        nxt = rp.next_of(m.text())
        if nxt is None:
            break
        seq.append(nxt[0])
        step(m, nxt[0], nxt[1], frames(4, lift="cube_1" if nxt[0] == "a" else None))
    assert "".join(seq) == "ababc"


def test_stopcube_program_presses_near_the_requested_arrival_and_does_not_wait_forever():
    ids = [("cube_0", "cube", {}), ("target_0", "target", {}), ("button", "button", {})]
    goal = "press the button to stop the cube just as it reaches the target for the third time"

    def run(clock_stops_at=None):
        m = module("StopCube", goal, ids)
        t = [0]

        def frames(n):
            out = []
            for _ in range(n):
                t[0] += 1
                y = 0.2 * np.cos(t[0] * 2 * np.pi / 60) + 0.2  # at the target (y = 0) every 60 steps: t = 30, 90, 150
                out.append(frame(t[0], [obj("cube_0", "cube", [0, y, 0.02]), obj("target_0", "target", [0, 0, 0]),
                                        obj("button", "button", [0.2, 0, 0])], [0.2, 0, 0.2]))
            return out

        m.feed(frames(1))
        seq = []
        for _ in range(40):
            nxt = rp.next_of(m.text())
            if nxt is None:
                break
            seq.append(nxt[0])
            stopped = clock_stops_at is not None and t[0] >= clock_stops_at and nxt[0] == "b"
            step(m, nxt[0], None, [] if stopped else frames(20), "no_op" if stopped else "executed")
            if nxt[0] == "c":
                break
        return m, "".join(seq), t[0]

    m, seq, t_press = run()
    assert seq[0] == "a" and seq[-1] == "c" and set(seq[1:-1]) == {"b"}
    assert abs((t_press - 20) + 10 - 150) <= 20  # pressed within one wait of arrival 3 (t = 150)
    m, seq, _ = run(clock_stops_at=100)
    assert seq.endswith("c") and len(seq) < 15 and "STALLED" not in m.text()


def test_unmask_program_uses_the_belief_and_the_provider_switch_changes_only_the_source():
    src = SyntheticSource()
    ep = src.episodes("train", 1)[0]
    meta, frames, gt = src.meta(ep), list(src.frames(ep)), src.ground_truth(ep)
    texts = {}
    for name in ("bsg", "simple", "none"):
        m = MemoryModule(Params(), "VideoUnmaskSwap", belief=name)
        m.reset(meta)
        m.set_menu(menu("VideoUnmaskSwap"))
        m.feed(frames)  # the source's last frame is the first execution frame
        texts[name] = m.text()
        nxt = rp.next_of(texts[name])
        assert nxt is not None and nxt[0] == "a" and m.mem.object_at(nxt[1]) is not None
        if name == "simple":
            assert m.mem.object_at(nxt[1]) == m.mem.belief("Inside", gt.targets[0]).value
        if name == "none":
            assert "UNCERTAIN" in texts[name]
    assert not WORLD.search(texts["bsg"])


# ---- replay -----------------------------------------------------------------------------------------------------------

def test_dump_and_replay_reproduce_the_texts(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMMOD_DUMP", str(tmp_path))
    ids = [("cube_0", "cube", {}), ("target_0", "target", {}), ("button", "button", {})]
    m = module("StopCube", "press ... for the second time", ids)
    objs = lambda t: [obj("cube_0", "cube", [0, 0.2 * np.cos(t / 5), 0.02]), obj("target_0", "target", [0, 0, 0])]
    m.feed([frame(0, objs(0), [0, 0, 0.2])])
    texts = []
    for k, choice in enumerate("abbb"):
        texts.append(m.text())
        step(m, choice, None, [frame(1 + 10 * k + j, objs(1 + 10 * k + j), [0, 0, 0.2]) for j in range(10)])
    texts.append(m.text())
    dump = pickle.loads((tmp_path / "StopCube_ep0.pkl").read_bytes())
    again = rp.replay(dump, rp.make("StopCube"))
    assert again == texts[:-1] and rp.recorded_texts(dump) == texts[:-1] and [c["choice"] for c in rp.recorded_commands(dump)] == list("abbb")
    table = rp.trace(rp.make("StopCube"), "ee")
    assert table.splitlines()[1].startswith("    t phase")
    assert rp.same_next(("a", [10, 10]), ("a", [15, 12])) and not rp.same_next(("a", None), ("b", None))


# ---- design-time support and harness arm names ------------------------------------------------------------------------

def test_api_doc_lists_every_query_and_the_reference_programs_pass_the_smoke_run():
    import inspect
    import json
    from pathlib import Path

    from arbiter_kb.memmod import Memory
    from arbiter_kb.memmod.design import api_doc, smoke

    doc = api_doc()
    for name, _ in inspect.getmembers(Memory, inspect.isfunction):
        assert name.startswith("_") or f"def {name}(" in doc, name
    assert "class TaskView" in doc and "no_time" in doc and "# \n" not in doc
    info = json.loads((Path(__file__).resolve().parents[1] / "experiments/e4_opus_code/task_info.json").read_text())
    assert smoke("ref", info) == {}
    assert "no file" in smoke("does_not_exist", {"StopCube": info["StopCube"]})["StopCube"]


def test_harness_arm_names():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))
    import mop_policy as mp

    assert mp.mem3_config("mem3_m") == ("ref", "bsg") and mp.mem3_config("mem3s_m") == ("ref", "simple")
    assert mp.mem3_config("mem3n_m") == ("ref", "none") and mp.mem3_config("mem3sxd1r2_m") == ("d1r2", "simple")
    assert not any(mp.is_mem3(a) for a in ("mm_m", "bsg2_m", "opus_code_m", "blind_code_m", "mem3x_m", "mem3_g"))
    assert not mp.is_blind("mem3_m") and "mem3" in mp.MEMORY_NOTES and "mem3" in mp.ANSWER_LINES


# ---- regressions found by the independent test thread (2026-12-09) ----------------------------------------------------

def test_facts_are_causal_and_do_not_depend_on_batching():
    ids = [("cube_0", "cube", {})]

    def frames():
        out = []
        for t in range(40):
            held = 10 <= t < 30
            ee = [0, 0.01 * max(0, t - 12), 0.02 if t < 12 else 0.15]
            cube = [0, ee[1], ee[2]] if held and t >= 12 else [0, 0, 0.02]
            out.append(frame(t, [obj("cube_0", "cube", cube)], ee, 0.036 if held else 0.08))
        return out

    whole, single = module("VideoRepick", "again", ids), module("VideoRepick", "again", ids)
    whole.feed(frames())
    for f in frames():
        single.feed([f])
    key = lambda m: [(e.t, e.kind, e.obj) for e in m.mem.events()]
    assert key(whole) == key(single) and ("pick_up", "cube_0") in [(k, o) for _, k, o in key(whole)]


def test_track_break_stall_alternative_and_bad_commands():
    m = module("StopCube", "second", [("cube_0", "cube", {})])
    seen, gone = obj("cube_0", "cube", [0, 0, 0.02]), obj("cube_0", "cube", [0, 0, 0.02], visible=False)
    m.feed([frame(0, [seen], [0, 0, 0.2]), frame(1, [gone], [0, 0, 0.2]), frame(2, [gone], [0, 0, 0.2]),
            frame(3, [obj("cube_0", "cube", [0, 0.2, 0.02])], [0, 0, 0.2])])
    assert "obj_jump:cube_0" in m.timeline.frames[3].flags  # reappeared 20 cm away: a track break
    m.chose({"choice": "zz", "point": "bad"}, None), m.executed(None, None)
    m.chose({}, []), m.chose(None, None)
    assert all("unparsed" in c.flags for c in m.timeline.commands) and isinstance(m.text(), str)
    for _ in range(3):
        step(m, "b", frames=[], result="no_op")
    text = render(TaskView(["s"], "b", None, 1.0, "wait", [("b", None, 0.6), ("c", None, 0.4)]), m.mem)
    assert "Other options: 'a'" in text and text.splitlines()[-1].endswith("choose 'c', point null")
    assert "choose one of the other options" in render(TaskView(["s"], "b"), m.mem).splitlines()[-1]


# ---- S0 of the optimization design (2026-12-09) -----------------------------------------------------------------------

def test_inventory_exec_start_pixel_by_phase_and_freshness():
    ids = [("cube_red", "cube", {"color": "red"}), ("button", "button", {})]
    m = module("VideoRepick", "again", ids)
    cube = lambda y, vis=True: obj("cube_red", "cube", [0, y, 0.02], vis)
    m.feed([frame(t, [cube(0.1), obj("button", "button", [0.2, 0, 0])], [0, 0, 0.2], video=True) for t in range(5)])
    assert m.mem.exec_start() is None and m.mem.pixel("cube_red", "exec") is None
    m.feed([frame(5, [cube(0, False)], [0, 0, 0.2])])
    demo_px = m.mem.pixel("cube_red", "demo")
    assert m.mem.exec_start() == 5 and m.mem.pixel("cube_red") == demo_px and m.mem.pixel("cube_red", "exec") is None
    assert m.mem.seen("cube_red") == {"t": 4, "phase": "demo", "age": 1, "visible": False}
    m.feed([frame(6, [cube(-0.1)], [0, 0, 0.2])])
    assert m.mem.pixel("cube_red") == m.mem.pixel("cube_red", "exec") != demo_px
    assert m.mem.pixel("cube_red", "demo") == demo_px and m.mem.seen("cube_red")["age"] == 0
    assert m.mem.seen("nothing") is None
    inv = {o["id"]: o for o in m.mem.inventory()}
    assert inv["cube_red"]["color"] == "red" and inv["cube_red"]["demo_frames"] == 5 and inv["cube_red"]["exec_frames"] == 1
    assert inv["cube_red"]["moved_m"] == 0.2 and inv["cube_red"]["jumps"] == 0 and inv["button"]["exec_frames"] == 0
    assert inv["button"]["last_phase"] == "demo" and not inv["button"]["visible"]


def test_labels_and_full_action_text_in_the_memory_text():
    m = module("RouteStick", "follow the same path", [])
    m.feed([frame(0, [], [0, 0, 0.1])])
    assert m.mem.labels("left") == ["a", "c"] and m.mem.label("left", "counterclockwise") == "c"
    step(m, "c", frames=[frame(1, [], [0, 0, 0.1])])
    assert "counterclockwise)" in m.text()  # the action text is not cut before the word that tells options apart


def test_one_text_per_decision_in_the_dump_whatever_the_harness_asks(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMMOD_DUMP", str(tmp_path))
    m = MemoryModule(Params(), "StopCube")
    m.reset(EpisodeMeta("robomme_common", 3, "train", "press ... for the second time", [("cube_0", "cube", {})], None, None))
    m.feed([frame(0, [obj("cube_0", "cube", [0, 0.2, 0.02])], [0, 0, 0.2])])
    shown = []
    for k in range(3):  # the harness: a snapshot, set_menu, the turn's text, memory_before, a snapshot after
        m.text()
        m.set_menu(menu("StopCube"))
        m.note_segment("obs")
        shown.append(m.text())
        assert m.text() == shown[-1]
        m.chose({"choice": "b", "point": None}, menu("StopCube"))
        m.text()
        m.executed("executed", "ongoing")
        m.feed([frame(1 + k, [obj("cube_0", "cube", [0, 0.2, 0.02])], [0, 0, 0.2])])
    dump = pickle.loads((tmp_path / "StopCube_ep3.pkl").read_bytes())
    assert [i[0] for i in dump["record"]].count("text") == 3 and rp.recorded_texts(dump) == shown
    assert rp.replay(dump, rp.make("StopCube")) == shown
    old = dict(dump, record=[x for i in dump["record"] for x in ([i] * 4 if i[0] == "text" else [i])])  # an old dump
    assert rp.replay(old, rp.make("StopCube")) == shown


def test_no_program_mode_and_arm_names_for_ledger_and_direct():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))
    import mop_policy as mp

    m = MemoryModule(Params(), "StopCube", programs="ledger")
    m.reset(EpisodeMeta("robomme_common", 0, "train", "g", [("cube_0", "cube", {})], None, None))
    m.feed([frame(0, [obj("cube_0", "cube", [0, 0.2, 0.02])], [0, 0, 0.2])])
    m.set_menu(menu("StopCube"))
    assert m.program is None and "no task program" in m.text() and m.text().splitlines()[-1].startswith("NEXT: the memory cannot tell")
    assert rp.next_of(m.text()) is None and not m.errors
    assert mp.mem3_config("mem3xledger_m") == ("ledger", "bsg") and not mp.mem3_direct("mem3xledger_m")
    assert mp.mem3_config("mem3dxd1_m") == ("d1", "bsg") and mp.mem3_direct("mem3dxd1_m") and mp.mem3_direct("mem3d_m")
    assert mp.mem3_config("mem3xd1r0_m") == ("d1r0", "bsg") and not mp.mem3_direct("mem3xd1r0_m")
    assert mp.mem3_config("mem3sdxd1_m") == ("d1", "simple") and mp.mem3_direct("mem3sdxd1_m")


def test_state_lint():
    from arbiter_kb.memmod.design import lint_state

    assert lint_state(["Swings done: 2 of 3.", "Holding: yes"], ["cube_0"]) == []
    found = lint_state(["cube at 0.1234, now t=60", "pick cube_0"], ["cube_0"])
    assert len(found) == 3 and any("object id" in w for w in found)


def test_designer_script_dossier_feedback_and_selection(tmp_path, monkeypatch):
    import importlib
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    monkeypatch.setenv("MEMMOD_DESIGN", "zt9")
    md = importlib.import_module("scripts.memmod_design")
    md = importlib.reload(md)
    monkeypatch.setattr(md, "DIR", tmp_path / "design")
    monkeypatch.setattr(md, "DOSSIER", tmp_path / "design/dossier.txt")
    monkeypatch.setattr(md, "PROGRAMS", tmp_path / "programs")
    info = json.loads(md.TASK_INFO.read_text())
    answer = "".join(f"text\n```python\n# file: {t}.py\n{(root / 'arbiter_kb/memmod/programs/ref' / (t + '.py')).read_text()}```\n"
                     for t in md.TASKS)
    files = md.files_of(answer + "```python\nprint('no header')\n```")
    assert sorted(files) == sorted(md.TASKS)
    md._store(0, files, None)
    with pytest.raises(SystemExit):
        md._store(1, {}, None)
    assert md.run_smoke(0)[0] == {}

    def run(arm_name, programs, run_dir, dumps, n_ep, ok):
        monkeypatch.setenv("MEMMOD_DUMP", str(dumps))
        for task in md.TASKS:
            for ep in range(n_ep):
                m = MemoryModule(Params(), task, programs=programs)
                m.reset(EpisodeMeta("robomme_common", ep, "train", info[task]["goals"][0],
                                    [("cube_0", "cube", {}), ("target_0", "target", {})], None, None))
                objs = lambda t: [obj("cube_0", "cube", [0, 0.2 * np.cos(t / 5), 0.02]), obj("target_0", "target", [0, 0, 0])]
                m.feed([frame(t, objs(t), [0, 0.01 * t, 0.2], video=True) for t in range(6)] + [frame(6, objs(6), [0, 0, 0.2])])
                log, decisions = [], []
                for k in range(4):
                    m.set_menu(info[task]["menu"])
                    text = m.text()
                    nxt = rp.next_of(text)
                    cmd = {"choice": info[task]["menu"][0]["label"], "point": [100, 100]}
                    m.chose(cmd, info[task]["menu"])
                    m.executed("executed", "ongoing")
                    m.feed([frame(7 + 5 * k + j, objs(7 + 5 * k + j), [0, 0, 0.2]) for j in range(5)])
                    log.append({"kind": "decide", "memory_before": text, "raw": '{"choice": "a"} because ...', "command": cmd,
                                "segment": "t=7 cube at [100, 100]", "next": nxt,
                                "followed": None if nxt is None else nxt[0] == cmd["choice"]})
                    decisions.append({"index": k, "t_from": 7 + 5 * k, "t_to": 11 + 5 * k, "result": "executed"})
                d = run_dir / f"{task}_ep{ep}_{arm_name}"
                d.mkdir(parents=True)
                (d / "result.json").write_text(json.dumps({
                    "arm": arm_name, "task": task, "episode": ep, "success": ok(task, ep), "goal": info[task]["goals"][0],
                    "terminal": {"status": "success" if ok(task, ep) else "fail", "reason": "timeout"},
                    "decisions": decisions, "policy": {"log": log, "memory_errors": []}}))

    run("mem3xledger_m", "ledger", tmp_path / "run_l", tmp_path / "dumps_l", 2, lambda t, e: False)
    with pytest.raises(SystemExit):
        md.prompt_r0()
    md.dossier(tmp_path / "run_l", tmp_path / "dumps_l")
    prompt = md.prompt_r0()
    assert "mem.inventory()" in prompt and "def inventory(" in prompt and all(f"===== {t}" in prompt for t in md.TASKS)
    assert "hold_above" in prompt and "api_error" in prompt and "# file: <Task>.py" in prompt

    run(md.arm(0), str(md.round_dir(0)), tmp_path / "run_0", tmp_path / "dumps_0", 3, lambda t, e: e == 0)
    text, counts = md.feedback(tmp_path / "run_0", 0, tmp_path / "dumps_0")
    assert counts["StopCube"] == [1, 3] and "followed NEXT:" in text and "DATA-QUALITY FLAGS" in text
    assert "NEXT:" in text and "controller answered" in text and "the last commands" in text
    with pytest.raises(SystemExit):
        md.feedback(tmp_path / "run_0", 0, tmp_path / "nowhere")
    md._store(1, {"StopCube": files["StopCube"]}, 0)  # a partial answer keeps the other files
    run(md.arm(1), str(md.round_dir(1)), tmp_path / "run_0", tmp_path / "dumps_1", 3, lambda t, e: e == 0 or t == "StopCube")
    md.select(tmp_path / "run_0", 1)
    curve = json.loads((tmp_path / "design/train_curve_zt9.json").read_text())
    assert curve["selected_round"] == 1 and (tmp_path / "programs/zt9/RouteStick.py").is_file()


def test_next_priority_and_status_only_modes():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))
    import mop_policy as mp

    assert mp.mem3_mode("mem3pxd1_m") == "p" and mp.mem3_mode("mem3oxd1_m") == "o" and mp.mem3_mode("mem3xd1_m") is None
    assert mp.mem3_config("mem3oxd1_m") == ("d1", "bsg") and not mp.mem3_direct("mem3pxd1_m") and mp.mem3_direct("mem3dxd1_m")
    assert mp.mem3_config("mem3xior0_m") == ("ior0", "bsg") and mp.mem3_mode("mem3xior0_m") is None
    assert "authoritative" not in mp.MEM3_NEXT_NOTE and "NEXT" in mp.MEM3_NEXT_NOTE and "authoritative" in mp.MEMORY_NOTE
    text = "\n".join([
        "MEMORY [VideoRepick] decisions so far: 4", "cycles done by you: 2 of 3; still to do: 1",
        "NOT finished: 1 more cycle(s) required. Do NOT choose the button yet; pressing now fails the task",
        "the cube the video picked is tracked: it is at the NEXT point now", "all 3 cycles are done: press the button now",
        "next stop: the right-side target (swing 1 of 2)", "rule: keep choosing 'remain static' while it still runs",
        "waits done so far: 2; 'remain static' still runs, so keep waiting",
        "Recent commands: #4 b (put it down) -> executed",
        "STALLED: the last 3 commands 'b' made no progress. Repeating it will not help. Other options: 'a' (x).",
        "UNCERTAIN: the memory is only 60% sure of the next step. Alternatives: 'c' point null (40%).",
        "NEXT: only 2 of 3 cycles done -> choose 'a', point [80, 142]"])
    assert mp.status_only(text).splitlines() == [
        "MEMORY [VideoRepick] decisions so far: 4", "cycles done by you: 2 of 3; still to do: 1",
        "the cube the video picked is tracked: it is at the NEXT point now",
        "Recent commands: #4 b (put it down) -> executed",
        "STALLED: the last 3 commands 'b' made no progress. Repeating it will not help. Other options: 'a' (x).",
        "The place the lines above call 'the NEXT point' is pixel [80, 142]."]
    plain = "MEMORY [SwingXtimes] decisions so far: 1\ncube is held\nNEXT: go -> choose 'b', point [77, 79]"
    assert mp.status_only(plain) == "MEMORY [SwingXtimes] decisions so far: 1\ncube is held"


def test_commit_once_keeps_a_bound_role_when_a_more_extreme_fake_target_appears():
    """prim1 (primitives.run commit=True): left and right are bound after the first grasp and never change; a later,
    more extreme fake target on the table is an event, not a rebinding. The old mode (prim) rebinds."""
    R, L, FAKE = [-0.07, -0.19, 0.01], [-0.07, 0.23, 0.01], [-0.07, 0.40, 0.01]
    goal = "pick up the red cube and swing it from the right target to the left target once"
    views = {}
    for programs in ("prim1", "prim"):
        m = module("SwingXtimes", goal, [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}),
                                         ("target_1", "target", {})], programs=programs)
        tg = [obj("target_0", "target", R), obj("target_1", "target", L)]
        m.feed([frame(t, tg + [obj("cube_0", "cube", [0.0, 0.0, 0.02])], [0, 0, 0.3]) for t in range(5)])
        step(m, "a", [128, 128], [frame(5 + t, tg + [obj("cube_0", "cube", [0, 0, 0.02 + 0.01 * t])],
                                        [0, 0, 0.02 + 0.01 * t], width=0.04) for t in range(6)])
        first = m.view()
        assert (first.choice, first.point) == ("b", [156, 52])  # move to the right target
        held = lambda t, xyz, extra=(): frame(t, tg + list(extra) + [obj("cube_0", "cube", [*xyz[:2], 0.1])],
                                              [*xyz[:2], 0.1], width=0.04)
        step(m, "b", first.point, [held(11 + t, R, [obj("target_9", "target", FAKE)]) for t in range(6)])
        views[programs] = m.view()
        if programs == "prim1":
            events = [e["kind"] for e in m.mem.cache["events"]]
    assert (views["prim1"].choice, views["prim1"].point) == ("b", [156, 220])  # still the true left target
    assert events == ["new_candidate"]
    assert views["prim"].point == [156, 288]  # the old mode rebinds left to the fake (the error being fixed)


def test_anchor_does_not_follow_the_hand_detected_as_a_cube():
    """anchors.eligible: after the demo release the hand rises; a 'cube' detection riding above the fingertips (the
    gripper seen as a cube) must not drag the anchored profile (prim1). Without the rule (the plain machine) it does."""
    from arbiter_kb.memmod.anchors import RepickMachine
    A = np.array([0.05, 0.10, 0.02])
    machines = {"prim1": RepickMachine(1, True, True, eligible=True), "plain": RepickMachine(1, True, True)}
    for m in machines.values():
        t = 0
        for width, ee in [(0.08, A + [0, 0, 0.2])] * 3 + [(0.04, A + [0, 0, 0.01])] * 3 + [(0.08, A + [0, 0, 0.01])]:
            m.step(frame(t, [obj("cube_0", "cube", A)], ee, width, video=True)); t += 1
        for k in range(1, 20):  # the hand rises and drifts; its "cube" 0.08 m above the fingertips
            ee = A + [0.0, -0.015 * k, 0.01 + 0.01 * k]
            m.step(frame(t, [obj("cube_9", "cube", ee + [0.0, 0.0, 0.08])], ee, 0.08, video=True)); t += 1
    assert np.allclose(machines["prim1"].est, A[:2])
    assert np.linalg.norm(machines["plain"].est - A[:2]) > 0.1


def test_prim1_mode_runs_the_prim_recipe_and_its_fingerprint_covers_it(tmp_path, monkeypatch):
    """prim1 is a mode (module.MODES): it loads prim/<task>.py, calls view(mem, commit=True), and its fingerprint
    changes when that recipe changes (the recipe it actually runs)."""
    import arbiter_kb.memmod.module as mm
    (tmp_path / "prim").mkdir()
    recipe = tmp_path / "prim/T.py"
    recipe.write_text("def view(mem, commit=False):\n    return commit\n")
    monkeypatch.setattr(mm, "PROGRAMS", tmp_path)
    assert mm.load_program("prim1", "T")(None) is True and mm.load_program("prim", "T")(None) is False
    before, prim = mm.fingerprint("prim1", "T", "bsg"), mm.fingerprint("prim", "T", "bsg")
    recipe.write_text(recipe.read_text() + "# the recipe changed\n")
    assert before != prim and mm.fingerprint("prim1", "T", "bsg") not in (before, prim)


def test_primcn_is_primc_on_the_named_bridge():
    """primcn runs primc's recipes with primc's switches; only the observation bridge differs (memi_named, for
    simulator rows, which have no slot), and its fingerprint is its own."""
    import sys
    from pathlib import Path

    import arbiter_kb.memmod.module as mm
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))
    import mop_policy as mp
    assert mm.MODES["primcn"][:2] == mm.MODES["primc"][:2] and mm.MODES["primcn"][2] == "memi_named"
    assert mm.program_path("primcn", "SwingXtimes") == mm.program_path("primc", "SwingXtimes")
    assert mm.fingerprint("primcn", "SwingXtimes", "bsg") != mm.fingerprint("primc", "SwingXtimes", "bsg")
    assert mp.mem3_config("mem3dxprimcn_m") == ("primcn", "bsg") and mp.mem3_direct("mem3dxprimcn_m")


SWING_GOAL = "pick up the red cube and swing it from the right target to the left target once"
SWING_R, SWING_L = [-0.07, -0.19, 0.01], [-0.07, 0.23, 0.01]


def swing_targets():
    return [obj("target_0", "target", SWING_R), obj("target_1", "target", SWING_L)]


def test_commit_colour_role_waits_for_the_goal_colour_instead_of_taking_another():
    """prim1: the goal says red and only a blue cube is known: no binding and a bind_missing event, not the blue cube.
    The old mode falls back to any cube."""
    views, meta = {}, [("cube_7", "cube", {"color": "blue"}), ("target_0", "target", {}), ("target_1", "target", {})]
    for programs in ("prim1", "prim"):
        m = module("SwingXtimes", SWING_GOAL, meta, programs=programs)
        m.feed([frame(t, swing_targets() + [obj("cube_7", "cube", [0.2, 0, 0.02])], [0, 0, 0.3]) for t in range(5)])
        views[programs] = m.view()
        if programs == "prim1":
            assert [e["kind"] for e in m.mem.cache["events"]] == ["bind_missing"]
            assert m.mem.cache["bound"]["cube"] is None
    assert views["prim1"].choice is None
    assert (views["prim"].choice, views["prim"].point) == ("a", [48, 128])  # the blue cube


def test_commit_visit_is_judged_only_once_the_role_has_a_place():
    """prim1: a move walked before the table height is known (so before the targets are placed) is not stored as
    'not a visit'; it is judged at the first decision with the places bound."""
    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="prim1")
    cube = lambda xyz: swing_targets() + [obj("cube_0", "cube", xyz)]
    m.feed([frame(t, cube([0, 0, 0.02]), [0, 0, 0.3]) for t in range(5)])
    m.view()
    step(m, "a", [128, 128], [frame(5 + t, cube([0, 0, 0.02]), [0, 0, 0.02], width=0.005) for t in range(3)])
    m.view()
    step(m, "b", [156, 52], [frame(8 + t, cube([0, 0, 0.02]), [SWING_R[0], SWING_R[1], 0.1], width=0.005)
                             for t in range(3)])
    m.view()
    assert m.mem.cache["verdicts"] == {}
    m.feed([frame(11 + t, cube([SWING_R[0], SWING_R[1], 0.1]), [SWING_R[0], SWING_R[1], 0.1], width=0.04)
            for t in range(3)])
    v = m.view()
    assert (v.choice, v.point) == ("b", [156, 220])  # the right visit counted: go left


def test_hand_column_rule_alone_stops_the_follow():
    """anchors.eligible: a 'cube' detection 0.04 m above low fingertips (z 0.05) is under the support gate (0.06)
    but inside the hand's column; only the hand rule keeps the anchor from following it."""
    from arbiter_kb.memmod.anchors import RepickMachine
    A = np.array([0.05, 0.10, 0.02])
    m = RepickMachine(1, True, True, eligible=True)
    t = 0
    for width, ee in [(0.08, A + [0, 0, 0.2])] * 3 + [(0.04, A + [0, 0, 0.01])] * 3 + [(0.08, A + [0, 0, 0.01])]:
        m.step(frame(t, [obj("cube_0", "cube", A)], ee, width, video=True)); t += 1
    assert abs(m.z_table + 0.05 - 0.06) < 1e-9
    for k in range(1, 20):  # the hand slides away low; its "cube" 0.01 m off its axis, 0.04 m above the fingertips
        ee = np.array([A[0], A[1] - 0.015 * k, 0.01])
        m.step(frame(t, [obj("cube_9", "cube", ee + [0.01, 0.0, 0.04])], ee, 0.08, video=True)); t += 1
    assert np.allclose(m.est, A[:2])


def test_anchor_identity_is_lost_when_another_cube_moves_at_it_unseen():
    """anchors.RepickMachine: after a release, a detection moving (more than MOVE_M a frame) within NEAR_M of the
    anchor while the anchored cube itself is not seen makes the anchor's identity unsure; seen at the same time, not."""
    from arbiter_kb.memmod.anchors import RepickMachine
    A = np.array([0.05, 0.10, 0.02])
    lost = {}
    for anchor_seen in (False, True):
        m, t = RepickMachine(1, True, True, eligible=True), 0
        for width, ee in [(0.08, A + [0, 0, 0.2])] * 3 + [(0.04, A + [0, 0, 0.01])] * 3 + [(0.08, A + [0, 0, 0.01])]:
            m.step(frame(t, [obj("cube_0", "cube", A)], ee, width, video=True)); t += 1
        for dx in (0.048, 0.042, 0.036):  # another cube slides toward the anchor; the hand is far away
            seen = [obj("cube_0", "cube", A)] if anchor_seen else []
            m.step(frame(t, seen + [obj("cube_1", "cube", A + [dx, 0, 0])], A + [0, 0, 0.3], 0.08, video=True)); t += 1
        lost[anchor_seen] = m.lost
    assert lost[False] is not None and lost[True] is None


def _swing_one_target(right_obj, programs):
    """SwingXtimes with only the left target detected as a target; the right target is `right_obj` (another
    semantics). The robot grasps the red cube (table height 0.0); the view after the grasp."""
    meta = [("cube_0", "cube", {"color": "red"}), ("cube_7", "cube", {"color": "blue"}), ("target_1", "target", {}),
            ("button_0", "button", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs=programs)
    scene = lambda z: [obj("target_1", "target", SWING_L), right_obj, obj("cube_0", "cube", [0, 0, z])]
    m.feed([frame(t, scene(0.02), [0, 0, 0.3]) for t in range(5)])
    m.view()
    step(m, "a", [128, 128], [frame(5 + t, scene(0.02 + 0.01 * t), [0, 0, 0.02 + 0.01 * t], width=0.04)
                              for t in range(6)])
    return m, m.view()


def test_prim1f_binds_a_flat_still_track_detected_as_a_cube_as_a_target():
    """prim1f (semantics rule, anchors.flat_places): the right target detected as cube_7 every frame, flat (0.01 m
    above the table) and still, is a target place; prim1 binds nothing and gives no NEXT."""
    right = obj("cube_7", "cube", [SWING_R[0], SWING_R[1], 0.01])
    m, v = _swing_one_target(right, "prim1f")
    assert (v.choice, v.point) == ("b", [156, 52])  # move to the right target (the cube_7 track)
    assert m.mem.cache["bound"]["left"]["px"] == [156, 220]
    m, v = _swing_one_target(right, "prim1")
    assert v.choice is None and [e["kind"] for e in m.mem.cache["events"]] == ["bind_missing"]


def test_prim1f_does_not_take_a_track_at_button_height():
    """prim1f: a still track 0.02 m above the table (a button cap is perceived 0.0194-0.0239 m above it) is not flat
    (FLAT_DZ 0.016): no binding, NEXT empty, as prim1."""
    m, v = _swing_one_target(obj("button_0", "button", [SWING_R[0], SWING_R[1], 0.02]), "prim1f")
    assert v.choice is None and "right" not in m.mem.cache["bound"]


def test_flat_switch_leaves_the_old_modes_alone():
    """The switch reaches run() only in prim1f: prim1 loads as before (a plain partial, no options); prim (commit
    off) gives the same view inside primitives.options(places="flat"); the option does not outlive its context."""
    import functools
    import arbiter_kb.memmod.module as mm
    from arbiter_kb.memmod import primitives
    assert isinstance(mm.load_program("prim1", "SwingXtimes"), functools.partial)
    assert not isinstance(mm.load_program("prim1f", "SwingXtimes"), functools.partial)
    right = obj("cube_7", "cube", [SWING_R[0], SWING_R[1], 0.01])
    _, plain = _swing_one_target(right, "prim")
    with primitives.options(places="flat"):
        _, inside = _swing_one_target(right, "prim")
    assert (plain.choice, plain.point) == (inside.choice, inside.point)
    _, after = _swing_one_target(right, "prim1")  # no option leaks out of the context
    assert after.choice is None


def test_primc_done_is_judged_once_and_the_semantics_rule_feeds_k4():
    """primc: the pick's done (K1 grasped) is judged once on its command's last frames and stored; later frames (the
    gripper opening) do not change it. The flat cube_7 track makes K4 pass, so the move to the right is given."""
    m, v = _swing_one_target(obj("cube_7", "cube", [SWING_R[0], SWING_R[1], 0.01]), "primc")
    assert (v.choice, v.point) == ("b", [156, 52])
    assert list(m.mem.cache["verdicts"].values()) == [True]
    m.feed([frame(11 + t, swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])], [0, 0, 0.3]) for t in range(3)])
    m.view()
    assert list(m.mem.cache["verdicts"].values()) == [True]
    assert not [e for e in m.mem.cache.get("events", []) if e["kind"].startswith("check_")]


def test_primc_k4_blocks_when_fewer_than_two_places():
    """primc: the second target seen only at button height: K4 (block) fails, NEXT is empty, one event."""
    m, v = _swing_one_target(obj("button_0", "button", [SWING_R[0], SWING_R[1], 0.02]), "primc")
    assert v.choice is None and "K4" in " ".join(v.state)
    assert [e["kind"] for e in m.mem.cache["events"] if e["kind"].startswith("check_")] == ["check_K4_block"]


def test_primc_failed_grasp_is_not_passed_and_the_pick_is_given_again():
    """primc: the pick command ran but the gripper closed on nothing (width 0.005): K1 fails (pass: redo), the step
    pointer stays, the pick is given again and the failure is one event. prim1 passes the pick by its label (step 2)
    and gives the pick again only through its hold check."""
    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    out = {}
    for programs in ("primc", "prim1"):
        m = module("SwingXtimes", SWING_GOAL, meta, programs=programs)
        scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
        m.feed([frame(t, scene, [0, 0, 0.3]) for t in range(5)])
        m.view()
        step(m, "a", [128, 128], [frame(5 + t, scene, [0, 0, 0.02], width=0.005) for t in range(4)])
        out[programs] = m.view()
        if programs == "primc":
            assert [e["kind"] for e in m.mem.cache["events"]] == ["check_K1_pass"]
            assert list(m.mem.cache["verdicts"].values()) == [False]
    assert out["primc"].choice == "a" and out["primc"].state[0] == "step 1 of 5"
    assert out["prim1"].state[:2] == ["step 2 of 5", "the object seems not held"]


def test_primc_a_recipe_cannot_move_a_check_or_change_its_action():
    """A check is a pre or a done check by the library (CHECKS); a recipe that puts K4 into done is refused."""
    from arbiter_kb.memmod import primitives
    with pytest.raises(ValueError):
        primitives._validate([{"do": "move", "done": [["places", {"k": 2}]]}])
    with pytest.raises(ValueError):
        primitives._validate([{"do": "move", "pre": [["no_such_check", {}]]}])
    assert {k: v[1] for k, v in primitives.CHECKS.items()} == {
        "grasped": "pass", "released": "pass", "arrived": "pass", "places": "block", "anchor_seen": "pass",
        "follow_kept": "pass"}
    with pytest.raises(ValueError):  # K4 counts bound sides: k is at most 2
        primitives._validate([{"do": "move", "pre": [["places", {"k": 3}]]}])
    primitives._validate([{"do": "move", "pre": [["places", {"k": 2}]]}])


def test_primc_k1_counts_closed_frames_across_the_command_boundary():
    """primc: a move command that recorded a single frame (the gripper closed since the pick) passes K1: the
    HOLD_FRAMES closed frames are counted on the stream ending at the command's last frame, not inside the command."""
    m, v = _swing_one_target(obj("cube_7", "cube", [SWING_R[0], SWING_R[1], 0.01]), "primc")
    scene = [obj("target_1", "target", SWING_L), obj("cube_7", "cube", [SWING_R[0], SWING_R[1], 0.01]),
             obj("cube_0", "cube", [SWING_R[0], SWING_R[1], 0.1])]
    step(m, "b", v.point, [frame(11, scene, [SWING_R[0], SWING_R[1], 0.1], width=0.04)])
    v = m.view()
    assert (v.choice, v.point) == ("b", [156, 220])  # right visited and still held: go left
    assert list(m.mem.cache["verdicts"].values()) == [True, True]


def test_primc_failed_put_is_given_again_where_prim1f_presses():
    """The put command ran but the gripper stayed closed and the cube stayed up: prim1f passes the put by its label and
    gives the press; primc's K2 (released) fails, so the put is given again (one event)."""
    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    out = {}
    for programs in ("prim1f", "primc"):
        m = module("SwingXtimes", SWING_GOAL, meta, programs=programs)
        sc = lambda c: swing_targets() + [obj("cube_0", "cube", c)]
        m.feed([frame(t, sc([0, 0, 0.02]), [0, 0, 0.3]) for t in range(5)])
        m.view()
        step(m, "a", [128, 128], [frame(5 + k, sc([0, 0, 0.02 + 0.02 * k]), [0, 0, 0.02 + 0.02 * k], width=0.04)
                                  for k in range(5)])
        t, v = 10, m.view()
        for target in (SWING_R, SWING_L, SWING_L):  # right, left, then the put (the hand stays above the left target)
            ee = [target[0], target[1], 0.12]
            step(m, v.choice, v.point, [frame(t + k, sc(ee), ee, width=0.04) for k in range(4)])
            t, v = t + 4, m.view()
        out[programs] = (v, [e["kind"] for e in m.mem.cache.get("events", [])])
    assert out["prim1f"][0].choice == "d" and out["prim1f"][1] == []
    assert out["primc"][0].choice == "c" and out["primc"][0].state == ["step 4 of 5"]
    assert out["primc"][1] == ["check_K2_pass"]


def test_primc_slipped_grasp_with_one_target_gives_the_pick_again():
    """One target only; the gripper closed on the cube for 2 frames, then opened (the grasp slipped). prim1f needs both
    sides bound before any step: no NEXT. primc has no `need`: K1 fails (2 < HOLD_FRAMES closed frames), the pick is
    given again."""
    meta = [("cube_0", "cube", {"color": "red"}), ("target_1", "target", {})]
    out = {}
    for programs in ("prim1f", "primc"):
        m = module("SwingXtimes", SWING_GOAL, meta, programs=programs)
        sc = [obj("target_1", "target", SWING_L), obj("cube_0", "cube", [0, 0, 0.02])]
        m.feed([frame(t, sc, [0, 0, 0.3]) for t in range(5)])
        m.view()
        step(m, "a", [128, 128], [frame(5 + t, sc, [0, 0, 0.02], width=w) for t, w in enumerate([0.04, 0.04, 0.08, 0.08])])
        out[programs] = (m.view(), [e["kind"] for e in m.mem.cache.get("events", [])])
    assert out["prim1f"][0].choice is None and out["prim1f"][1] == ["bind_missing"]
    assert out["primc"][0].choice == "a" and out["primc"][1] == ["bind_missing", "check_K1_pass"]


def _repick(programs, last_seen=True, intruder=False):
    """VideoRepick: in the demo video the hand picks the cube at A and puts it back (the anchor is A). In execution
    the cube is seen at A, except in the latest frame if not last_seen. intruder: another cube slides to A while the
    anchored one is unseen (RepickMachine.lost). Returns (view, events, the bound role)."""
    ids = [("cube_0", "cube", {}), ("cube_1", "cube", {})]
    m = module("VideoRepick", "watch the video carefully, then repeatedly pick up and put down the same block that "
               "was previously picked up for two times, finally put it down and press the button to stop", ids,
               programs=programs)
    A, B = np.array([0.0, -0.1, 0.02]), np.array([0.0, 0.15, 0.02])
    # static off-plane markers: the anchor's camera fit (card 3) needs points not all at one height
    mk = [obj(f"button_{k}", "button", p) for k, p in enumerate([[0.2, 0, 0.1], [-0.1, 0.1, 0.05], [0.1, -0.2, 0.08],
                                                                 [-0.2, -0.05, 0.12]])]
    fs, t = [], 0
    for width, ee, video in [(0.08, A + [0, 0, 0.2], True)] * 3 + [(0.04, A + [0, 0, 0.01], True)] * 3 + \
            [(0.08, A + [0, 0, 0.01], True), (0.08, A + [0, 0, 0.2], True)] + [(0.08, A + [0, 0, 0.3], False)] * 3:
        fs.append(frame(t, mk + [obj("cube_0", "cube", A), obj("cube_1", "cube", B)], ee, width, video)); t += 1
    if intruder:
        for dx in (0.048, 0.042, 0.036):
            fs.append(frame(t, mk + [obj("cube_1", "cube", A + [dx, 0, 0])], A + [0, 0, 0.3])); t += 1
    if not last_seen:
        fs.append(frame(t, mk + [obj("cube_1", "cube", B)], A + [0, 0, 0.3])); t += 1
    m.feed(fs)
    return m.view(), [e["kind"] for e in m.mem.cache.get("events", [])], m.mem.cache["bound"]["seen"]


def test_primc_k5_reads_the_latest_frame_and_k5_k6_never_block():
    """K5 (anchor_seen) is judged on the latest frame: the cube at the anchor unseen now fails it although it was seen
    before (the bound role is not 'unsure': RepickMachine.last_det stays True). K5 and K6 only log: the pick is
    given."""
    v, ev, b = _repick("primc")
    assert v.choice == "a" and not [e for e in ev if e.startswith("check_")]
    v, ev, b = _repick("primc", last_seen=False)
    assert v.choice == "a" and not b["unsure"] and "check_K5_pass" in ev and "pick_unsure" not in ev
    v, ev, b = _repick("primc", intruder=True)
    assert v.choice == "a" and b["lost"] is not None and "check_K6_pass" in ev and "check_K5_pass" not in ev
    v1, ev1, _ = _repick("prim1", last_seen=False)
    assert v1.choice == "a" and not [e for e in ev1 if e.startswith("check_")]


def test_flat_places_boundaries():
    """anchors.flat_places: a track seen fewer than TABLE_MIN_N times or moving in xy is not a place; a flat cube
    within MERGE_M of a target is the same place; another semantics than target gets table_clusters only."""
    from arbiter_kb.memmod import anchors

    def places(tracks, n=4, cls="target"):  # tracks: [(id, cls, xyz or a function of the frame index)]
        fs = [FrameObs(k, {oid: obj(oid, c, p(k) if callable(p) else p) for oid, c, p in tracks if k < n or c == "target"},
                       np.array([0, 0, 0.3]), 0.08, False) for k in range(max(n, 4))]
        return anchors.flat_places(fs, 0.0, cls)

    T = ("target_0", "target", [0.0, 0.2, 0.01])
    assert len(places([T, ("cube_7", "cube", [0.0, -0.2, 0.01])])) == 2
    assert len(places([T, ("cube_7", "cube", [0.0, -0.2, 0.01])], n=2)) == 1  # seen twice
    assert len(places([T, ("cube_7", "cube", lambda k: [0.03 * k, -0.2, 0.01])])) == 1  # moving
    assert len(places([T, ("cube_7", "cube", [0.03, 0.2, 0.01])])) == 1  # 0.03 m from the target: the same place
    assert len(places([T, ("cube_7", "cube", [0.06, 0.2, 0.01])])) == 2  # 0.06 m: another place
    fs = [FrameObs(k, {"cube_7": obj("cube_7", "cube", [0.0, -0.2, 0.01])}, np.array([0, 0, 0.3]), 0.08, False)
          for k in range(4)]
    assert len(anchors.flat_places(fs, 0.0, "cube")) == 1 and \
        np.allclose(anchors.flat_places(fs, 0.0, "cube")[0][0], anchors.table_clusters(fs, "cube", 0.05)[0][0])
    assert anchors.flat_places(fs, 0.0, "button") == anchors.table_clusters(fs, "button", 0.05) == []


ROUTE = {"target_0": [0, -0.2, 0], "target_1": [0, 0.0, 0], "target_2": [0, 0.2, 0]}


def _route(programs, end):
    """RouteStick: the demo goes target_1 -> target_0 -> target_2; the robot's first route command ends at `end`.
    Returns (module, view after it)."""
    objs = [obj(k, "target", v) for k, v in ROUTE.items()]
    m = module("RouteStick", "follow the same path", [(k, "target", {}) for k in ROUTE], programs=programs)
    pts = arc(ROUTE["target_1"], ROUTE["target_0"], +0.06) + arc(ROUTE["target_0"], ROUTE["target_2"], -0.06, 40)[1:]
    m.feed([frame(t, objs, p, video=True) for t, p in enumerate(pts)] + [frame(len(pts), objs, [0, 0.0, 0.1])])
    v = m.view()
    step(m, v.choice, None, [frame(len(pts) + 1 + k, objs, [end[0], end[1], 0.1]) for k in range(3)])
    return m, v, m.view()


def test_primc_route_move_is_judged_against_its_own_move_and_does_not_repeat():
    """primc RouteStick: each demo-path move carries "to" (its place in route_places) and the recipe's done only with
    checks on. A route command that ends at another place fails K3: one event and a stored False, but the walk goes
    on to the next move instead of giving the same move again and again."""
    from arbiter_kb.memmod import primitives
    m, first, v = _route("primc", ROUTE["target_0"])
    moves = m.mem.cache["path_moves"]
    assert len(moves) == 2 and all("to" in mv for mv in moves) and "route_places" in m.mem.cache
    assert list(m.mem.cache["verdicts"].values()) == [True] and v.why == "move 2 of the demo path"
    m, first, v = _route("primc", ROUTE["target_2"])  # ended at the wrong place
    assert list(m.mem.cache["verdicts"].values()) == [False]
    assert [e["kind"] for e in m.mem.cache["events"]] == ["check_K3_pass"] and v.why == "move 2 of the demo path"
    m, _, v1 = _route("prim1", ROUTE["target_2"])
    assert "to" not in m.mem.cache["path_moves"][0] and "route_places" not in m.mem.cache
    assert v1.why == v.why
    steps = primitives._expand(m.mem, [{"replay": "demo_path", "done": [["arrived", {}]]}], checks=False)
    assert all("done" not in s for s in steps)


def test_primc_done_waits_until_the_place_is_bound():
    """primc: a move walked before the targets are placed cannot be judged (K3 returns None): nothing is stored; it is
    judged, once, at the first decision with the places bound."""
    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    one = lambda c: [obj("target_1", "target", SWING_L), obj("cube_0", "cube", c)]
    m.feed([frame(t, one([0, 0, 0.02]), [0, 0, 0.3]) for t in range(5)])
    m.view()
    step(m, "a", [128, 128], [frame(5 + k, one([0, 0, 0.02 + 0.02 * k]), [0, 0, 0.02 + 0.02 * k], width=0.04)
                              for k in range(5)])
    v = m.view()
    assert v.choice is None and "K4" in " ".join(v.state)  # one place: K4 blocks
    ee = [SWING_R[0], SWING_R[1], 0.12]
    step(m, "b", [156, 52], [frame(10 + k, one(ee), ee, width=0.04) for k in range(3)])  # executed all the same
    m.view()
    assert list(m.mem.cache["verdicts"].values()) == [True]  # the pick only: the move is not judged yet
    m.feed([frame(13 + k, swing_targets() + [obj("cube_0", "cube", ee)], ee, width=0.04) for k in range(3)])
    v = m.view()
    assert list(m.mem.cache["verdicts"].values()) == [True, True] and (v.choice, v.point) == ("b", [156, 220])


def test_primc_pre_failure_is_logged_once_per_decision():
    """primc: the view asked several times in one decision logs a failed pre check once."""
    m, v = _swing_one_target(obj("button_0", "button", [SWING_R[0], SWING_R[1], 0.02]), "primc")
    for _ in range(3):
        assert m.view().choice is None
    assert [e["kind"] for e in m.mem.cache["events"] if e["kind"].startswith("check_")] == ["check_K4_block"]


def test_primc_k5_k6_not_judged_before_the_anchor_has_an_estimate():
    """primc VideoRepick: no release seen yet, so the anchor has no estimate (the role is not bound): K5 and K6 are
    not judged and log nothing; the pick waits for the role."""
    ids = [("cube_0", "cube", {}), ("cube_1", "cube", {})]
    m = module("VideoRepick", "watch the video carefully, then repeatedly pick up and put down the same block that "
               "was previously picked up for two times, finally put it down and press the button to stop", ids,
               programs="primc")
    m.feed([frame(t, [obj("cube_0", "cube", [0.0, -0.1, 0.02])], [0, 0, 0.3]) for t in range(4)])
    v = m.view()
    assert m.mem.cache["bound"]["seen"] is None and v.choice is None
    assert not [e for e in m.mem.cache.get("events", []) if e["kind"].startswith("check_")]


def test_primc_a_step_that_fails_its_check_three_times_gives_no_next():
    """primc: the pick fails K1 (the gripper closed on nothing) on REDO_MAX commands in a row: after the first two
    the pick is given again; after the third there is no NEXT and one "redo_limit" event, however often the view is
    asked."""
    from arbiter_kb.memmod import primitives

    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(t, scene, [0, 0, 0.3]) for t in range(5)])
    choices = []
    for k in range(primitives.REDO_MAX):
        step(m, "a", [128, 128], [frame(5 + 4 * k + t, scene, [0, 0, 0.02], width=0.005) for t in range(4)])
        choices.append(m.view().choice)
    v = m.view()
    assert choices == ["a", "a", None] and v.state == ["step 1 of 5", "the step failed its check 3 times"]
    assert [e["kind"] for e in m.mem.cache["events"]] == ["check_K1_pass"] * 3 + ["redo_limit"]


def test_stream_a_step_is_given_until_its_check_passes():
    """primitives.options(stream=True): the commands are slices of one motion, so a pick whose K1 fails is given
    again without limit (no "redo_limit"), and without the option the same commands stop at REDO_MAX."""
    from arbiter_kb.memmod import primitives

    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(t, scene, [0, 0, 0.3]) for t in range(5)])
    choices = []
    with primitives.options(stream=True):
        for k in range(primitives.REDO_MAX + 3):
            step(m, "a", [128, 128], [frame(5 + 4 * k + t, scene, [0, 0, 0.02], width=0.005) for t in range(4)])
            choices.append(m.view().choice)
        assert choices == ["a"] * (primitives.REDO_MAX + 3) and m.view().state == ["step 1 of 5"]
    assert "redo_limit" not in [e["kind"] for e in m.mem.cache["events"]]
    assert m.view().choice is None  # the option does not outlive its context


def test_stream_a_slice_without_frames_cannot_pass_a_step():
    """Without stream a command that recorded no frame passes K1 (nothing to judge); with stream it does not."""
    from arbiter_kb.memmod import primitives

    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    m.feed([frame(t, swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])], [0, 0, 0.3]) for t in range(5)])
    step(m, "a", [128, 128], [])
    assert m.view().state[0] == "step 2 of 5"
    with primitives.options(stream=True):
        assert m.view().state[0] == "step 1 of 5"


def test_stream_a_pick_is_done_only_once_the_hand_has_risen():
    """stream: K1 needs the hand STREAM_LIFT_M above its lowest height since the fingers closed; closed fingers at
    the table, or a lift that is too small, keep the pick step."""
    from arbiter_kb.memmod import primitives

    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(t, scene, [0, 0, 0.3]) for t in range(5)])
    with primitives.options(stream=True):
        step(m, "a", [128, 128], [frame(5 + t, scene, [0, 0, 0.02], width=0.037) for t in range(4)])
        assert m.view().state[0] == "step 1 of 5"  # closed on the cube, not lifted
        step(m, "a", [128, 128], [frame(9 + t, scene, [0, 0, 0.03 + 0.02 * t], width=0.037) for t in range(4)])
        assert m.view().state[0] == "step 1 of 5"  # 0.07 m up: under STREAM_LIFT_M
        step(m, "a", [128, 128], [frame(13 + t, scene, [0, 0, 0.10 + 0.01 * t], width=0.037) for t in range(4)])
        assert m.view().state[0] == "step 2 of 5"  # 0.11 m up


def test_stream_arrival_needs_the_hand_to_stop_closing_in():
    """stream: a visit counts if on some frame of the slice the hand was within STREAM_VISIT_M of the place and under
    STREAM_CARRY_Z, and at the slice's end it has stopped approaching the place."""
    from arbiter_kb.memmod import primitives

    places = {"right": np.array([0.0, -0.2]), "left": np.array([0.0, 0.2])}
    path = lambda ys: SimpleNamespace(frames_of=lambda c: [SimpleNamespace(obs=SimpleNamespace(ee_xyz=[0.0, y, 0.1]))
                                                           for y in ys])
    moving, hovering = [-0.11, -0.115, -0.12, -0.125, -0.13], [-0.13, -0.131, -0.13, -0.129, -0.13]
    assert primitives._visited(path(moving), None, "right", places, {}, 0.1)
    with primitives.options(stream=True):
        assert not primitives._visited(path(moving), None, "right", places, {}, 0.1)  # 5 mm a frame: still travelling
        assert not primitives._visited(path(hovering), None, "right", places, {}, 0.1)  # still, 0.07 m away
        assert primitives._visited(path([-0.18, -0.181, -0.18, -0.179, -0.18]), None, "right", places, {}, 0.1)
        assert not primitives._visited(path([-0.05] * 5), None, "right", places, {}, 0.1)  # still, but outside r
        assert not primitives._visited(path([-0.19]), None, "right", places, {}, 0.1)  # one frame shows no motion
        swept_high = SimpleNamespace(frames_of=lambda c: [SimpleNamespace(obs=SimpleNamespace(ee_xyz=[0.0, y, z]))
                                                          for y, z in ((-0.20, 0.125), (-0.16, 0.11), (-0.16, 0.11))])
        assert not primitives._visited(swept_high, None, "right", places, {}, 0.1)  # near only while too high
        leaving = [-0.19, -0.175, -0.16, -0.145, -0.13]
        assert primitives._visited(path(leaving), None, "right", places, {}, 0.1)  # it has been there
        # a demo-path move to a perceived place (no radius); to a stop of the demo hand: the test below
        mem = lambda ys: SimpleNamespace(cache={"route_places": [[0.0, -0.2], [0.0, 0.2]]}, frames_of=path(ys).frames_of)
        assert primitives._arrived(mem(hovering), None, {"to": 0}, {}, {})  # perceived places: nearest and still
        assert not primitives._arrived(mem(moving), None, {"to": 0}, {}, {})
        assert not primitives._arrived(mem(hovering), None, {"to": 1}, {}, {})
    assert primitives._arrived(mem(moving), None, {"to": 0}, {}, {})  # without stream: nearest is enough


def test_stream_the_lift_is_measured_within_the_current_closed_run():
    """stream K1: a hand that was high with the fingers open and closes them low has not lifted anything; only a rise
    after the fingers closed counts."""
    from arbiter_kb.memmod import primitives

    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(t, scene, [0, 0, 0.3]) for t in range(5)])
    with primitives.options(stream=True):
        # an earlier closed run low down, then open, then closed again at 0.12 m and rising only 0.03 m
        step(m, "a", [128, 128], [frame(5 + t, scene, [0, 0, 0.02], width=0.037) for t in range(4)])
        step(m, "a", [128, 128], [frame(9 + t, scene, [0, 0, 0.12], width=0.08) for t in range(4)])
        step(m, "a", [128, 128], [frame(13 + t, scene, [0, 0, 0.12 + 0.01 * t], width=0.037) for t in range(4)])
        assert m.view().state[0] == "step 1 of 5"


def _swing_stream():
    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(t, scene, [0, 0, 0.3]) for t in range(5)])
    clock = itertools.count(5)
    piece = lambda zs, width=0.037: [frame(next(clock), scene, [0, 0, z], width=width) for z in zs]
    return m, piece


def test_stream_a_step_past_its_slices_is_judged_by_the_least_definition():
    """stream: a pick whose lift stays under STREAM_LIFT_M is kept for its STREAM_STEP_SLICES slices; from the next
    slice a lift of STREAM_LIFT_MIN_M passes it, and less than that still does not. A move has its own, shorter limit
    (counted from the slice that passed the pick), after which being at the place is enough."""
    from arbiter_kb.memmod import primitives

    assert primitives.STREAM_STEP_SLICES == {"pick": 18, "move": 6, "route": 14}  # ai/plans/pi05_exec.md
    for top, passes in ((0.07, True), (0.04, False)):  # 0.05 m and 0.02 m above the grasp height
        m, piece = _swing_stream()
        with primitives.options(stream=True):
            step(m, "a", [128, 128], piece([0.02] * 4))
            for _ in range(primitives.STREAM_STEP_SLICES["pick"] - 1):
                step(m, "a", [128, 128], piece([top] * 4))
                assert m.view().state[0] == "step 1 of 5"
            step(m, "a", [128, 128], piece([top] * 4))
            assert m.view().state[0] == ("step 2 of 5" if passes else "step 1 of 5")
            assert any(e["kind"] == "stream_step_limit" for e in m.mem.cache["events"])
    m, piece = _swing_stream()
    y = itertools.count()
    scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
    travel = lambda: [frame(100 + 4 * next(y) + t, scene, [SWING_R[0], SWING_R[1] + 0.05 - 0.01 * t, 0.14],
                            width=0.037) for t in range(4)]  # inside the radius, 1 cm a frame towards the place
    with primitives.options(stream=True):
        step(m, "a", [128, 128], piece([0.02, 0.02, 0.08, 0.14]))
        move = m.view()
        assert move.state[0] == "step 2 of 5"
        for _ in range(primitives.STREAM_STEP_SLICES["move"]):
            step(m, move.choice, move.point, travel())
            assert m.view().state[0] == "step 2 of 5"
        step(m, move.choice, move.point, travel())
        assert m.view().state[0] == "step 3 of 5"


def test_stream_a_lost_object_is_picked_up_again_and_the_step_goes_on():
    """stream, a table with hold.verify: fingers shut on nothing during a move give the pick again; it is judged by
    the same K1 and then the step that was under way goes on."""
    from arbiter_kb.memmod import primitives

    m, piece = _swing_stream()
    with primitives.options(stream=True):
        step(m, "a", [128, 128], piece([0.02, 0.02, 0.08, 0.14]))
        v = m.view()
        assert v.state[0] == "step 2 of 5" and v.why != "pick it up again"
        step(m, v.choice, v.point, piece([0.14] * 4, width=0.0))  # the cube fell out: the fingers shut fully
        v = m.view()
        assert v.why == "pick it up again" and v.choice == "a" and v.state[0] == "step 2 of 5"
        step(m, "a", [128, 128], piece([0.02] * 4))  # closed on it again, not lifted
        assert m.view().why == "pick it up again"
        step(m, "a", [128, 128], piece([0.04, 0.08, 0.12, 0.13]))
        v = m.view()
        assert v.state[0] == "step 2 of 5" and v.why != "pick it up again"
    assert m.view().why != "pick it up again"  # without stream the slices are read the old way


def test_stream_arrival_needs_the_hand_low_enough():
    """stream: over a target the hand must be under the benchmark's height limit (0.12 m with an object, 0.15 m on
    the demo path); past the step's slices (least definitions) and without stream the height is not judged."""
    from arbiter_kb.memmod import primitives

    places = {"right": np.array([0.0, -0.2]), "left": np.array([0.0, 0.2])}
    hover = lambda z: SimpleNamespace(cache={"route_places": [[0.0, -0.2], [0.0, 0.2]]}, frames_of=lambda c: [
        SimpleNamespace(obs=SimpleNamespace(ee_xyz=[0.0, -0.19, z])) for _ in range(5)])
    with primitives.options(stream=True):
        assert primitives._visited(hover(0.115), None, "right", places, {}, 0.1)
        assert not primitives._visited(hover(0.125), None, "right", places, {}, 0.1)
        assert primitives._arrived(hover(0.14), None, {"to": 0}, {}, {})  # 0.01 m from its place
        assert not primitives._arrived(hover(0.16), None, {"to": 0}, {}, {})
        with primitives._least(True):
            assert primitives._visited(hover(0.125), None, "right", places, {}, 0.1)
            assert primitives._arrived(hover(0.16), None, {"to": 0}, {}, {})
    assert primitives._visited(hover(0.125), None, "right", places, {}, 0.1)
    assert primitives._arrived(hover(0.16), None, {"to": 0}, {}, {})


def test_stream_demo_path_without_places_ends_each_move_where_the_demo_hand_stopped():
    """A demo path cut at stops (no target places seen): with stream each move gets the place where the demo hand
    stopped (stops within 0.03 m are one place, the start is a place); without stream the moves have no place."""
    from arbiter_kb.memmod import primitives

    def seg(a, b):  # a straight move with a small bow, so that it has a rotation sense
        pts = np.array([a, [(a[0] + b[0]) / 2 + 0.03, (a[1] + b[1]) / 2, 0.07], b], float)
        return SimpleNamespace(pts=pts, dy=float(b[1] - a[1]), rotation=lambda: 1)

    start, a, b = [0.0, 0.0, 0.07], [0.0, 0.2, 0.07], [0.1, -0.1, 0.07]
    segs = [seg(start, a), seg(a, b), seg(b, [0.01, 0.21, 0.07])]  # the third move goes back to the first stop

    def mem():
        path = SimpleNamespace(pieces=[], segments=lambda by: segs)
        return SimpleNamespace(cache={}, frames=lambda phase=None: [1], path=lambda *a, **kw: path, objects=lambda: [])

    plain = mem()
    assert all("to" not in m for m in primitives.demo_path_moves(plain, to=True)) and "route_places" not in plain.cache
    with primitives.options(stream=True):
        m = mem()
        moves = primitives.demo_path_moves(m, to=True)
    assert [mv["to"] for mv in moves] == [1, 2, 1] and len(m.cache["route_places"]) == 3
    assert np.allclose(m.cache["route_places"], [start[:2], a[:2], b[:2]])


def test_stream_demo_path_arrival_is_the_benchmark_rule_on_any_frame_of_the_slice():
    """stream: a demo-path move is done if on some frame of the slice the hand was within STREAM_ROUTE_M of the
    move's place and under STREAM_ROUTE_Z, wherever it is on the last frame."""
    from arbiter_kb.memmod import primitives

    def mem(points, stops=True):
        fr = [SimpleNamespace(obs=SimpleNamespace(ee_xyz=list(p))) for p in points]
        return SimpleNamespace(cache={"route_places": [[0.0, -0.2], [0.0, 0.2]], "route_stops": stops},
                               frames_of=lambda c: fr)

    sweep = [(0.0, y, 0.07) for y in (-0.30, -0.26, -0.22, -0.18, -0.14, -0.10)]  # through the place, on to 0.10 m
    short = [(0.0, y, 0.07) for y in (-0.10, -0.12, -0.14, -0.16)]  # stops 0.04 m before it
    high = [(0.0, y, 0.16) for y in (-0.30, -0.26, -0.22, -0.18, -0.14, -0.10)]
    with primitives.options(stream=True):
        assert primitives._arrived(mem(sweep), None, {"to": 0}, {}, {})
        assert not primitives._arrived(mem(sweep), None, {"to": 1}, {}, {})
        assert not primitives._arrived(mem(short), None, {"to": 0}, {}, {})
        assert not primitives._arrived(mem(high), None, {"to": 0}, {}, {})
        with primitives._least(True):  # past the step's slices: nearest to its place on the last frame
            assert primitives._arrived(mem(short), None, {"to": 0}, {}, {})
        # places perceived as targets (not the demo hand's stops): no radius, the last frame nearest and still
        still = [(0.0, -0.14, 0.07)] * 5
        assert primitives._arrived(mem(still, stops=False), None, {"to": 0}, {}, {})
        assert not primitives._arrived(mem(short, stops=False), None, {"to": 0}, {}, {})  # still approaching
    assert primitives._arrived(mem(short), None, {"to": 0}, {}, {})  # without stream, as before


def test_stream_least_definitions_and_lost_object_details():
    from arbiter_kb.memmod import primitives

    places = {"right": np.array([0.0, -0.2]), "left": np.array([0.0, 0.2])}
    moving = [SimpleNamespace(obs=SimpleNamespace(ee_xyz=[0.0, y, 0.1])) for y in (-0.11, -0.115, -0.12, -0.125, -0.13)]
    mem = SimpleNamespace(cache={"route_places": [[0.0, -0.2], [0.0, 0.2]]}, frames_of=lambda c: moving)
    with primitives.options(stream=True):
        with primitives._least(True):  # past the step's slices: at a place without having stopped
            assert primitives._visited(mem, None, "right", places, {}, 0.1)
            assert primitives._arrived(mem, None, {"to": 0}, {}, {})
        assert primitives._strict()  # the least definitions end with the block
        assert not primitives._visited(mem, None, "right", places, {}, 0.1)

    def hand(widths):
        fr = [SimpleNamespace(i=k, obs=SimpleNamespace(gripper_width=w)) for k, w in enumerate(widths)]
        return SimpleNamespace(frames_of=lambda c: fr, frames=lambda: fr)

    assert primitives._lost(hand([0.037, 0.0, 0.0, 0.0]), None, moving=False)  # shut on nothing
    assert not primitives._lost(hand([0.0, 0.0, 0.037, 0.0]), None, moving=True)  # not on all of the last frames
    assert primitives._lost(hand([0.08, 0.08, 0.08]), None, moving=True)  # opened during a move
    assert not primitives._lost(hand([0.08, 0.08, 0.08]), None, moving=False)  # opened in a put: a release
    assert not primitives._lost(hand([0.0, 0.0]), None, moving=True)  # fewer than HOLD_FRAMES frames


def test_stream_the_lift_does_not_start_in_the_demonstration():
    """stream K1: a closed run that began in the demonstration is cut at the first execution frame."""
    from arbiter_kb.memmod import primitives

    meta = [("cube_0", "cube", {"color": "red"}), ("target_0", "target", {}), ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs="primc")
    scene = swing_targets() + [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(t, scene, [0, 0, 0.02], width=0.037, video=True) for t in range(5)])  # demonstration: closed, low
    with primitives.options(stream=True):
        step(m, "a", [128, 128], [frame(5 + t, scene, [0, 0, 0.13 + 0.01 * t], width=0.037) for t in range(4)])
        assert m.view().state[0] == "step 1 of 5"  # 0.03 m up within the execution, 0.14 m above the demonstration


def test_direct_fallback_switch(monkeypatch):
    """mop_policy.direct_fallback: the controller is asked by default; MEMMOD_FALLBACK=none turns it off; any other
    value stops the run."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))
    import mop_policy as mp

    monkeypatch.delenv("MEMMOD_FALLBACK", raising=False)
    assert mp.direct_fallback()
    monkeypatch.setenv("MEMMOD_FALLBACK", "none")
    assert not mp.direct_fallback()
    monkeypatch.setenv("MEMMOD_FALLBACK", "off")
    with pytest.raises(SystemExit):
        mp.direct_fallback()


def _released_at(m, A, t=0):
    """Demo: the hand closes on the cube at A and opens there (the anchor is A). Returns the next frame index."""
    for width, ee in [(0.08, A + [0, 0, 0.2])] * 3 + [(0.04, A + [0, 0, 0.01])] * 3 + [(0.08, A + [0, 0, 0.01])]:
        m.step(frame(t, [obj("cube_0", "cube", A)], ee, width, video=True)); t += 1
    return t


def test_geometry_follow_keeps_the_cube_the_detector_calls_a_container():
    """Change A (anchors.RepickMachine(geometry=True)): after the release the anchored cube slides away detected as
    'container'; the geometric follow goes with it, the class-only follow stays at the release point."""
    from arbiter_kb.memmod.anchors import RepickMachine
    A = np.array([0.05, 0.10, 0.02])
    ms = {g: RepickMachine(1, True, True, eligible=True, geometry=g) for g in (False, True)}
    for m in ms.values():
        t = _released_at(m, A)
        for k in range(1, 16):  # 1 cm a frame, the hand far above
            m.step(frame(t, [obj("bin_0", "container", A + [0.0, 0.01 * k, 0.0])], A + [0, 0, 0.3], video=True)); t += 1
    assert np.allclose(ms[True].est, A[:2] + [0.0, 0.15])
    assert np.allclose(ms[False].est, A[:2])


def test_geometry_stale_when_the_cube_vanishes_while_moving_not_when_still():
    """Change B (RepickMachine.stale): the anchored cube slides (more than MOVE_M a frame) and is then not seen: stale
    is the frame of its last sighting. If it stopped before it vanished, or is seen again, not stale. The machine
    without geometry never sets it."""
    from arbiter_kb.memmod.anchors import RepickMachine
    A = np.array([0.05, 0.10, 0.02])
    out = {}
    for case in ("vanish_moving", "vanish_still", "seen_again", "plain"):
        m = RepickMachine(1, True, True, eligible=True, geometry=case != "plain")
        t = _released_at(m, A)
        path = [A + [0.0, 0.01 * k, 0.0] for k in range(1, 6)] + ([A + [0.0, 0.05, 0.0]] * 3
                                                                   if case == "vanish_still" else [])
        for p in path:
            m.step(frame(t, [obj("cube_0", "cube", p)], A + [0, 0, 0.3], video=True)); t += 1
        last = t - 1
        for _ in range(4):  # unseen; another cube far away keeps the frame from being empty
            m.step(frame(t, [obj("cube_1", "cube", A + [0.3, 0, 0])], A + [0, 0, 0.3], video=True)); t += 1
        if case == "seen_again":
            m.step(frame(t, [obj("cube_0", "cube", A + [0.0, 0.06, 0.0])], A + [0, 0, 0.3], video=True)); t += 1
        out[case] = (m.stale, last)
    assert out["vanish_moving"] == (out["vanish_moving"][1], out["vanish_moving"][1])
    assert out["vanish_still"][0] is None and out["seen_again"][0] is None and out["plain"][0] is None


def test_first_sighting_after_a_release_is_not_a_move():
    """RepickMachine(geometry=True): the detection's centre a little off the hand's release point is not counted as
    the cube moving, so a cube seen once after the release and then occluded is not stale."""
    from arbiter_kb.memmod.anchors import RepickMachine
    A = np.array([0.05, 0.10, 0.02])
    m, t = RepickMachine(1, True, True, eligible=True, geometry=True), 0
    for width, ee in [(0.08, A + [0, 0, 0.2])] * 3 + [(0.04, A + [0, 0, 0.01])] * 3 + [(0.08, A + [0, 0, 0.01])]:
        m.step(frame(t, [obj("cube_0", "cube", A + [0.01, 0, 0])], ee, width, video=True)); t += 1
    m.step(frame(t, [obj("cube_1", "cube", A + [0.3, 0, 0])], A + [0, 0, 0.3], video=True))
    assert m.moving is False and m.stale is None and np.allclose(m.est, A[:2] + [0.01, 0])


def test_nested_options_keep_the_outer_switches():
    """primitives.options: a program file's own options (programs/rci) add to the mode's, not replace them."""
    from arbiter_kb.memmod import primitives
    with primitives.options(follow="geometry"):
        with primitives.options(places="flat", checks=True):
            assert primitives._OPTIONS.get() == {"follow": "geometry", "places": "flat", "checks": True}
        assert primitives._OPTIONS.get() == {"follow": "geometry"}
    assert primitives._OPTIONS.get() == {}


def test_rcig_mode_runs_the_rci_tables_with_the_geometric_follow():
    """rcig (module.MODES) loads programs/rci, its own fingerprint, arm mem3dxrcig_m; rci stays a plain directory."""
    import sys
    from pathlib import Path

    import arbiter_kb.memmod.module as mm
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))
    import mop_policy as mp
    assert mm.program_path("rcig", "VideoRepick") == mm.program_path("rci", "VideoRepick")
    assert mm.fingerprint("rcig", "VideoRepick", "bsg") != mm.fingerprint("rci", "VideoRepick", "bsg")
    assert mp.mem3_config("mem3dxrcig_m") == ("rcig", "bsg") and mp.mem3_direct("mem3dxrcig_m")
    assert "rci" not in mm.MODES


def _repick_container(programs):
    """VideoRepick through the Opus table: the demo picks the cube at A and puts it back; in the video it then slides
    away detected as 'container' and vanishes while moving. Returns (view, event kinds, the bound block)."""
    ids = [("cube_0", "cube", {}), ("cube_1", "cube", {})]
    m = module("VideoRepick", "watch the video carefully, then repeatedly pick up and put down the same block that "
               "was previously picked up for two times, finally put it down and press the button to stop", ids,
               programs=programs)
    A, B = np.array([0.0, -0.1, 0.02]), np.array([0.0, 0.15, 0.02])
    mk = [obj(f"button_{k}", "button", p) for k, p in enumerate([[0.2, 0, 0.1], [-0.1, 0.1, 0.05], [0.1, -0.2, 0.08],
                                                                 [-0.2, -0.05, 0.12]])]
    fs, t = [], 0
    for width, ee in [(0.08, A + [0, 0, 0.2])] * 3 + [(0.04, A + [0, 0, 0.01])] * 3 + \
            [(0.08, A + [0, 0, 0.01]), (0.08, A + [0, 0, 0.2])]:
        fs.append(frame(t, mk + [obj("cube_0", "cube", A), obj("cube_1", "cube", B)], ee, width, True)); t += 1
    for k in range(1, 6):  # slides 1 cm a frame, called a container
        fs.append(frame(t, mk + [obj("bin_0", "container", A + [0.01 * k, 0, 0]), obj("cube_1", "cube", B)],
                        A + [0, 0, 0.3], 0.08, True)); t += 1
    for _ in range(3):
        fs.append(frame(t, mk + [obj("cube_1", "cube", B)], A + [0, 0, 0.3], 0.08, False)); t += 1
    m.feed(fs)
    return m.view(), [e["kind"] for e in m.mem.cache.get("events", [])], m.mem.cache["bound"]["block"]


def test_rcig_follows_the_container_and_logs_the_stale_pick_without_blocking():
    """rcig: the estimate went with the 'container' (A + 5 cm in x) and the pick logs track_stale but is still given;
    rci (unchanged) keeps the release point and logs nothing new."""
    v, ev, b = _repick_container("rcig")
    assert v.choice == "a" and v.point is not None and "track_stale" in ev
    assert np.allclose(b["xy"], [0.05, -0.1]) and b["stale"] is not None
    v0, ev0, b0 = _repick_container("rci")
    assert v0.choice == "a" and "track_stale" not in ev0 and "stale" not in b0
    assert np.allclose(b0["xy"], [0.0, -0.1])


def test_only_the_pi05_stream_mode_has_the_subset_tracker():
    """Only the two pi0.5 stream modes (rcigs, rcigu) follow with the subset tracker; only rcigu decides by evidence
    (ai/plans/pi05_exec.md, "方法修改"), and it is rcigs plus that one switch. Every other mode is as it was."""
    from arbiter_kb.memmod import module

    assert [m for m, v in module.MODES.items() if v[1].get("tracker")] == ["rcigs", "rcigu", "rcigt"]
    assert module.MODES["rcigs"][1]["tracker"] == module.MODES["rcigu"][1]["tracker"] == "subset"
    assert [m for m, v in module.MODES.items() if "evidence" in v[1]] == ["rcigu", "rcigt"]
    assert module.MODES["rcigu"] == ("rci", {**module.MODES["rcigs"][1], "evidence": True}, "memi_slots")
    assert {m: v for m, v in module.MODES.items() if m not in ("rcigu", "rcigt")} == {
        "prim1": ("prim", {"commit": True}, "memi_slots"),
        "prim1f": ("prim", {"commit": True, "places": "flat"}, "memi_slots"),
        "primc": ("primc", {"commit": True, "places": "flat", "checks": True}, "memi_slots"),
        "primcn": ("primc", {"commit": True, "places": "flat", "checks": True}, "memi_named"),
        "rcig": ("rci", {"follow": "geometry"}, "memi_slots"),
        "rcigs": ("rci", {"follow": "geometry", "stream": True, "tracker": "subset"}, "memi_slots"),
        "rcis": ("rci", {"stream": True}, "memi_named")}


def test_stream_a_pick_also_needs_the_width_of_a_held_object():
    """stream: picked up only if the fingers hold something of an object's width (STREAM_HELD_W) while lifted
    (ai/plans/pi05_exec.md, "修法 6"); the least definition and the other modes do not look at it."""
    from arbiter_kb.memmod import primitives

    def mem(width):
        zs = [0.035] * 4 + [0.06, 0.10, 0.14, 0.18]
        fr = [SimpleNamespace(i=i, t=i, phase="exec", obs=SimpleNamespace(ee_xyz=[0.0, 0.0, z], gripper_width=width))
              for i, z in enumerate(zs)]
        return SimpleNamespace(frames=lambda phase=None: fr, frames_of=lambda c: fr[4:])

    with primitives.options(stream=True):
        assert primitives._grasped(mem(0.037), None, {}, {}, {})
        assert not primitives._grasped(mem(0.032), None, {}, {}, {})  # closed on something narrower than an object
        assert not primitives._grasped(mem(0.045), None, {}, {}, {})
        with primitives._least(True):
            assert primitives._grasped(mem(0.032), None, {}, {}, {})
    with primitives.options(stream="least"):
        assert primitives._grasped(mem(0.032), None, {}, {}, {})
    assert not primitives._strict()  # the other modes never reach the width line
    assert primitives.STREAM_HELD_W == (0.035, 0.040)


# ---- the mode rcigu: roles by evidence, what is not known is said (ai/plans/pi05_exec.md, "方法修改") ----------------
REPICK_GOAL = ("watch the video carefully, then repeatedly pick up and put down the same block that was previously "
               "picked up for two times, finally put it down and press the button to stop")
UNMASK_GOAL = ("watch the video carefully, then pick up the container hiding the green cube, finally pick up another "
               "container hiding the blue cube")


def _swing_mode(programs, places, cube="red"):
    """SwingXtimes in a stream mode: `places` and a cube of colour `cube` at the origin. Returns (module, piece);
    piece(heights) is one slice of frames with the fingers closed on the cube (the table height becomes 0.0)."""
    meta = [("cube_0", "cube", {"color": cube}), ("cube_7", "cube", {"color": "blue"}), ("target_0", "target", {}),
            ("target_1", "target", {})]
    m = module("SwingXtimes", SWING_GOAL, meta, programs=programs)
    start = places + [obj("cube_0", "cube", [0, 0, 0.02])]
    m.feed([frame(t, start, [0, 0, 0.3]) for t in range(5)])
    clock = itertools.count(5)
    piece = lambda zs, scene=None: [frame(next(clock), start if scene is None else scene, [0, 0, z], width=0.037)
                                    for z in zs]
    return m, piece


def _lifted(programs, places):
    """The view after a slice that picked the cube up (the binding event of the places), and the module."""
    m, piece = _swing_mode(programs, places)
    step(m, "a", [128, 128], piece([0.02, 0.02, 0.08, 0.14]))
    return m, m.view(), piece


def test_rcigu_r1_places_with_the_class_and_the_geometry_are_used_alone():
    """R1 (primitives._bind_places): two places that are targets by class and by geometry are the two sides; a flat,
    still track of another class further out than the right target is not a candidate. rcigs (unchanged) counts it
    as a third place and binds it as the right side."""
    fake = obj("cube_7", "cube", [SWING_R[0], -0.30, 0.01])  # flat and still, called a cube, right of the target
    m, v, _ = _lifted("rcigu", swing_targets() + [fake])
    assert (v.state, v.choice, v.point) == (["step 2 of 5"], "b", [156, 52])  # the target itself
    assert {s: m.mem.cache["bound"][s]["px"] for s in ("right", "left")} == {"right": [156, 52], "left": [156, 220]}
    assert "bind_ambiguous" not in [e["kind"] for e in m.mem.cache.get("events", [])]
    m, v, _ = _lifted("rcigs", swing_targets() + [fake])
    assert (v.choice, v.point) == ("b", [156, 8]) and m.mem.cache["bound"]["right"]["px"] == [156, 8]
    assert [e["kind"] for e in m.mem.cache["events"]] == ["bind_ambiguous"]


def test_rcigu_r1_a_flat_track_of_another_class_only_fills_a_gap():
    """R1: with fewer places of the class than sides, a flat still track of another class fills the gap (as rcigs
    and prim1f do); without the flat switch the option changes nothing (the class alone, as before)."""
    from arbiter_kb.memmod import primitives

    right = obj("cube_7", "cube", [SWING_R[0], SWING_R[1], 0.01])
    for programs in ("rcigu", "rcigs"):
        m, v, _ = _lifted(programs, [obj("target_1", "target", SWING_L), right])
        assert (v.state, v.choice, v.point) == (["step 2 of 5"], "b", [156, 52]), programs
    spec, found = {"bind": "extremes", "cls": "target", "sides": ["right", "left"]}, {}
    for evidence in (False, True):
        for flat in (False, True):
            m, _, _ = _lifted("rcis", swing_targets() + [obj("cube_7", "cube", [SWING_R[0], -0.30, 0.01])])
            m.mem.cache["bound"], m.mem.cache["places"] = {}, {}
            with primitives.options(evidence=evidence):
                assert primitives._bind_places(m.mem, spec, flat) is True
            found[evidence, flat] = m.mem.cache["bound"]["right"]["px"]
    assert found == {(False, False): [156, 52], (False, True): [156, 8], (True, False): [156, 52],
                     (True, True): [156, 52]}


def test_rcigu_u1_a_role_that_is_not_bound_gives_the_step_without_a_point():
    """U1 (primitives.run): a role without a candidate (the goal's colour is not seen; no grasp in the
    demonstration) does not end the episode: the step's choice with point None and the reason in the state. The old
    modes give no choice (rcigs: "role unknown" before the first grasp, "roles not found" for a needed role)."""
    seen = {}
    for programs in ("rcigu", "rcigs", "rcig"):
        m, _ = _swing_mode(programs, swing_targets(), cube="blue")  # the goal says red
        v = seen[programs, "swing"] = m.view()
        assert m.mem.cache["bound"]["cube"] is None
        m = module("VideoRepick", REPICK_GOAL, [("cube_0", "cube", {}), ("cube_1", "cube", {})], programs=programs)
        m.feed([frame(t, [obj("cube_0", "cube", [0.0, -0.1, 0.02])], [0, 0, 0.3]) for t in range(4)])
        seen[programs, "repick"] = m.view()
        assert m.mem.cache["bound"]["block"] is None
    v = seen["rcigu", "swing"]
    assert (v.state, v.choice, v.point, v.why) == (["step 1 of 5", "role cube not bound"], "a", None, "pick cube")
    v = seen["rcigu", "repick"]
    assert (v.state, v.choice, v.point, v.why) == (["step 1 of 5", "role block not bound"], "a", None, "pick block")
    assert 0 < v.confidence < 0.9  # lower than a step with a point
    for programs in ("rcigs", "rcig"):
        v = seen[programs, "swing"]
        assert (v.state, v.choice, v.point, v.why) == (["step 1 of 5", "role cube not bound"], None, None,
                                                       "role unknown")
        v = seen[programs, "repick"]
        assert (v.state, v.choice, v.why) == (["cannot bind the roles block"], None, "roles not found")


def test_rcigu_u1_a_blocked_check_gives_the_step_without_a_point_and_binding_is_tried_again():
    """U1: a move whose `pre` check blocks (K4: one place known, two needed) is given without a point, with the
    side in `why` (the sentence needs it). Progress is as before: the move is not passed while its place is not
    bound, and the place is bound at the first decision that sees it, from when on the point is given. rcigs ends
    at the same view (no choice)."""
    one = [obj("target_1", "target", SWING_L)]
    m, v, piece = _lifted("rcigu", one)
    assert (v.state, v.choice, v.point, v.why) == (["step 2 of 5", "check K4 places failed"], "b", None, "move right")
    assert "right" not in m.mem.cache["bound"]
    held = [obj("cube_0", "cube", [0, 0, 0.14])]
    step(m, "b", None, piece([0.14] * 4, one + held))  # executed without a place: not passed
    v = m.view()
    assert (v.state, v.choice, v.point) == (["step 2 of 5", "check K4 places failed"], "b", None)
    step(m, "b", None, piece([0.14] * 4, swing_targets() + held))  # the other target is seen
    v = m.view()
    assert (v.state, v.choice, v.point, v.why) == (["step 2 of 5"], "b", [156, 52], "move right")
    m, v, _ = _lifted("rcigs", one)
    assert v.choice is None and v.point is None and v.why == "roles not found"
    m, v, _ = _lifted("rcis", one)
    assert v.choice is None and v.why == "roles not found"


def test_rcigu_u1_the_blocked_check_branch_itself():
    """U1, the `pre` branch alone (the table without its `need` list, so the old modes reach the check): blocked
    gives no choice without the option and the step's choice with point None with it. A blocked step that has no
    role stays without a choice (there is no role to say unknown)."""
    import copy
    import importlib.util

    import arbiter_kb.memmod.module as mm
    from arbiter_kb.memmod import primitives

    spec = importlib.util.spec_from_file_location("rci_swing_copy", mm.program_path("rci", "SwingXtimes"))
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    recipe = copy.deepcopy(table.RECIPE)
    del recipe["need"]
    views = {}
    for evidence in (False, True):
        m, _, _ = _lifted("rcis", [obj("target_1", "target", SWING_L)])
        m.mem.cache.clear()
        with primitives.options(places="flat", checks=True, stream=True, evidence=evidence):
            views[evidence] = primitives.run(m.mem, recipe, commit=True)
    v = views[False]
    assert (v.state, v.choice, v.why) == (["step 2 of 5", "check K4 places failed"], None, "blocked by a check")
    v = views[True]
    assert (v.state, v.choice, v.point, v.why) == (["step 2 of 5", "check K4 places failed"], "b", None, "move right")
    norole = copy.deepcopy(recipe)
    norole["steps"] = [{"do": "put", "pre": [["places", {"k": 2, "cls": "target"}]], "done": [["released", {}]]},
                       {"do": "press", "terminal": True}]
    for evidence in (False, True):
        m, _, _ = _lifted("rcis", [obj("target_1", "target", SWING_L)])
        m.mem.cache.clear()
        with primitives.options(places="flat", checks=True, stream=True, evidence=evidence):
            v = primitives.run(m.mem, norole, commit=True)
        assert (v.state, v.choice, v.why) == (["step 1 of 2", "check K4 places failed"], None, "blocked by a check")


def test_rcigu_u1_an_unknown_hiding_container_gives_the_pick_without_a_point():
    """U1: no container is known to hide the goal's cube: the pick is given with point None (rcigs: no choice).
    U2: a pick for a colour the goal does not name has no sentence at all, so it stays without a choice."""
    ids = [("cube_0", "cube", {"color": "green"}), ("cube_1", "cube", {"color": "blue"})]
    views = {}
    for programs in ("rcigu", "rcigs"):
        for goal in (UNMASK_GOAL, "watch the video carefully, then pick up the container"):
            m = module("VideoUnmaskSwap", goal, ids, programs=programs)
            m.feed([frame(t, [obj("cube_0", "cube", [0.0, -0.1, 0.02])], [0, 0, 0.3]) for t in range(4)])
            views[programs, goal == UNMASK_GOAL] = m.view()
            assert not m.errors
    v = views["rcigu", True]
    assert (v.state, v.choice, v.point, v.why) == (["step 1 of 3", "hiding container unknown"], "a", None, "pick")
    v = views["rcigs", True]
    assert (v.state, v.choice, v.point, v.why) == (["step 1 of 3"], None, None, "hiding container unknown")
    for programs in ("rcigu", "rcigs"):
        v = views[programs, False]
        assert (v.state, v.choice, v.why) == (["step 1 of 3"], None, "no such colour in the goal")


def test_rcigu_u1_a_followed_object_that_is_lost_or_stale_has_no_point():
    """U1 (primitives._point): a followed profile whose track is lost or stale gives no point under the option and
    its old pixel without it; a sound profile gives its pixel in both. Through the mode: the block that slid away
    and vanished (stale) is still picked, with point None in rcigu and with the old pixel in rcigs and rcig."""
    from arbiter_kb.memmod import primitives

    s, px = {"do": "pick", "role": "block"}, [108, 88]
    profiles = {"sound": {"px": px, "lost": None, "stale": None}, "plain": {"px": px},
                "lost": {"px": px, "lost": 7, "stale": None}, "stale": {"px": px, "lost": None, "stale": 12},
                "lost at frame 0": {"px": px, "lost": 0}, "stale at frame 0": {"px": px, "stale": 0}}
    for name, profile in profiles.items():
        assert primitives._point(None, s, {"block": profile}) == px, name  # no option: always the pixel
        with primitives.options(evidence=True):
            assert primitives._point(None, s, {"block": profile}) == (px if name in ("sound", "plain") else None), name
            assert primitives._point(None, s, {"block": None}) is None
    views = {programs: _repick_container(programs) for programs in ("rcigu", "rcigs", "rcig")}
    for programs, (v, events, block) in views.items():
        assert v.choice == "a" and v.state == ["step 1 of 5"] and "track_stale" in events, programs
        assert block["stale"] is not None and block["px"] == px
        assert v.point == (None if programs == "rcigu" else px), programs


def test_rcigu_u2_a_table_without_steps_still_ends():
    """U2: only when nothing can be done does the mode give no choice: a table whose steps cannot be read."""
    from arbiter_kb.memmod import primitives

    m, _ = _swing_mode("rcis", swing_targets())
    recipe = {"labels": {"pick": [["pick", "cube"]]}, "roles": {}, "steps": []}
    for evidence in (False, True):
        with primitives.options(places="flat", checks=True, stream=True, evidence=evidence):
            v = primitives.run(m.mem, recipe, commit=True)
        assert (v.state, v.choice, v.why) == (["no steps could be read"], None, "no steps")


def test_evidence_option_is_off_unless_set_and_does_not_outlive_its_context():
    from arbiter_kb.memmod import primitives

    assert primitives._evidence() is False
    with primitives.options(evidence=True):
        assert primitives._evidence() is True
        with primitives.options(places="flat", checks=True):  # a program file's own options keep it
            assert primitives._evidence() is True
    assert primitives._evidence() is False
    with primitives.options(stream=True, tracker="subset", follow="geometry"):  # rcigs
        assert primitives._evidence() is False


# ---- timed steps: rules T1 and T2 (ai/plans/pi05_exec.md, "原则三的细则"); written from the rules, before the wiring ---
STOP_A, STOP_B = np.array([0.10, -0.15]), np.array([0.10, 0.15])  # the two ends of the cube's path
STOP_PLACE = [0.10, 0.05, 0.01]  # the target: at two thirds of the path, not in the middle
STOP_BUTTON = [-0.25, 0.0, 0.02]
STOP_META = [("cube_0", "cube", {}), ("target_0", "target", {}), ("button_0", "button", {})]
STOP_OPTS = {"places": "flat", "checks": True, "stream": True}  # what programs/rci/StopCube.py and a stream mode set


def _stop_xy(t, leg=60, a=STOP_A, b=STOP_B):
    """The cube at time t: from a (at rest at time 0) to b in `leg` steps and back, slow at the ends."""
    s = (1 - np.cos(np.pi * (t % leg) / leg)) / 2
    return a + (b - a) * (1 - s if (t // leg) % 2 else s)


def _stop_pass(n, leg=60, f=2 / 3):
    """The exact time of the n-th pass over the point at the fraction f of the path."""
    ph = np.arccos(1 - 2 * f) / np.pi
    return (n - 1 + (ph if n % 2 else 1 - ph)) * leg


def _stop_hand(t):
    """To the top of the button at 5 mm a step, there at step 40, still from then on."""
    return [-0.05 - 0.005 * min(t, 40), 0.0, 0.15]


def _stop_frame(t, things=None, hand=_stop_hand, cube=True, leg=60):
    """One frame: the moving cube, the button and `things` (default: the target). things: [(id, cls, xyz or a function
    of t giving xyz or None for not seen)]."""
    things = [("target_0", "target", STOP_PLACE)] if things is None else things
    objs = [obj("button_0", "button", STOP_BUTTON)]
    if cube:
        objs.append(obj("cube_0", "cube", [*_stop_xy(t, leg), 0.02]))
    for oid, cls, at in things:
        at = at(t) if callable(at) else at
        if at is not None:
            objs.append(obj(oid, cls, at))
    return frame(t, objs, hand(t))


def _stop_module(ordinal="third", programs="rcis", meta=STOP_META):
    return module("StopCube", f"press the button to stop the cube on the target for the {ordinal} time", meta,
                  programs=programs)


def _stop_recipe():
    import importlib.util

    import arbiter_kb.memmod.module as mm

    spec = importlib.util.spec_from_file_location("rci_stop_copy", mm.program_path("rci", "StopCube"))
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    return table.RECIPE


def _stop_view(m, recipe=None, **opts):
    from arbiter_kb.memmod import primitives

    with primitives.options(**STOP_OPTS, **opts):
        return primitives.run(m.mem, recipe or _stop_recipe(), commit=True)


def _stop_drive(m, view, frame_at=_stop_frame, t_end=208):
    """The episode loop of a stream executor: ask, run the choice for a slice of 16 steps (the last slice of a wait
    only up to mem.cache["wait_until"], as stress/pi05_episode.slice_steps), ask again. Returns one row per decision:
    (latest frame time, choice, wait_until, a copy of mem.cache["event"])."""
    m.feed([frame_at(0)])
    t, rows, wait = 0, [], m.mem.label("remain", "static")
    while t < t_end:
        v = view()
        until, event = m.mem.cache.get("wait_until"), m.mem.cache.get("event")
        rows.append((t, v.choice, until, None if event is None else dict(event)))
        if v.choice is None:
            break
        k = 16 if until is None or v.choice != wait else min(16, max(1, int(np.ceil(until - t))))
        step(m, v.choice, None, [frame_at(u) for u in range(t + 1, t + k + 1)])
        t += k
    return rows


def _motion_mem(frame_at, t_end=96, meta=STOP_META):
    m = _stop_module(meta=meta)
    m.feed([frame_at(t) for t in range(t_end + 1)])
    return m.mem


def test_motion_event_names_the_mover_the_place_and_the_time():
    """T1 (motion.event): the mover is the track that goes to and fro on the table, the place the still thing on its
    line (not the button beside it), the time the n-th pass: counted when seen, predicted after the first turn."""
    from arbiter_kb.memmod import motion

    mem = _motion_mem(_stop_frame)  # 96 steps: the turn at 60 and the passes at 36.5 and 83.5 are seen
    for n in (1, 2, 3, 4):
        e = motion.event(mem, n)
        assert set(e) >= {"time", "mover", "place"} and (e["mover"], e["place"]) == ("cube_0", "target_0")
        assert e["time"] is not None and abs(e["time"] - _stop_pass(n)) <= 3, (n, e)
    e = motion.event(_motion_mem(_stop_frame, t_end=40), 3)  # no turn yet: who and where are known, when is not
    assert (e["time"], e["mover"], e["place"]) == (None, "cube_0", "target_0")


def test_motion_event_without_a_place_has_no_time_and_does_not_use_the_middle():
    """T1: the place is a still thing (R3: seen at least TABLE_MIN_N times, half the sightings within 0.01 m of the
    median) at table height within anchors.MERGE_M of the mover's line. None such: the place and the time are None
    (the middle of the two ends is not used), the mover is still named."""
    from arbiter_kb.memmod import anchors, motion

    assert anchors.MERGE_M == 0.05 and anchors.TABLE_MIN_N == 3
    line_x = STOP_PLACE[0]
    drift = lambda t: [line_x - 0.03 + 0.06 * t / 96, 0.05, 0.01]  # 0.06 m in all: not still, and not a mover
    cases = {"none": [],
             "beside the line": [("target_0", "target", [line_x + 0.08, 0.05, 0.01])],
             "in the air": [("target_0", "target", [line_x, 0.05, 0.20])],
             "seen twice": [("target_0", "target", lambda t: STOP_PLACE if t < 2 else None)],
             "not still": [("target_0", "target", drift)]}
    for name, things in cases.items():
        e = motion.event(_motion_mem(lambda t, things=things: _stop_frame(t, things)), 2)
        assert (e["time"], e["mover"], e["place"]) == (None, "cube_0", None), name
    near = [("target_0", "target", [line_x + 0.03, 0.05, 0.01])]  # within MERGE_M of the line: the place
    e = motion.event(_motion_mem(lambda t: _stop_frame(t, near)), 2)
    assert e["place"] == "target_0" and e["time"] is not None and abs(e["time"] - _stop_pass(2)) <= 3


def test_motion_event_of_several_places_takes_the_one_called_target():
    """T1: a single still thing on the line is the place whatever the detector calls it; of several, the one called
    "target"; several targets (or several things and no target): not known."""
    from arbiter_kb.memmod import motion

    meta = STOP_META + [("target_1", "target", {}), ("cube_5", "cube", {}), ("cube_6", "cube", {})]
    other, third = [0.10, -0.08, 0.02], [0.10, 0.11, 0.02]
    cases = [([("cube_5", "cube", other)], "cube_5"),
             ([("cube_5", "cube", other), ("target_0", "target", STOP_PLACE)], "target_0"),
             ([("target_0", "target", STOP_PLACE), ("target_1", "target", other)], None),
             ([("cube_5", "cube", other), ("cube_6", "cube", third)], None)]
    for things, place in cases:
        e = motion.event(_motion_mem(lambda t, things=things: _stop_frame(t, things), meta=meta), 2)
        assert e["mover"] == "cube_0" and e["place"] == place, things
        assert (e["time"] is None) == (place is None), things
    e = motion.event(_motion_mem(lambda t: _stop_frame(t, cases[0][0]), meta=meta), 2)
    assert abs(e["time"] - _stop_pass(2, f=(other[1] - STOP_A[1]) / 0.30)) <= 3  # timed for the place that was found


@pytest.mark.parametrize("hidden", ["absent", "not visible"])
def test_motion_event_the_mover_rules(hidden):
    """T1, the mover: at table height, a range over 0.08 m, a frame-to-frame step of at most anchors.FOLLOW_M, seen
    in at least half the frames since it was first seen. A track that breaks one of these is not the mover (mover
    and time None); two movers: None."""
    from arbiter_kb.memmod import anchors, motion

    assert anchors.FOLLOW_M == 0.03
    meta = STOP_META + [("cube_1", "cube", {})]
    target = ("target_0", "target", STOP_PLACE)

    def mem_of(second, t_end=96):
        def at(t):
            f = _stop_frame(t, [target], cube=False)
            p = second(t)
            if p is not None:
                f.objects["cube_1"] = obj("cube_1", "cube", p)
            elif hidden == "not visible":
                f.objects["cube_1"] = obj("cube_1", "cube", [0, 0, 0], visible=False)
            return f
        return _motion_mem(at, t_end, meta)

    good = lambda t: [*_stop_xy(t), 0.02]
    e = motion.event(mem_of(good), 2)  # the scene itself: this track is a mover
    assert (e["mover"], e["place"]) == ("cube_1", "target_0") and abs(e["time"] - _stop_pass(2)) <= 3
    sometimes = lambda t: good(t) if t % 2 == 0 or t < 5 else None  # seen in a little over half of the frames
    assert motion.event(mem_of(sometimes), 2)["mover"] == "cube_1"
    broken = {"short range": lambda t: [*_stop_xy(t, a=np.array([0.10, -0.03]), b=np.array([0.10, 0.03])), 0.02],
              "in the air": lambda t: [*_stop_xy(t), 0.20],
              "steps over FOLLOW_M": lambda t: [0.10, -0.15 + 0.30 * abs((t % 12) - 6) / 6, 0.02],  # 0.05 m a frame
              "seen a third of the time": lambda t: good(t) if t % 3 == 0 else None}  # 0.024 m at most between sightings
    for name, second in broken.items():
        e = motion.event(mem_of(second), 2)
        assert (e["time"], e["mover"]) == (None, None), name

    def two(t):  # two tracks that both go to and fro
        f = _stop_frame(t, [target])
        f.objects["cube_1"] = obj("cube_1", "cube", [-0.10, *_stop_xy(t + 17)[1:], 0.02])
        return f
    e = motion.event(_motion_mem(two, meta=meta), 2)
    assert (e["time"], e["mover"]) == (None, None)


def test_t2_a_step_without_a_check_is_passed_once_the_hand_rests_at_the_end_of_a_slice():
    """T2 (run, stream + evidence + timed): "prepare" has no check and is not the last step: it is passed at the end of a
    slice whose last anchors.HOLD_FRAMES frames moved the hand no more than anchors.MOVE_M, and not while the hand
    still moves at the slice's end, even if it rested earlier in the slice."""
    from arbiter_kb.memmod import anchors

    assert (anchors.HOLD_FRAMES, anchors.MOVE_M) == (3, 0.004)
    m = _stop_module()
    rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30), t_end=64)
    assert [(t, c) for t, c, _, _ in rows] == [(0, "a"), (16, "a"), (32, "a"), (48, "b")]  # still from step 40

    def pausing(t):  # moves to 20, rests 21-27, moves 28-44, rests from 45
        x = min(t, 20) + max(0, min(t, 44) - 27)
        return [-0.05 - 0.005 * x, 0.0, 0.15]
    m = _stop_module()
    rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30),
                       lambda t: _stop_frame(t, hand=pausing), t_end=64)
    assert [(t, c) for t, c, _, _ in rows] == [(0, "a"), (16, "a"), (32, "a"), (48, "b")]

    moving = lambda t: [-0.05 - 0.005 * t, 0.0, 0.15]  # never rests: the step is never passed
    m = _stop_module()
    rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30),
                       lambda t: _stop_frame(t, hand=moving), t_end=128)
    assert {c for _, c, _, _ in rows} == {"a"} and m.mem.cache.get("wait_until") is None


def test_t1_the_wait_ends_at_the_event_time_minus_the_lead_and_the_press_stays():
    """T1 (run, stream + evidence + timed, lead 30): while the latest frame is before E - lead the choice is the wait and
    mem.cache["wait_until"] is E - lead; E is not known before the first turn (still the wait, wait_until None);
    once the latest frame has reached E - lead the choice is the press, and it stays the press."""
    m = _stop_module("third")
    rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30))
    truth = _stop_pass(3) - 30  # 126.5
    at = {t: (c, until, event) for t, c, until, event in rows}
    assert at[48][:2] == ("b", None)  # the wait has begun; the turn at step 60 is not seen: E is not known
    choice, until, event = at[96]  # the turn and two passes are seen
    assert choice == "b" and (event["mover"], event["place"]) == ("cube_0", "target_0")
    assert abs(event["time"] - _stop_pass(3)) <= 3 and until == event["time"] - 30
    waits = [(t, until) for t, c, until, _ in rows if c == "b"]
    assert all(until is None or t < until for t, until in waits)  # never the wait at or after E - lead
    first = next(t for t, c, _, _ in rows if c == "c")
    assert abs(first - truth) <= 4 and first >= waits[-1][1]  # 3 steps of prediction and the rounding up to a step
    assert first % 16 != 0  # the last slice of the wait was cut at E - lead, not at a multiple of 16
    after = [c for t, c, _, _ in rows if t >= first]
    assert len(after) >= 3 and set(after) == {"c"}  # also after the pass itself has been seen
    assert [c for t, c, _, _ in rows if t < 48] == ["a", "a", "a"]


def test_t1_wait_until_is_not_left_behind_once_the_press_is_given():
    """T1: "only the last slice of the wait is cut short". stress/pi05_episode.slice_steps reads
    mem.cache["wait_until"], so a time left there after the wait would cut every slice of the press to one step."""
    m = _stop_module("third")
    rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30))
    press = [(t, until) for t, c, until, _ in rows if c == "c"]
    assert press and all(until is None for _, until in press), press


def test_t1_an_event_time_that_is_not_known_keeps_the_wait():
    """T1: E not known (no place; two places; nothing moves): the wait is given at every decision, nothing is
    guessed, wait_until stays None and mem.cache["event"] says what was found."""
    meta = STOP_META + [("target_1", "target", {})]
    scenes = {"no place": (lambda t: _stop_frame(t, []), "cube_0", None),
              "two places": (lambda t: _stop_frame(t, [("target_0", "target", STOP_PLACE),
                                                       ("target_1", "target", [0.10, -0.08, 0.01])]), "cube_0", None),
              "no mover": (lambda t: _stop_frame(t, cube=False), None, None)}
    for name, (frame_at, mover, place) in scenes.items():
        m = _stop_module("second", meta=meta)
        rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30), frame_at)
        assert [c for t, c, _, _ in rows if t >= 48] == ["b"] * 10, name
        assert all(until is None for _, _, until, _ in rows), name
        event = rows[-1][3]
        assert event is not None and event["time"] is None, name
        if name != "no mover":  # with no mover the place has no line to be on
            assert (event["mover"], event["place"]) == (mover, place), name
        assert event["mover"] == mover, name


def test_t1_a_prediction_that_comes_after_its_moment_gives_the_press_at_once():
    """T1: the second pass (83.5) minus the lead (30) is before the first turn (60), the earliest a prediction can be
    made: the wait lasts until E is known, and the first decision that knows it gives the press."""
    m = _stop_module("second")
    rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30))
    first = next(t for t, c, _, _ in rows if c == "c")
    assert 64 <= first <= 96 and {c for t, c, _, _ in rows if 48 <= t < first} == {"b"}
    assert {c for t, c, _, _ in rows if t >= first} == {"c"}


def test_t1_the_lead_is_the_option_of_the_mode():
    """T1: L comes from the option `lead`: with 10 the wait ends 20 steps later than with 30."""
    firsts = {}
    for lead in (30, 10):
        m = _stop_module("third")
        rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=lead))
        firsts[lead] = next(t for t, c, _, _ in rows if c == "c")
        assert abs(firsts[lead] - (_stop_pass(3) - lead)) <= 4, lead
    assert 16 <= firsts[10] - firsts[30] <= 24


def test_without_evidence_the_timed_steps_are_as_before():
    """The old stream mode (rcigs: stream without evidence): the step without a check is given until the episode
    ends, a wait never ends by time, and no "wait_until" appears. The same short table with evidence does end its
    wait (so the old-mode half of this test is not empty)."""
    m = _stop_module("third")
    rows = _stop_drive(m, lambda: _stop_view(m))
    assert {c for _, c, _, _ in rows} == {"a"} and len(rows) == 13 and "wait_until" not in m.mem.cache
    short = {**_stop_recipe(), "steps": [{"do": "static", "wait": True}, {"do": "press", "terminal": True}]}
    m = _stop_module("third")
    rows = _stop_drive(m, lambda: _stop_view(m, short))
    assert {c for _, c, _, _ in rows} == {"b"} and len(rows) == 13 and "wait_until" not in m.mem.cache
    m = _stop_module("third")
    rows = _stop_drive(m, lambda: _stop_view(m, short, evidence=True, timed=True, lead=30))
    assert abs(next(t for t, c, _, _ in rows if c == "c") - (_stop_pass(3) - 30)) <= 4


def test_evidence_without_timed_leaves_the_timed_steps_as_before():
    """The mode rcigu (stream + evidence, no `timed`): for the timed steps it is as rcigs. The step without a check
    is given until the episode ends, a wait never ends by time, and neither "wait_until" nor "event" appears in
    mem.cache; a `lead` alone does not switch the rules on either."""
    _timed_rules_stay_off({"evidence": True}, {"evidence": True, "lead": 30})


def test_timed_without_evidence_leaves_the_timed_steps_as_before():
    """The timed rules need `evidence` too: `timed` and `lead` on a plain stream mode change nothing."""
    _timed_rules_stay_off({"timed": True, "lead": 30})


def _timed_rules_stay_off(*options):
    short = {**_stop_recipe(), "steps": [{"do": "static", "wait": True}, {"do": "press", "terminal": True}]}
    for opts in options:
        m = _stop_module("third")
        rows = _stop_drive(m, lambda: _stop_view(m, **opts))
        assert {c for _, c, _, _ in rows} == {"a"} and len(rows) == 13, opts
        assert "wait_until" not in m.mem.cache and "event" not in m.mem.cache, opts
        m = _stop_module("third")
        rows = _stop_drive(m, lambda: _stop_view(m, short, **opts))
        assert {c for _, c, _, _ in rows} == {"b"} and len(rows) == 13, opts
        assert "wait_until" not in m.mem.cache and "event" not in m.mem.cache, opts


def test_the_modes_rcigt_rcigu_and_rcigs_on_the_stop_table():
    """The whole path through module.MODES: rcigt passes "prepare" when the hand rests, waits, and presses at
    E - 30 (its `lead`); rcigu and rcigs give "prepare" until the end and write no "wait_until" or "event"."""
    m = _stop_module("third", programs="rcigt")
    rows = _stop_drive(m, m.view)
    assert [(t, c) for t, c, _, _ in rows[:4]] == [(0, "a"), (16, "a"), (32, "a"), (48, "b")]
    first = next(t for t, c, _, _ in rows if c == "c")
    assert abs(first - (_stop_pass(3) - 30)) <= 4 and {c for t, c, _, _ in rows if t >= first} == {"c"}
    for programs in ("rcigu", "rcigs"):
        m = _stop_module("third", programs=programs)
        rows = _stop_drive(m, m.view)
        assert {c for _, c, _, _ in rows} == {"a"} and len(rows) == 13, programs
        assert "wait_until" not in m.mem.cache and "event" not in m.mem.cache, programs


def test_only_rcigt_is_timed_and_the_other_modes_are_as_they_were():
    """module.MODES: rcigt is rcigu with the timed rules and a lead of 30 steps (the measured median of pi0.5, T1);
    rcigu is rcigs with `evidence`; no other mode has `timed` or `lead`, and only these two have `evidence`."""
    from arbiter_kb.memmod import module

    assert module.MODES["rcigt"] == ("rci", {**module.MODES["rcigu"][1], "timed": True, "lead": 30}, "memi_slots")
    assert module.MODES["rcigu"] == ("rci", {**module.MODES["rcigs"][1], "evidence": True}, "memi_slots")
    assert [m for m, v in module.MODES.items() if "lead" in v[1]] == ["rcigt"]
    assert [m for m, v in module.MODES.items() if "timed" in v[1]] == ["rcigt"]
    assert sorted(m for m, v in module.MODES.items() if "evidence" in v[1]) == ["rcigt", "rcigu"]


def test_t2_a_hand_that_has_not_started_yet_has_not_done_the_step():
    """T2 (found by the independent review): at rest at the end of a slice counts only once the hand has left where
    it was when the step was first given; a hand that has not started to move has not done the step."""
    def late(t):  # still until 30, moves 30-50, rests from 51
        return [-0.05 - 0.005 * (min(max(t, 30), 50) - 30), 0.0, 0.15]
    m = _stop_module()
    rows = _stop_drive(m, lambda: _stop_view(m, evidence=True, timed=True, lead=30),
                       lambda t: _stop_frame(t, hand=late), t_end=80)
    assert [(t, c) for t, c, _, _ in rows][:5] == [(0, "a"), (16, "a"), (32, "a"), (48, "a"), (64, "b")]
