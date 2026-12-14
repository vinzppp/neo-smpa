import importlib.util
from pathlib import Path

import numpy as np

from arbiter_kb.types import FrameObs, ObjObs

spec = importlib.util.spec_from_file_location("sm_offline", Path(__file__).resolve().parents[1] / "scripts/sm_offline.py")
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)

R, L = np.array([-0.11, -0.19, 0.01]), np.array([-0.07, 0.23, 0.01])
MENU = [{"label": "a", "action": "pick up the cube"}, {"label": "b", "action": "move to the top of the target"},
        {"label": "c", "action": "put the cube on the table"}, {"label": "d", "action": "press the button"}]


def frame(t, ee, width=0.08, extra=()):
    objs = {"target_0": ObjObs("target_0", "target", True, R, np.array([83.0, 81.0]), 1.0),
            "target_1": ObjObs("target_1", "target", True, L, np.array([185.0, 90.0]), 1.0)}
    for oid, xyz in extra:
        objs[oid] = ObjObs(oid, "target", True, np.asarray(xyz, float), np.array([241.0, 20.0]), 1.0)
    return FrameObs(t, objs, np.asarray(ee, float), width, False)


def test_verified_targets_drop_short_and_moving_tracks():
    fs = [frame(t, [0, 0, 0.5]) for t in range(12)]
    fs += [frame(12 + k, [0, 0, 0.5], extra=[("target_9", [-0.04, 0.22 + 0.01 * k, 0.2])]) for k in range(12)]  # moves
    fs += [frame(24, [0, 0, 0.5], extra=[("target_8", [-0.04, 0.30, 0.0])])]  # seen once
    tg = sm.verified_targets(fs)
    assert np.allclose(tg["right"][0], R[:2]) and np.allclose(tg["left"][0], L[:2])
    assert tg["left"][1] == [90, 185]  # [y, x]


def test_counts_swings_and_ignores_two_frame_touch():
    m = sm.SwingMachine(2)
    m.targets = {"right": (R[:2], [81, 83]), "left": (L[:2], [90, 185])}
    t = 0
    def feed(ee, width, n):
        nonlocal t
        for _ in range(n):
            m.step(frame(t, ee, width)); t += 1
    feed([0, 0, 0.1], 0.04, 3)          # grasp
    feed(R, 0.04, 2); feed([0, 0, 0.2], 0.04, 1)  # two frames only: no transition
    assert m.state == "go_right"
    feed(R, 0.04, 3); feed(L, 0.04, 3); feed(R, 0.04, 3)
    assert (m.state, m.swings) == ("go_left", 1)
    feed(L, 0.04, 3)
    assert (m.state, m.swings) == ("put", 2)
    feed([0, 0, 0.1], 0.08, 3)
    assert m.state == "press" and [x[2] for x in m.log] == ["go_right", "go_left", "go_right", "go_left", "put", "press"]


def test_committed_targets_survive_a_later_fake_track():
    m = sm.SwingMachine(1)
    m.targets = sm.verified_targets([frame(t, [0, 0, 0.5]) for t in range(12)])
    m.state = "go_left"
    for k in range(30):  # a persistent static fake further left appears after the commit
        m.step(frame(100 + k, [0, 0, 0.5], extra=[("target_4", [-0.04, 0.30, 0.22])]))
    assert m.choice(MENU) == ("b", [90, 185])  # the machine keeps the committed set


def test_side_at_maps_a_pixel_to_the_nearest_truth_target():
    row = {"gt": [["target", "temp_target_0", [81, 83], list(R)], ["target", "temp_target_1", [90, 185], list(L)],
                  ["blue cube", "cube_blue_0", [87, 125], [0, 0, 0.02]]]}
    tt = sm.truth_targets(row)
    assert sm.side_at([82, 84], tt) == "right" and sm.side_at([88, 180], tt) == "left"
    assert sm.side_at([20, 241], tt) == "left" and sm.side_at(None, tt) is None


def test_side_at_survives_a_target_covered_later():
    """A later truth row drops the covered left target; scoring uses the episode-start targets."""
    start = {"gt": [["target", "t0", [74, 69], [-0.156, -0.25, 0.005]], ["target", "t1", [81, 170], [-0.11, 0.18, 0.005]]]}
    later = {"gt": [["target", "t0", [74, 69], [-0.156, -0.25, 0.005]]]}
    assert sm.truth_targets(later)["left"][1] == sm.truth_targets(later)["right"][1]  # why the row must not be used
    assert sm.side_at([23, 200], sm.truth_targets(start)) == "left"


def test_ontable_drops_high_and_rare_tracks():
    """Card 1: a persistent track 0.2 m up and a table-level track seen twice are both ignored."""
    fs = [frame(t, [0, 0, 0.5], extra=[("target_5", [-0.05, 0.40, 0.2])]) for t in range(12)]
    fs += [frame(12 + k, [0, 0, 0.5], extra=[("target_6", [-0.05, -0.40, 0.0])]) for k in range(2)]
    tg = sm.ontable_targets(fs)
    assert np.allclose(tg["right"][0], R[:2]) and np.allclose(tg["left"][0], L[:2])
    assert sm.ontable_targets(fs[:1] * 2) is None  # each true target seen twice only: cannot tell


def _vr():
    s = importlib.util.spec_from_file_location("sm_offline_vr", Path(__file__).resolve().parents[1] / "scripts/sm_offline_vr.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def test_repick_anchors_at_release_and_follows_a_moving_cube():
    vr = _vr()
    m = vr.RepickMachine(1)
    def f(t, ee, w, cubes, video=True):
        objs = {f"c{i}": ObjObs(f"c{i}", "cube", True, np.array([x, y, 0.02]), np.array([10.0 * i, 5.0]), 1.0)
                for i, (x, y) in enumerate(cubes)}
        return FrameObs(t, objs, np.asarray(ee, float), w, video)
    cubes = [(0.0, 0.0), (0.0, 0.2)]
    m.step(f(0, [0, 0, 0.02], 0.04, cubes)); m.step(f(1, [0, 0, 0.02], 0.08, cubes))  # demo grasp and release at (0,0)
    for k in range(1, 11):  # the two cubes swap places in 2 cm steps along separate lanes
        m.step(f(1 + k, [0, 0, 0.3], 0.08, [(0.02 * k, 0.02 * k), (-0.02 * k, 0.2 - 0.02 * k)]))
    assert np.allclose(m.est, [0.2, 0.2])
    m.step(f(20, [0, 0, 0.3], 0.08, [(0.2, 0.2), (-0.2, 0.0)], video=False))
    lab, pt, unsure = m.choice([{"label": "a", "action": "pick up the cube"}])
    assert lab == "a" and pt == [5, 0] and not unsure


def test_camera_fit_recovers_a_projection():
    vr = _vr()
    P = np.array([[300.0, 0, 128, 10], [0, 300.0, 128, 20], [0, 0, 1.0, 1.5]])
    rng = np.random.default_rng(0)
    pairs = [(X, vr.project(P, X)) for X in rng.uniform(-0.3, 0.3, (30, 3))]
    X = np.array([0.1, -0.2, 0.02])
    assert np.allclose(vr.project(vr.fit_camera(pairs), X), vr.project(P, X), atol=1e-6)


def test_nosnap_radius_makes_a_far_point_aim_at_nothing():
    row = {"gt": [["target", "t0", [81, 83], list(R)], ["target", "t1", [90, 185], list(L)]]}
    tt = sm.truth_targets(row)
    sm.NOSNAP_PX = 10
    try:
        assert sm.side_at([85, 88], tt) == "right" and sm.side_at([20, 241], tt) is None
    finally:
        sm.NOSNAP_PX = None


def test_primitive_library_matches_d1_on_recorded_episodes():
    """Phase 3: programs/prim (recipes over arbiter_kb/memmod/primitives.py) gives d1's NEXT at every decision."""
    import pytest
    from arbiter_kb.memmod.replay import load, make, next_of, replay
    root = Path(__file__).resolve().parents[1] / "../../data/_perceived_s1/pod_backup/mm/results_perceived/dump_direct"
    if not root.is_dir():
        pytest.skip("recorded dumps not present")
    for task, ep in [("SwingXtimes", 61), ("VideoRepick", 64), ("VideoUnmaskSwap", 67), ("StopCube", 60),
                     ("RouteStick", 60)]:
        dump = load(root / f"{task}_ep{ep}.pkl")
        a = [next_of(t) for t in replay(dump, make(task, programs="d1", belief="bsg"))]
        b = [next_of(t) for t in replay(dump, make(task, programs="prim", belief="bsg"))]
        assert a == b and any(x is not None for x in a), task
