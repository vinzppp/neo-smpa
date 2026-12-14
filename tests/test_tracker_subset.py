"""Plan section 9, item 3 (mode option tracker="subset"): more detections than tracks do not freeze the tracker; a
detection that stays unmatched becomes a track; several containers can carry one colour; many containers stay fast."""
import time
from types import SimpleNamespace

import numpy as np

from arbiter_kb.memmod import primitives as pr


def _mem(frames, cubes, cube_frames=None):
    """frames: list of [(oid, xy)] of containers; cubes: [(oid, colour, xy)] seen in the demo; cube_frames: per frame
    [(oid, xy)] of the cubes visible in it."""
    cube_frames = cube_frames or [[]] * len(frames)
    fr = [SimpleNamespace(obs=SimpleNamespace(objects={
        **{oid: SimpleNamespace(visible=True, xyz=[*xy, 0.02], uv=[1, 2], cls="container") for oid, xy in f},
        **{oid: SimpleNamespace(visible=True, xyz=[*xy, 0.02], uv=[1, 2], cls="cube") for oid, xy in cf}}))
          for f, cf in zip(frames, cube_frames)]
    inv = [{"id": oid, "color": col} for oid, col, _ in cubes]
    pos = {oid: np.array(xy) for oid, _, xy in cubes}
    return SimpleNamespace(cache={}, frames=lambda: fr, objects=lambda cls=None, **k: list(pos) if cls == "cube" else [],
                           inventory=lambda: inv, mean_xy=lambda oid, phase=None: pos.get(oid))


A, B, C = (0.0, 0.0), (0.0, 0.15), (0.0, 0.30)
CUBES = [(10, "red", A), (11, "green", B), (12, "green", C)]


def _run(frames, cubes=CUBES, cube_frames=None, **opt):
    with pr.options(**opt):
        return pr.track_by_position(_mem(frames, cubes, cube_frames), "container")


def test_a_false_detection_does_not_freeze_the_tracks():
    swap = [[(1, A), (2, (0.01 * k, 0.15)), (3, C)] for k in range(1, 16)]  # container 2 moves away
    ghost = [f + [(9, (0.3, 0.05 * (k % 2)))] for k, f in enumerate(swap)]  # a false detection, flickering
    start = [[(1, A), (2, B), (3, C)]]
    old = _run(start + ghost)
    new = _run(start + ghost, tracker="subset")
    assert np.allclose(old[1]["xy"], B)  # the old tracker skips every frame with more detections than tracks
    assert np.allclose(new[1]["xy"], (0.15, 0.15)) and len(new) == 3  # followed; the ghost never stays at one place


def test_two_containers_can_hide_one_colour():
    t = _run([[(1, A), (2, B), (3, C)]], tracker="subset")
    assert sorted(x["color"] or "" for x in t) == ["green", "green", "red"]
    assert sorted(x["color"] or "" for x in _run([[(1, A), (2, B), (3, C)]])) == ["", "green", "red"]


def test_a_late_container_becomes_a_track():
    f = [[(1, A), (2, B)]] + [[(1, A), (2, B), (3, C)]] * 4
    assert len(_run(f, tracker="subset")) == 3 and len(_run(f)) == 2


def test_ten_containers_stay_fast():
    xs = [(0.0, 0.1 * k) for k in range(10)]
    f = [[(k, xy) for k, xy in enumerate(xs)]] * 20
    t0 = time.time()
    assert len(_run(f, [], tracker="subset")) == 10
    assert (time.time() - t0) / 20 < 0.01



def test_a_hidden_track_is_not_pulled_onto_a_far_false_detection():
    """E20: red is hidden; one detection near green and a false one 0.54 m away: red stays where it was."""
    start = [[(1, A), (2, B)]]
    later = [[(2, (0.0, 0.16)), (9, (0.5, 0.2))]]
    t = _run(start + later, [(10, "red", A), (11, "green", B)], tracker="subset")
    red = next(x for x in t if x["color"] == "red")
    assert np.allclose(red["xy"], A)


def test_a_track_hidden_for_ten_frames_is_matched_again_20_cm_away():
    """The gate grows with the frames since the last match: 0.2 m is beyond one frame's SWAP_STEP_M."""
    start = [[(1, A), (2, C)]]
    hidden = [[(2, C)]] * 10
    back = [[(1, (0.2, 0.0)), (2, C)]]
    t = _run(start + hidden + back, [(10, "red", A), (11, "green", C)], tracker="subset")
    assert len(t) == 2 and np.allclose(next(x for x in t if x["color"] == "red")["xy"], (0.2, 0.0))


def test_a_long_hidden_track_is_not_pulled_onto_a_far_false_detection():
    """Review (a): hidden 5 or 10 frames, a false detection 0.54 m away: beyond SWAP_SPAN_M, red stays."""
    for n in (5, 10):
        start = [[(1, A), (2, B)]]
        hidden = [[(2, B)]] * n
        later = [[(2, B), (9, (0.5, 0.2))]]
        t = _run(start + hidden + later, [(10, "red", A), (11, "green", B)], tracker="subset")
        assert np.allclose(next(x for x in t if x["color"] == "red")["xy"], A), n


def test_a_container_seen_late_takes_the_colour_of_the_cube_it_covers():
    """new1: the third container is not in the first frame; it covers the blue cube later and gets blue."""
    D = (0.0, 0.45)
    slide = [(0.1 - 0.025 * k, 0.45) for k in range(5)]  # it moves onto the cube 2.5 cm per frame
    frames = [[(1, A), (2, B)]] * 4 + [[(1, A), (2, B), (3, xy)] for xy in [slide[0]] * 3 + slide[1:]] \
        + [[(1, A), (2, B), (3, D)]] * 5
    cubes_seen = [[(12, D)]] * 10 + [[]] * 6  # the blue cube is seen until the container stands on it
    t = _run(frames, [(10, "red", A), (11, "green", B), (12, "blue", D)], cubes_seen, tracker="subset")
    assert sorted(x["color"] or "" for x in t) == ["blue", "green", "red"]


def test_a_frame_without_containers_breaks_a_run_of_new_detections():
    """New tracks need NEW_TRACK_FRAMES frames in a row: a frame with no container detection at all breaks the run."""
    start = [[(1, A), (2, B)]]
    new = (0.3, 0.3)
    frames = start + [[(1, A), (2, B), (3, new)]] * 2 + [[]] + [[(1, A), (2, B), (3, new)]]
    assert len(_run(frames, [(10, "red", A), (11, "green", B)], tracker="subset")) == 2
    frames = start + [[(1, A), (2, B), (3, new)]] * 3
    assert len(_run(frames, [(10, "red", A), (11, "green", B)], tracker="subset")) == 3
