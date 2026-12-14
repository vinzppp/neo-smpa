import numpy as np

from arbiter_kb.common_memory import DeterministicMemory
from arbiter_kb.common_observation import Detection, VisualTracks, scene_digest
from arbiter_kb.params import Params


def d(label, cls, xyz, uv):
    return Detection(label, cls, np.array(xyz, float), np.array(uv, float))


def test_visual_tracks_use_geometry_not_source_identity():
    first = [d("container", "container", [0, 0, .03], [20, 50]),
             d("container", "container", [.2, 0, .03], [200, 50]),
             d("red cube", "cube", [0, 0, .02], [20, 50])]
    bank = VisualTracks([first])
    f0 = bank.step(first, [0, 0, .2], .08, True)
    second = [d("container", "container", [.19, 0, .03], [190, 50]),
              d("container", "container", [.01, 0, .03], [30, 50])]
    f1 = bank.step(second, [0, 0, .2], .08, True)
    assert f0.objects["bin_0"].uv[0] == 20
    assert f1.objects["bin_0"].uv[0] == 30
    assert not f1.objects["cube_red"].visible


def test_scene_digest_ignores_input_order():
    a = d("container", "container", [0, 0, 0], [10, 20])
    b = d("red cube", "cube", [1, 0, 0], [30, 40])
    assert scene_digest([[a, b]]) == scene_digest([[b, a]])


def test_goal_declared_hidden_cube_gets_anonymous_track():
    tracks = VisualTracks([[]], [("blue cube", "cube")])
    assert ("cube_blue", "cube", {"color": "blue"}) in tracks.objects()


def test_deterministic_memory_arms_share_frames():
    sample = [d("container", "container", [0, 0, .03], [20, 50]),
              d("red cube", "cube", [0, 0, .02], [20, 50])]
    bank = VisualTracks([sample])
    meta = bank.meta("VideoUnmaskSwap", 0, "val", "pick the red cube's container")
    frames = [bank.step(sample, [0, 0, .2], .08, True), bank.step(sample[:1], [0, 0, .2], .08, True)]
    for arm in ("soft", "arbiter"):
        memory = DeterministicMemory(arm, Params())
        memory.reset(meta)
        memory.feed(frames)
        assert "bin_0" in memory.text()
        assert memory.beliefs()[0]["cube"] == "cube_red"


def test_slot_ids_keep_a_reappearing_cube_on_its_slot():
    """A cube (slot cube_6) is hidden for a frame and comes back in the frame where a new clutter detection
    (slot cube_5, so it comes first, as records() orders by slot) appears. Greedy matching gives the cube's old name
    to the clutter and has no name left for the cube (core tracks do not grow); with slot_ids the cube keeps its
    slot name and the clutter gets its own (ai/notes/hodor_slot_ids.md)."""
    def s(xyz, uv, slot):
        return Detection("cube", "cube", np.array(xyz, float), np.array(uv, float), slot=slot)

    cube, other = s([0, 0, .02], [100, 100], "cube_6"), s([.3, 0, .02], [220, 100], "cube_7")
    back, clutter = s([.1, 0, .02], [150, 100], "cube_6"), s([.12, 0, .02], [105, 100], "cube_5")
    frames = [[cube, other], [other], [clutter, back, other]]
    for slot_ids, want in ((False, {"cube_0": 105, "cube_1": 220}), (True, {"cube_5": 105, "cube_6": 150, "cube_7": 220})):
        bank = VisualTracks([frames[0]], grow=True, slot_ids=slot_ids)
        out = [bank.step(f, [0, 0, .2], .08, False) for f in frames]
        if slot_ids:
            assert out[0].objects["cube_6"].visible and not out[1].objects["cube_6"].visible
        got = {n: o.uv[0] for n, o in out[2].objects.items() if o.visible}
        assert got == want, (slot_ids, got)


def test_slot_ids_name_targets_by_slot_and_drop_a_slot_class_detection_without_a_slot():
    """With slot_ids a target is named by its slot too; a cube detection without a slot gets no guessed name (it used
    to be matched greedily, here to the hidden slot cube_6)."""
    def d(cls, xyz, uv, slot):
        return Detection(cls, cls, np.array(xyz, float), np.array(uv, float), slot=slot)

    bank = VisualTracks([[d("cube", [0, 0, .02], [100, 100], "cube_6"), d("target", [.1, .2, 0], [50, 60], "target_3")]],
                        grow=True, slot_ids=True)
    f = bank.step([d("cube", [.3, 0, .02], [220, 100], None), d("target", [.1, .2, 0], [50, 60], "target_3")],
                  [0, 0, .2], .08, False)
    assert {n for n, o in f.objects.items() if o.visible} == {"target_3"} and "cube_6" in f.objects
