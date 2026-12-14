"""stress/perceived_capture.py (MEMMOD_PERCEPTION=hodor) and the clause-removed Luna mode (mop_policy mode "r")."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stress"))

import perceived_capture as pc  # noqa: E402
from arbiter_kb.sg_compat import F_HIDDEN, F_U, F_V, F_X, F_Z  # noqa: E402

GOALS = {
    "StopCube": "press the button to stop the cube just as it reaches the target for the second time",
    "VideoUnmaskSwap": "watch the video carefully, then pick up the container hiding the red cube",
    "RouteStick": "watch the video carefully, then use the stick attached to the robot to navigate around the sticks "
                  "on the table, following the same path",
}


def test_vocabulary_is_instruction_only_plus_named_button():
    stop, _ = pc.vocabulary(GOALS["StopCube"])
    assert stop == ["target."] * 5 + ["cube."] * 4 + ["button."]
    swap, _ = pc.vocabulary(GOALS["VideoUnmaskSwap"])
    assert swap == ["container."] * 5 + ["red cube."] + ["cube."] * 4  # no button named, none added
    route, _ = pc.vocabulary(GOALS["RouteStick"])
    assert "stick." not in route and "button." not in route


def test_slot_names_give_memi_labels():
    names = pc.slot_names(["container.", "target.", "red cube.", "cube.", "button."])
    assert names == [("container_0", "container"), ("target_1", "target"), ("cube_red_2", "red cube"),
                     ("cube_3", "cube"), ("s4_button_cap", "button")]
    with pytest.raises(ValueError):
        pc.slot_names(["stick."])


def test_names_classify_as_memi_does():
    scene = pytest.importorskip("memi.plan.rollout.scene")  # MEMI is installed on the pod only
    for task, goal in GOALS.items():
        classes, _ = pc.vocabulary(goal)
        for name, label in pc.slot_names(classes):
            assert scene.classify_object_type(name, task) == label


def test_records_keep_visible_placed_slots_only():
    names = pc.slot_names(["container.", "red cube.", "cube."])
    row = np.full((3, 8), np.nan, np.float32)
    row[:, F_HIDDEN] = 0
    row[0, F_X:F_Z + 1], row[0, F_U:F_V + 1] = (0.1, 0.2, 0.05), (120.4, 99.6)  # u = column, v = row
    row[1, F_X:F_Z + 1], row[1, F_U:F_V + 1] = (0.0, 0.0, 0.02), (300.0, -4.0)  # projects off the image: clipped
    box = np.zeros((3, 4), np.float32)
    out = pc.records(row, box, np.array([True, True, True]), names)  # slot 2 has no depth points: left out
    assert [r["actor_name"] for r in out] == ["container_0", "cube_red_1"]
    assert out[0]["visible_centroid_yx"] == [100, 120] and out[0]["actor_pose"]["xyz"] == pytest.approx([.1, .2, .05])
    assert out[1]["visible_centroid_yx"] == [0, 255]
    assert pc.records(row, box, np.array([False, True, True]), names)[0]["actor_name"] == "cube_red_1"


def test_gt_hash_reads_simulator_records_only():
    a = [{"gt_object_records": [{"actor_name": "bin_0", "visible_centroid_yx": [1, 2]}],
          "visible_object_records": [{"actor_name": "container_0"}]}]
    b = [{**a[0], "visible_object_records": []}]
    assert pc.gt_hash(a) == pc.gt_hash(b)
    c = [{"gt_object_records": [{"actor_name": "bin_0", "visible_centroid_yx": [1, 3]}]}]
    assert pc.gt_hash(a) != pc.gt_hash(c)


def test_mode_flag(monkeypatch):
    monkeypatch.delenv("MEMMOD_PERCEPTION", raising=False)
    assert not pc.enabled()
    monkeypatch.setenv("MEMMOD_PERCEPTION", "hodor")
    assert pc.enabled()
    monkeypatch.setenv("MEMMOD_PERCEPTION", "oracle")
    with pytest.raises(SystemExit):
        pc.enabled()


def test_clause_removed_note():
    import mop_policy as mp

    clause = "the latest steps\nremain authoritative for what is visible now"
    assert clause in mp.MEMORY_NOTE and clause not in mp.MEM3_NOCLAUSE_NOTE
    assert "NEXT" not in mp.MEM3_NOCLAUSE_NOTE  # removed, not replaced by an instruction to follow NEXT
    assert mp.MEM3_NOCLAUSE_NOTE == mp.MEMORY_NOTE.replace(
        "episode history; the latest steps\nremain authoritative for what is visible now.", "episode history.")
    assert mp.mem3_mode("mem3rxd1_m") == "r" and mp.mem3_config("mem3rxd1_m") == ("d1", "bsg")
    assert not mp.mem3_direct("mem3rxd1_m")
    assert mp.MEMORY_NOTES["mem3r"] is mp.MEM3_NOCLAUSE_NOTE


def test_vocab_v2_phrases(monkeypatch):
    monkeypatch.setenv("MEMMOD_VOCAB", "v2")
    stop, _ = pc.vocabulary(GOALS["StopCube"])
    assert stop == ["round target."] * 5 + ["button on a white base."] + ["cube."] * 4
    assert pc.slot_names(stop)[0] == ("target_0", "target") and pc.slot_names(stop)[5] == ("s5_button_cap", "button")
    swap, _ = pc.vocabulary(GOALS["VideoUnmaskSwap"])
    assert swap == ["container."] * 5 + ["red cube."] + ["cube."] * 4  # v2 changes only target and button
    monkeypatch.setenv("MEMMOD_VOCAB", "v3")
    with pytest.raises(SystemExit):
        pc.vocabulary(GOALS["StopCube"])
