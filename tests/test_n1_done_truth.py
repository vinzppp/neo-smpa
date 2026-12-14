"""scripts/n1_done_truth.py's truth reader (ai/notes/n1_done_truth.md §1): the truth row of an execution frame is
shifted by D = demo rows - demo frames, a demo frame's is not; K1 truth needs a lift above the object's start height
and the hand within 0.03 m in xy; K3 truth needs the role's target within 0.1 m and nearer than the other."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import n1_done_truth as N  # noqa: E402


def _rows(n_demo, n_exec, cube_z):
    """n_demo demo rows, then n_exec execution rows; cube_z(k) = the cube's z in execution row k."""
    rows = [{"t": t, "demo": True, "gt": [["red cube", "c", [0, 0], [0.0, 0.0, 0.02]]]} for t in range(n_demo)]
    rows += [{"t": n_demo + k, "demo": False, "gt": [["red cube", "c", [0, 0], [0.0, 0.0, cube_z(k)]]]}
             for k in range(n_exec)]
    return rows


def test_execution_frames_read_the_row_shifted_by_the_missing_demo_rows():
    # 2 demo frames dumped, 5 demo rows logged: D = 3 (the last demo frame reads row t + D). The cube is lifted from
    # execution row 2 on.
    rows = _rows(5, 4, lambda k: 0.02 if k < 2 else 0.1)
    frames = [NS(t=0, is_video=True), NS(t=1, is_video=True), NS(t=2, is_video=False), NS(t=3, is_video=False),
              NS(t=4, is_video=False)]
    tr = N.Truth("VideoUnmaskSwap", frames, rows)
    assert tr.D == 3
    assert tr.row(0)["t"] == 0 and tr.row(1)["t"] == 4 and tr.row(2)["t"] == 5  # earlier demo, last demo, execution
    assert tr.z0["c"] == 0.02
    assert tr.held(2, [0.0, 0.0, 0.02])[0] is False  # row 5: execution row 0, on the table
    assert tr.held(4, [0.0, 0.0, 0.1])[0] is True    # row 7: execution row 2, lifted, hand above it
    assert tr.held(4, [0.05, 0.0, 0.1])[0] is False  # lifted, but the hand 0.05 m away in xy


def test_k3_truth_needs_the_roles_target_within_the_radius_and_nearest():
    tr = NS(targets={"right": ([0.0, -0.15], [0, 0]), "left": ([0.0, 0.15], [0, 0])})
    assert N.Truth.arrived(tr, "right", [0.0, -0.12, 0.2])
    assert not N.Truth.arrived(tr, "right", [0.0, 0.14, 0.2])   # at the other target
    assert not N.Truth.arrived(tr, "left", [0.0, 0.0, 0.2])     # between: 0.15 m from both


# ---- sm_offline_vr.row_offset / frame_rows: the truth row of a dumped frame, shared by the scoring scripts ----
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import sm_offline as so  # noqa: E402
import sm_offline_vr as vr  # noqa: E402
from arbiter_kb.memmod import anchors  # noqa: E402


def _log(n_demo, n_exec):
    return {t: {"t": t, "demo": t < n_demo, "gt": []} for t in range(n_demo + n_exec)}


def test_frame_rows_shift_the_last_demo_frame_and_execution_frames():
    rows = _log(6, 3)  # 6 demo rows logged, 3 demo frames dumped: D = 3, missing rows before the last demo frame
    frames = [NS(t=0, is_video=True), NS(t=1, is_video=True), NS(t=2, is_video=True), NS(t=3, is_video=False),
              NS(t=4, is_video=False)]
    assert vr.row_offset(rows, frames) == 3
    R = vr.frame_rows(rows, frames)
    assert [R[t]["t"] for t in range(5)] == [0, 1, 5, 6, 7]  # earlier demo frames: row t; last demo frame: t + D
    assert R[2]["demo"] and not R[3]["demo"]
    assert vr.row_offset(_log(3, 2), frames) == 0             # nothing missing: D = 0, every frame reads row t
    assert [r["t"] for r in vr.frame_rows(_log(3, 2), frames).values()] == [0, 1, 2, 3, 4]


def test_frame_rows_refuses_a_row_of_the_other_phase():
    def log(flags):
        return {t: {"t": t, "demo": d, "gt": []} for t, d in enumerate(flags)}
    with pytest.raises(AssertionError):  # the last demo frame's row t + D is an execution row
        vr.frame_rows(log([True, True, False, True, False]), [NS(t=0, is_video=True), NS(t=1, is_video=False)])
    with pytest.raises(AssertionError):  # an execution frame's row t + D is a demo row
        vr.frame_rows(log([True, False, True, True]),
                      [NS(t=0, is_video=True), NS(t=1, is_video=True), NS(t=2, is_video=False)])


def _recorded(task, ep):
    try:
        return vr.load(ep) if task == "VideoRepick" else so.load(task, ep)
    except FileNotFoundError:
        pytest.skip("recorded dumps not present")


def test_recorded_offsets_swing_0_repick_36():
    _, frames, _, rows = _recorded("VideoRepick", 63)
    _, sframes, _, srows = _recorded("SwingXtimes", 63)
    assert vr.row_offset(rows, frames) == 36
    assert vr.row_offset(srows, sframes) == 0
    assert len(vr.frame_rows(rows, frames)) == len(frames)  # every frame gets a row of its own phase


def test_recorded_held_cube_is_at_the_hand():
    """Physical check: gripper closed and hand lifted (z > 0.05 m) on an execution frame -> the truth row read for it
    has a cube (or bin) within 0.02 m of the hand."""
    _, frames, _, rows = _recorded("VideoRepick", 63)
    R = vr.frame_rows(rows, frames)
    n = 0
    for f in frames:
        if f.is_video or not anchors.GRIP_CLOSED[0] < f.gripper_width < anchors.GRIP_CLOSED[1] or f.ee_xyz[2] <= 0.05:
            continue
        ee = np.asarray(f.ee_xyz, float)
        assert min(np.linalg.norm(np.asarray(g[3], float) - ee) for g in R[int(f.t)]["gt"] if vr.is_cube(g[0])) < 0.02
        n += 1
    assert n > 0
