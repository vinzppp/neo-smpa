"""Replay d1 on recorded perceived episodes through the REAL stream code (stress/common_scene.SceneStream ->
arbiter_kb.common_observation.VisualTracks), with bridge memi_named (switch off) and memi_slots (HODOR slot ids).
Plan and checks: ai/notes/hodor_slot_ids.md. CPU only; no model, no simulator.

Rows fed to SceneStream are rebuilt from the dump and the perception log: each dumped frame gets the log row aligned
to it by content (arch_review_idswitch.align); its perceived records come from that row's `per`, with xyz taken
from the recorded frame at the same pixel (full precision; the log rounds to 4 decimals); arm and demo flag from the
frame. The first "feed" of the dump is the reset rows (stress/common_episode._reset), the later feeds are execution.

MEMI is only in the RoboMME image. Outside it, MEMI's name -> label lookup is replaced by a stand-in that follows
stress/perceived_capture.slot_names (perceived records have only those names). Check a (memi_named rebuild equals
the recorded memory on every frame) is what shows the stand-in is faithful on these episodes.

    PYTHONPATH=$PWD python scripts/hodor_slot_replay.py > experiments/sm_offline/hodor_slot_replay.txt
"""
from __future__ import annotations

import dataclasses
import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stress")]


def _memi_stand_in() -> None:
    def classify(name: str, task: str):
        if name.startswith("container_"):
            return "container"
        if name.startswith("target_"):
            return "target"
        if name.endswith("_button_cap"):
            return "button"
        m = re.fullmatch(r"cube_(?:([a-z]+)_)?\d+", name)
        if m:
            return f"{m.group(1)} cube" if m.group(1) else "cube"
        return None

    scene = types.SimpleNamespace(classify_object_type=classify, HIGHLIGHTS=set(), REDUCE_TO_FRONT=set(),
                                  _covers=None, _actor_index=None)
    segments = types.SimpleNamespace(_RENAMED={})
    for name, mod in (("memi", None), ("memi.plan", None), ("memi.plan.rollout", None),
                      ("memi.plan.rollout.scene", scene), ("memi.plan.rollout.segments", segments)):
        sys.modules[name] = mod if mod is not None else types.ModuleType(name)


STAND_IN = importlib.util.find_spec("memi") is None
if STAND_IN:
    _memi_stand_in()

import arch_review_idswitch as A  # noqa: E402
import arch_review_vr_rescore as R  # noqa: E402
import sm_offline as S  # noqa: E402
from arbiter_kb.memmod.replay import load, make, next_of, replay  # noqa: E402
from common_scene import SceneStream  # noqa: E402


def _cands(f, rows, j):
    """Rows in the window after j, best content match first (A.align's order), with their extra-record count."""
    vis = set(A.visible_tracks(f).values())
    out = []
    for k in range(j, min(len(rows), j + A.WINDOW)):
        per = {tuple(p[2]) for p in rows[k]["per"]}
        if vis and len(vis & per) >= A.MIN_FRAC * len(vis):
            out.append((-len(vis & per), len(per - vis), k))
    return [(k, extra) for _, extra, k in sorted(out, key=lambda c: (c[0], c[2]))]


def align(task, dump, frames, rows, tries: int = 12):
    """The log row fed for each dumped frame. Reset frames: every record of a reset row becomes a visible track, so
    the row's pixels equal the frame's visible pixels; the first such row is taken. Execution frames: the first of
    the best content matches (A.align's order, at most `tries`) whose step through the real memi_named stream
    reproduces the recorded frame; else A.align's choice. Frames with no visible track get no row. Check a then shows
    that some row sequence makes the real stream code reproduce the recorded memory; it cannot show it was the fed one."""
    import copy
    n0, idx, j = len(dump["record"][0][1]), [], 0
    for f in frames[:n0]:
        c = [k for k, extra in _cands(f, rows, j) if extra == 0 and not any(
            len(set(A.visible_tracks(f).values()) & {tuple(p[2])}) == 0 for p in rows[k]["per"])]
        idx.append(c[0] if c else None)
        j = idx[-1] + 1 if idx[-1] is not None else j
    pre = stream_rows(frames[:n0], rows, idx)
    meta = dump["meta"]
    st = SceneStream(task, pre, meta.task_goal, meta.episode, meta.split, "memi_named")
    st.feed(pre)
    for f in frames[n0:]:
        cands = [k for k, _ in _cands(f, rows, j)][:tries] or [None]
        pick = None
        for k in cands:
            trial = copy.deepcopy(st)
            if view(trial.feed(stream_rows([f], rows, [k]))[0]) == view(f):
                pick = k
                break
        k = pick if pick is not None else cands[0]
        st.feed(stream_rows([f], rows, [k]))
        idx.append(k)
        j = k + 1 if k is not None else j
    return idx


def stream_rows(frames, rows, idx):
    out = []
    for f, r in zip(frames, idx):
        at = {}
        for o in f.objects.values():
            if o.visible and o.uv is not None:
                at.setdefault((int(o.uv[1]), int(o.uv[0])), []).append(o.xyz)
        recs = []
        for label, name, yx, p in (rows[r]["per"] if r is not None else []):
            xyz = min(at.get(tuple(yx), [p]), key=lambda x: float(np.linalg.norm(np.asarray(x) - np.asarray(p))))
            recs.append({"actor_name": name, "visible_centroid_yx": list(yx), "object_type": label, "perceived": True,
                         "actor_pose": {"xyz": [float(v) for v in xyz]}})
        out.append({"visible_object_records": recs, "is_video_demo": bool(f.is_video),
                    "arm": {"xyz": [float(v) for v in f.ee_xyz], "opening": float(f.gripper_width)}})
    return out


def rebuild(task, dump, srows, bridge):
    meta = dump["meta"]
    sizes = [len(it[1]) for it in dump["record"] if it[0] == "feed"]
    st = SceneStream(task, srows[:sizes[0]], meta.task_goal, meta.episode, meta.split, bridge)
    out, k = [], 0
    for n in sizes:
        out += st.feed(srows[k:k + n]); k += n
    return out, st


def view(f):
    return {n: (o.cls, o.visible, None if o.uv is None else tuple(o.uv), None if o.xyz is None else tuple(o.xyz))
            for n, o in f.objects.items()}


def decisions_of(dump):
    nf, out = 0, []
    for it in dump["record"]:
        if it[0] == "feed":
            nf += len(it[1])
        elif it[0] == "chose":
            out.append((nf, it[2]))
    return out


def swing_score(dump, frames, srow_by_t, nexts):
    """sm_offline's rule: each decision as (label, true side of the point), against its truth SwingMachine."""
    n = S.repeats(dump["meta"].task_goal)
    ref = S.SwingMachine(n)
    ref.targets = S.truth_targets(srow_by_t[frames[0].t])
    k, out = 0, []
    for j, (nf, menu) in enumerate(decisions_of(dump)):
        while k < nf:
            ref.step(frames[k]); k += 1
        move = S.label(menu, "top", "target")
        r_label, r_point = ref.choice(menu)
        lab, pt = nexts[j] if nexts[j] else (None, None)
        key = lambda a, p: (a, S.side_at(p, ref.targets) if a == move else None)  # noqa: E731
        out.append((key(lab, pt), key(r_label, r_point)))
    return out


def episode(task, ep, won):
    dump = load(A.BACKUP / f"dump_direct_v2/{task}_ep{ep}.pkl")
    frames, rows = A.load(task, ep)
    idx = align(task, dump, frames, rows)
    srows = stream_rows(frames, rows, idx)
    named, st_named = rebuild(task, dump, srows, "memi_named")
    slots, st = rebuild(task, dump, srows, "memi_slots")
    meta_same = st_named.meta.objects == dump["meta"].objects
    groups = {}
    for (label, cls), names in st.tracks.by_group.items():
        for n in names:
            groups.setdefault(n, set()).add(cls)
    two_class = sorted(n for n, c in groups.items() if len(c) > 1)
    in_meta = {o[0] for o in st.meta.objects}
    late = sorted({n for f in slots for n, o in f.objects.items()
                   if o.visible and o.cls in ("cube", "container") and n not in in_meta})
    diff = [k for k, (a, b) in enumerate(zip(frames, named)) if view(a) != view(b)]
    same = min(len(frames), len(named)) - len(diff)
    last_decision = decisions_of(dump)[-1][0] if decisions_of(dump) else 0
    variants = {"orig": dump, "named": R.with_frames(dump, named),
                "slots": R.with_frames(dump, slots, st.meta)}
    sc = {}
    for name, d in variants.items():
        nexts = [next_of(t) for t in replay(d, make(task, programs="d1", belief="bsg"))]
        if task == "VideoRepick":
            sc[name] = R.score(dump, frames, rows, idx, nexts)
        else:
            sc[name] = swing_score(dump, frames, {r["t"]: r for r in rows}, nexts)
    first = next((j for j, (a, b) in enumerate(sc["orig"]) if a != b), None)
    line = {}
    for name, s in sc.items():
        upto = s if first is None else s[:first + 1]
        ok = all(a == b for a, b in upto)
        line[name] = ("right" if ok else "wrong") if first is not None else ("harmless" if ok else "HARMED")
    return {"ep": ep, "won": won.get(ep), "frames": len(frames), "aligned": sum(i is not None for i in idx),
            "named_frames_equal": same, "differing_frames": diff, "frames_before_last_decision": last_decision, "meta_equal": meta_same, "first_d1_error": first, **line,
            "slot_two_classes": two_class, "slots_after_reset": late,
            "named_decisions_equal_orig": sc["named"] == sc["orig"]}


def main() -> None:
    print(f"MEMI stand-in: {STAND_IN}")
    for task in ("VideoRepick", "SwingXtimes"):
        won, tally = S.won_table(task), {}
        for ep in range(60, 80):
            r = episode(task, ep, won)
            key = ("WON " if r["won"] else "LOST") + " " + r["slots"]
            tally.setdefault(key, []).append(ep)
            print(task, " ".join(f"{k}={v}" for k, v in r.items()), flush=True)
        print("TALLY", task, {k: v for k, v in sorted(tally.items())}, flush=True)


if __name__ == "__main__":
    main()
