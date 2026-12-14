"""Why does d1 pick the wrong cube in VideoRepick: wrong object bound at the demo grasp, or the right object lost later?

For each episode (dev 60-79, direct arm): replay d1 on the dump to get its demo-cube track (mem.cache["target"]); align
memory frames to perception-log rows by content (arch_review_idswitch.align); give every sighting of that track its
truth object (arch_review_idswitch.slot_truth). Then report:
  truth_at_grasp   the truth object of d1's track in the 30 frames before the demo lifts the demo cube (majority;
                   "unseen" if the track was not visible then, None if visible but its truth was ambiguous)
  truth_at_last    the truth object of d1's track at its last sighting with a known truth before decision 0
  d1_hits          the truth cube d1's first pick point lands on (nearest truth pixel, as sm_offline_vr.cube_at)
  slot_at_grasp    the HODOR slot on the demo cube at the grasp, and that slot's truth at its last known sighting
                   before decision 0 (HODOR identity instead of VisualTracks)
  slot_hits        the truth cube under that slot's last pixel before decision 0 (where HODOR's id would point)
  last_xy_rule     the cube nearest (3D xy) to where d1's track was last seen while on the demo cube: the "match a
                   reappearing object to its last known place" rule, evaluated on truth positions at decision 0
Truth is for scoring only. CPU only; no model, no simulator.

    PYTHONPATH=$PWD python scripts/arch_review_vr_diag.py > experiments/sm_offline/vr_diag.txt
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_review_idswitch as A  # noqa: E402
import sm_offline_vr as V  # noqa: E402
from arbiter_kb.memmod.replay import load, make, next_of, replay  # noqa: E402


def d1_target(dump) -> tuple:
    m = make("VideoRepick", programs="d1", belief="bsg")
    texts = replay(dump, m)
    return m.mem.cache.get("target", (None, 0.0, None)), [next_of(t) for t in texts]


def main() -> None:
    won = V.won_table("VideoRepick")
    tally = Counter()
    for ep in range(60, 80):
        dump = load(A.BACKUP / f"dump_direct_v2/VideoRepick_ep{ep}.pkl")
        (track, conf, pick_uv), nexts = d1_target(dump)
        frames, rows = A.load("VideoRepick", ep)
        idx = A.align(frames, rows)
        demo_cube = V.demo_cube({r["t"]: r for r in rows})
        # frame index of decision 0 (frames fed before the first command)
        nf, n = None, 0
        for it in dump["record"]:
            if it[0] == "feed":
                n += len(it[1])
            elif it[0] == "chose":
                nf = n
                break
        sight, slot_seen = [], {}
        for k, (f, r) in enumerate(zip(frames[:nf], idx[:nf])):
            if r is None:
                continue
            st = A.slot_truth(rows[r])
            for s, g in st.items():
                slot_seen.setdefault(s, []).append((k, g, f.is_video))
            o = f.objects.get(track) if track else None
            if o is not None and o.visible and o.uv is not None:
                px = (int(o.uv[1]), int(o.uv[0]))
                s = next((p[1] for p in rows[r]["per"] if tuple(p[2]) == px), None)
                sight.append((k, s, st.get(s), f.is_video, np.asarray(o.xyz, float)[:2]))
        # the demo lift: first aligned demo frame where the demo cube's truth z exceeds the lift height
        lift_k = next((k for k, (f, r) in enumerate(zip(frames[:nf], idx[:nf])) if r is not None and f.is_video and
                       any(g[1] == demo_cube and g[3][2] > V.LIFT_Z for g in rows[r]["gt"])), None)
        before = [x for x in sight if lift_k is not None and lift_k - 30 <= x[0] < lift_k]
        grasp = Counter(x[2] for x in before if x[2]).most_common(1)
        truth_at_grasp = grasp[0][0] if grasp else ("unseen" if not before else None)
        known = [x for x in sight if x[2]]
        truth_at_last = known[-1][2] if known else None
        # d1's first pick point -> truth cube, on the aligned row of decision 0
        row0 = rows[idx[nf - 1]] if idx[nf - 1] is not None else rows[min(nf - 1, len(rows) - 1)]
        p0 = nexts[0][1] if nexts and nexts[0] else None
        d1_hits = V.cube_at(p0, row0)
        # HODOR slot on the demo cube during the last demo frames where it is visible to a slot
        cand = Counter()
        for s, seq in slot_seen.items():
            for k, g, demo in seq:
                if demo and g == demo_cube:
                    cand[s] += 1
        slot = cand.most_common(1)[0][0] if cand else None
        sl = [g for k, g, _ in slot_seen.get(slot, []) if g] if slot else []
        slot_last = sl[-1] if sl else None
        # where HODOR's slot points at decision 0: its last pixel, through the same nearest-cube rule as d1's point
        slot_px = None
        for f, r in zip(frames[:nf], idx[:nf]):
            if r is not None:
                slot_px = next((p[2] for p in rows[r]["per"] if p[1] == slot), slot_px)
        slot_hits = V.cube_at(slot_px, row0) if slot_px else None
        # last-known-place rule: last xy where d1's track sat on the demo cube, nearest truth cube now
        on = [x for x in sight if x[2] == demo_cube]
        last_xy_rule = None
        if on:
            xy = on[-1][4]
            cubes = [(float(np.linalg.norm(np.asarray(g[3][:2]) - xy)), g[1]) for g in row0["gt"] if V.is_cube(g[0])]
            last_xy_rule = min(cubes)[1] if cubes else None
        w = "WON " if won.get(ep) else "LOST"
        cause = ("no_track" if track is None else
                 "right" if d1_hits == demo_cube else
                 "track_unseen_at_grasp" if truth_at_grasp == "unseen" else
                 "track_unknown_at_grasp" if truth_at_grasp is None else
                 "bound_wrong_at_grasp" if truth_at_grasp != demo_cube else
                 "lost_after_grasp" if truth_at_last != demo_cube else "track_right_point_wrong")
        runs = []
        for x in sight:
            key = (x[1], x[2], "demo" if x[3] else "exec")
            if runs and runs[-1][0] == key:
                runs[-1][2] = x[0]
            else:
                runs.append([key, x[0], x[0]])
        tally[(w, cause)] += 1
        print(f"{ep} {w} demo_cube {demo_cube} d1_track {track} (conf {conf}) truth_at_grasp {truth_at_grasp} "
              f"truth_at_last {truth_at_last} d1_hits {d1_hits} | slot_at_grasp {slot} -> {slot_last} | "
              f"last_xy_rule -> {last_xy_rule} | slot_hits {slot_hits} | lift_k {lift_k} nf {nf} | {cause}")
        if not won.get(ep):
            print("    d1 track runs (slot, truth, phase, from, to):",
                  "; ".join(f"{a[0]},{a[1]},{a[2]},{b}-{c}" for a, b, c in runs[-14:]))
    print("TALLY", json.dumps({f"{k[0]} {k[1]}": v for k, v in sorted(tally.items())}))


if __name__ == "__main__":
    main()
