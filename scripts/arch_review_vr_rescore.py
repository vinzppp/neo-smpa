"""Rescore d1 on VideoRepick with other track ids: HODOR's slot ids, or VisualTracks with last-known reappearance.

The memory sees the same detections in every variant (the visible objects of each recorded frame); only the names
change, then d1 is replayed on the recorded history (memmod.replay) and every decision is scored as in
scripts/sm_offline_vr.py (pick -> the truth cube nearest its pixel; labels against the truth-free RepickMachine),
but on log rows aligned to the frames by content (arch_review_idswitch.align). Truth picks nothing.
  orig   the recorded names (sanity: must equal the stored d1 results)
  vt     VisualTracks' greedy matching rebuilt here (sanity: must reproduce the recorded names)
  last   as vt, but a track unseen in the previous frame costs its distance to its LAST sighting, not 1e9
  hodor  each detection is named by the HODOR slot at the same pixel (post-Relinker slot ids)
A replay is "given this history, what would d1 have said", not a closed loop: after the first decision that differs,
the recorded commands no longer follow the variant. So, as in sm_offline_vr: a lost episode is rescued if the
variant is right at every decision up to and including d1's first error; a won episode is harmed if the variant is
wrong at any decision before d1's first error (won episodes have none: all decisions). CPU only.

    PYTHONPATH=$PWD python scripts/arch_review_vr_rescore.py > experiments/sm_offline/vr_rescore.txt
"""
from __future__ import annotations

import copy
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_review_idswitch as A  # noqa: E402
import sm_offline_vr as V  # noqa: E402
from arbiter_kb.common_observation import STATIC_CLASSES  # noqa: E402
from arbiter_kb.memmod.replay import load, make, next_of, replay  # noqa: E402
from sm_offline import label, repeats  # noqa: E402


def _cost(prev, det_xyz, det_uv) -> float:  # common_observation._distance on plain arrays
    if prev is None:
        return 1e9
    return float(np.linalg.norm(prev[1] - det_uv) + 50 * np.linalg.norm(prev[0] - det_xyz))


def rematch(frames, meta, use_last: bool):
    """Rename the visible movable objects of every frame by VisualTracks' greedy rule (names from meta, per class);
    with use_last, an unseen track's cost uses its last sighting. Static classes keep their recorded names."""
    names = {}
    for n, cls, _ in meta.objects:
        names.setdefault(cls, []).append(n)
    prev, last, out = {}, {}, []
    for f in frames:
        objs = {n: o for n, o in f.objects.items() if o.cls in STATIC_CLASSES}
        vis_prev = {}
        for cls, ns in names.items():
            if cls in STATIC_CLASSES:
                continue
            dets = [o for o in f.objects.values() if o.cls == cls and o.visible and o.xyz is not None]
            ref = {n: prev.get(n) or (last.get(n) if use_last else None) for n in ns}
            pairs = sorted((_cost(ref[n], np.asarray(d.xyz, float), np.asarray(d.uv, float)), n, i)
                           for n in ns for i, d in enumerate(dets))
            got, used = {}, set()
            for _, n, i in pairs:
                if n not in got and i not in used:
                    got[n] = dets[i]; used.add(i)
            for n in ns:
                d = got.get(n)
                objs[n] = dataclasses.replace(d, id=n) if d is not None else A_hidden(n, cls)
                if d is not None:
                    vis_prev[n] = (np.asarray(d.xyz, float), np.asarray(d.uv, float))
                    last[n] = vis_prev[n]
        prev = vis_prev
        out.append(dataclasses.replace(f, objects=objs))
    return out


def A_hidden(name, cls):
    from arbiter_kb.types import ObjObs
    return ObjObs(name, cls, False, None, None, 0.0)


def by_slot(frames, rows, idx, meta):
    """Name every visible movable object by the HODOR slot at its pixel (aligned row); static classes unchanged."""
    from arbiter_kb.types import ObjObs
    attrs = {n: a for n, _, a in meta.objects}
    slot_cls, slot_attr, out = {}, {}, []
    renamed = []
    for f, r in zip(frames, idx):
        px = {tuple(p[2]): p[1] for p in rows[r]["per"]} if r is not None else {}
        objs = {n: o for n, o in f.objects.items() if o.cls in STATIC_CLASSES}
        for n, o in f.objects.items():
            if o.cls in STATIC_CLASSES or not o.visible or o.uv is None:
                continue
            s = px.get((int(o.uv[1]), int(o.uv[0])))
            if s is None:
                continue  # no slot at this pixel (alignment gap): dropped
            slot_cls.setdefault(s, o.cls)
            slot_attr.setdefault(s, attrs.get(n, {}))
            if s not in objs:
                objs[s] = dataclasses.replace(o, id=s)
        renamed.append((f, objs))
    for f, objs in renamed:
        for s, cls in slot_cls.items():
            objs.setdefault(s, ObjObs(s, cls, False, None, None, 0.0))
        out.append(dataclasses.replace(f, objects=objs))
    static = [(n, c, a) for n, c, a in meta.objects if c in STATIC_CLASSES]
    return out, dataclasses.replace(meta, objects=static + [(s, c, slot_attr[s]) for s, c in sorted(slot_cls.items())])


def with_frames(dump, new_frames, meta=None):
    d, k, rec = copy.copy(dump), 0, []
    for it in dump["record"]:
        if it[0] == "feed":
            rec.append(("feed", new_frames[k:k + len(it[1])])); k += len(it[1])
        else:
            rec.append(it)
    d["record"] = rec
    if meta is not None:
        d["meta"] = meta
    return d


def score(dump, frames, rows, idx, nexts):
    goal = dump["meta"].task_goal
    n, target = repeats(goal), V.demo_cube({r["t"]: r for r in rows})
    decisions, nf = [], 0
    for it in dump["record"]:
        if it[0] == "feed":
            nf += len(it[1])
        elif it[0] == "chose":
            decisions.append((nf, it[2]))
    ref, k, out = V.RepickMachine(n, True), 0, []
    for j, (nf, menu) in enumerate(decisions):
        while k < nf:
            ref.step(frames[k]); k += 1
        r = idx[nf - 1] if idx[nf - 1] is not None else min(nf - 1, len(rows) - 1)
        pick = label(menu, "pick")
        r_label = ref.choice(menu)[0]
        x = nexts[j]
        lab, pt = (x[0], x[1]) if x else (None, None)
        out.append(((lab, (V.cube_at(pt, rows[r]) == target) if lab == pick else None),
                    (r_label, True if r_label == pick else None)))
    return out


def main() -> None:
    won = V.won_table("VideoRepick")
    tally, res = {}, {}
    for ep in range(60, 80):
        dump = load(A.BACKUP / f"dump_direct_v2/VideoRepick_ep{ep}.pkl")
        frames, rows = A.load("VideoRepick", ep)
        idx = A.align(frames, rows)
        variants = {"orig": dump,
                    "vt": with_frames(dump, rematch(frames, dump["meta"], False)),
                    "last": with_frames(dump, rematch(frames, dump["meta"], True))}
        hf, hm = by_slot(frames, rows, idx, dump["meta"])
        variants["hodor"] = with_frames(dump, hf, hm)
        sc = {}
        for name, d in variants.items():
            nexts = [next_of(t) for t in replay(d, make("VideoRepick", programs="d1", belief="bsg"))]
            sc[name] = score(dump, frames, rows, idx, nexts)
        first = next((j for j, (a, b) in enumerate(sc["orig"]) if a != b), None)
        line = {}
        for name, s in sc.items():
            upto = s if first is None else s[:first + 1]
            ok = all(a == b for a, b in upto)
            line[name] = ("right" if ok else "wrong") if first is not None else ("harmless" if ok else "HARMED")
            tally.setdefault(name, {}).setdefault(("WON " if won.get(ep) else "LOST") + " " + line[name], []).append(ep)
        same_vt = sum(a == b for a, b in zip(sc["vt"], sc["orig"])), len(sc["orig"])
        res[ep] = {"won": won.get(ep), "first_d1_error": first, **line}
        print(f"{ep} {'WON ' if won.get(ep) else 'LOST'} first_d1_error {first} | " +
              " ".join(f"{k}:{v}" for k, v in line.items()) + f" | vt decisions equal to orig {same_vt}")
    print("TALLY")
    for name, t in tally.items():
        print(" ", name, json.dumps(t))
    (A.ROOT / "experiments/sm_offline/vr_rescore.json").write_text(json.dumps({"episodes": res, "tally": tally},
                                                                               indent=1, default=str))


if __name__ == "__main__":
    main()
