"""Where do memory-track identity switches come from: HODOR's slot, or VisualTracks' re-association?

For each recorded episode (direct arm, dump_direct_v2 + perception log): align every memory frame to its perception-log
row by content (the dump can skip log rows, so rows[f.t] is wrong), map each visible memory track to the HODOR slot
at the same pixel (exact), and each slot to the simulator truth object (log `gt`, nearest in 3D within GT_M). Truth is
used for scoring only. A track "switches" when two consecutive sightings sit on different truth objects. Cause:
  hodor      the track kept its slot and the slot itself moved to another truth object;
  vt_reappear the track changed slot after >= 1 frame unseen (reappearance, all unseen tracks cost 1e9: name order);
  vt_steal   the track changed slot while it was visible the frame before (nearest detection, no gate).
CPU only; no model, no simulator.

    PYTHONPATH=$PWD python scripts/arch_review_idswitch.py > experiments/sm_offline/idswitch_decomp.txt
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BACKUP = ROOT / "../../data/_perceived_s1/pod_backup/mm/results_perceived"
SUMMARY = ROOT / "../../data/_perceived_s1/summary_all.json"
GT_M = 0.04      # a slot is on a truth object if their 3D centres are this close
MARGIN = 0.02    # ... and every other truth object is at least this much farther
WINDOW = 120     # rows searched after the previous aligned row
MIN_FRAC = 0.8   # a frame is aligned if this share of its visible tracks sits on a slot pixel


def truth_name(n: str) -> str:
    return "button" if "button" in n else n


def load(task: str, ep: int):
    d = pickle.load(open(BACKUP / f"dump_direct_v2/{task}_ep{ep}.pkl", "rb"))
    frames = [f for it in d["record"] if it[0] == "feed" for f in it[1]]
    rows = json.loads(gzip.open(BACKUP / f"perception/log/{task}_ep{ep}_mem3dxd1_m.json.gz").read())["rows"]
    return frames, rows


def visible_tracks(f) -> dict:
    return {k: (int(o.uv[1]), int(o.uv[0])) for k, o in f.objects.items() if o.visible and o.uv is not None}


def align(frames, rows) -> list[int | None]:
    """Row index per frame: the earliest row in the window with the most exact pixel matches (monotone)."""
    out, j = [], 0
    for f in frames:
        vis = set(visible_tracks(f).values())
        if not vis:
            out.append(None)
            continue
        best, bs = None, -1
        for k in range(j, min(len(rows), j + WINDOW)):
            s = len(vis & {tuple(p[2]) for p in rows[k]["per"]})
            if s > bs:
                best, bs = k, s
            if s == len(vis):
                break
        if best is not None and bs >= MIN_FRAC * len(vis):
            out.append(best)
            j = best + 1
        else:
            out.append(None)
    return out


def slot_truth(row) -> dict:
    """Slot -> the simulator object at its 3D centre: the nearest one within GT_M, if the next nearest other object
    is at least MARGIN farther (else None, ambiguous). Any class: HODOR's slot classes do not follow the simulator's
    (a 'container' slot can sit on the button). Highlight disks are not objects."""
    gt = [(truth_name(g[1]), np.asarray(g[3][:3], float)) for g in row["gt"]
          if len(g[3]) >= 3 and "highlight" not in g[0].lower()]
    out = {}
    for p in row["per"]:
        if len(p[3]) < 3 or not gt:
            out[p[1]] = None
            continue
        d = sorted((float(np.linalg.norm(np.asarray(p[3][:3]) - xyz)), n) for n, xyz in gt)
        d = [d[0]] + [x for x in d[1:] if x[1] != d[0][1]]
        ok = d[0][0] < GT_M and (len(d) == 1 or d[1][0] - d[0][0] >= MARGIN)
        out[p[1]] = d[0][1] if ok else None
    return out


def episode(task: str, ep: int) -> dict:
    frames, rows = load(task, ep)
    idx = align(frames, rows)
    sight = {}            # track -> list of (frame k, slot, truth, phase)
    slot_seq = {}         # slot -> list of (row, truth)
    used_rows, cover = set(), Counter()
    for k, (f, r) in enumerate(zip(frames, idx)):
        if r is None:
            continue
        row = rows[r]
        st = slot_truth(row)
        if r not in used_rows:
            used_rows.add(r)
            for s, g in st.items():
                slot_seq.setdefault(s, []).append((r, g))
        by_px = {tuple(p[2]): p[1] for p in row["per"]}
        for name, px in visible_tracks(f).items():
            s = by_px.get(px)
            if s is not None:
                sight.setdefault(name, []).append((k, s, st.get(s), "demo" if f.is_video else "exec"))
                cover[st.get(s) is not None] += 1
    c = Counter()
    events = []
    for name, seq in sight.items():
        known = None  # index in seq of the last sighting with a known truth object
        for n, (k2, s2, g2, ph) in enumerate(seq):
            if g2 is None:
                continue
            if known is not None and seq[known][2] != g2:
                k1, s1, g1, _ = seq[known]
                # the first sighting after the known one where the track sits on another slot
                ch = next((m for m in range(known + 1, n + 1) if seq[m][1] != seq[m - 1][1]), None)
                if ch is None:
                    cause = "hodor"  # same slot throughout: the slot moved to another object
                else:
                    cause = "vt_reappear" if seq[ch][0] - seq[ch - 1][0] > 1 else "vt_steal"
                c[cause] += 1
                c[f"{cause}_{ph}"] += 1
                events.append((name, k2, ph, cause, s1, s2, g1, g2))
            known = n
    slot_sw = Counter()
    for s, seq in slot_seq.items():
        for (_, g1), (_, g2) in zip(seq, seq[1:]):
            if g1 is not None and g2 is not None and g1 != g2:
                slot_sw[s] += 1
    aligned = sum(r is not None for r in idx)
    with_vis = sum(bool(visible_tracks(f)) for f in frames)
    # the slotmap.py way: slot -> track by rows[f.t] (same-index), switches counted per slot
    sm, last = 0, {}
    for f in frames:
        if f.t >= len(rows):
            continue
        tr = {px: n for n, px in visible_tracks(f).items()}
        for p in rows[f.t]["per"]:
            n = next((tr[q] for q in tr if abs(q[0] - p[2][0]) + abs(q[1] - p[2][1]) <= 2), None)
            if n is not None:
                if p[1] in last and last[p[1]] != n:
                    sm += 1
                last[p[1]] = n
    # the same count with content alignment
    sa, last = 0, {}
    for f, r in zip(frames, idx):
        if r is None:
            continue
        tr = {px: n for n, px in visible_tracks(f).items()}
        for p in rows[r]["per"]:
            n = tr.get(tuple(p[2]))
            if n is not None:
                if p[1] in last and last[p[1]] != n:
                    sa += 1
                last[p[1]] = n
    return {"task": task, "ep": ep, "frames": len(frames), "rows": len(rows), "aligned": aligned,
            "frames_with_tracks": with_vis, "same_index_frac": float(np.mean([r == f.t for f, r in zip(frames, idx)
                                                                                if r is not None] or [0])),
            "slotmap_count_same_index": sm, "slotmap_count_aligned": sa, "counts": dict(c),
            "slot_truth_switches": sum(slot_sw.values()), "events": events,
            "coverage": cover[True] / max(1, cover[True] + cover[False])}


def main() -> None:
    won = {(s["task"], s["episode"]): s["success"] for s in json.load(open(SUMMARY))["pd_direct_v2"]}
    tot = Counter()
    for task in ("VideoRepick", "SwingXtimes"):
        for ep in range(60, 80):
            try:
                e = episode(task, ep)
            except FileNotFoundError as ex:
                print(task, ep, "missing", ex)
                continue
            c = e["counts"]
            w = "WON " if won.get((task, ep)) else "LOST"
            print(f"{task} {ep} {w} frames {e['frames']} rows {e['rows']} aligned {e['aligned']}/"
                  f"{e['frames_with_tracks']} same-index {e['same_index_frac']:.2f} | slot->track changes "
                  f"slotmap-way {e['slotmap_count_same_index']} aligned {e['slotmap_count_aligned']} | track truth "
                  f"switches: hodor {c.get('hodor', 0)} vt_reappear {c.get('vt_reappear', 0)} vt_steal "
                  f"{c.get('vt_steal', 0)} (exec: {c.get('hodor_exec', 0)}/{c.get('vt_reappear_exec', 0)}/"
                  f"{c.get('vt_steal_exec', 0)}) | slot truth switches {e['slot_truth_switches']} | truth coverage "
                  f"{e['coverage']:.2f}")
            for ev in e["events"]:
                print("    ", ev)
            for k in ("hodor", "vt_reappear", "vt_steal", "hodor_exec", "vt_reappear_exec", "vt_steal_exec"):
                tot[(task, w, k)] += c.get(k, 0)
            tot[(task, w, "slot_truth")] += e["slot_truth_switches"]
            tot[(task, w, "episodes")] += 1
    print("\nTOTALS")
    for k in sorted(tot):
        print(k, tot[k])


if __name__ == "__main__":
    main()
