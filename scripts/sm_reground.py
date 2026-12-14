"""Card 11 (ai/notes/sm_ideas.md): realistic snapping ("re-grounding") instead of the planner's snap to the truth.

A point decision is re-grounded to the single current detection of the task's class within R metres (xy) of the
policy's 3D estimate; 0 or >1 candidates is an event. Scored against the truth (RULES.md, re-grounding section).

    PYTHONPATH=$PWD python scripts/sm_reground.py [--radii 0.02,0.03,0.05,0.08,0.12]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm_offline as so  # noqa: E402
import sm_offline_vr as vr  # noqa: E402

MATCH_PX, BACK_FRAMES, LIFT_FRAMES, LIFT_FLAG_PX = 10.0, 10, 30, 3.0
V2, FALLBACK = False, False  # card 11b: z gate + per-object recency; arm B: own pixel when 0 candidates (no snap)
CLS = {"SwingXtimes": "target", "VideoRepick": "cube"}


def px(uv) -> np.ndarray:
    return np.array([uv[1], uv[0]], float)  # detection uv (col, row) -> [y, x]


def current_dets(frames, k: int, cls: str):
    """Visible detections of the class at frame k-1, or the most recent of the last BACK_FRAMES frames with any.
    Card 11b (V2): each track's most recent sighting in the last BACK_FRAMES frames, at most 0.05 m above the support
    plane (card 9; no gate before the first grasp)."""
    if V2:
        zt, out = so.support_z(frames[:k]), {}
        for i in range(k - 1, max(k - 1 - BACK_FRAMES, -1), -1):
            for oid, o in frames[i].objects.items():  # most recent sighting first, then the z gate
                if oid not in out and o.cls == cls and o.visible and o.xyz is not None and o.uv is not None:
                    out[oid] = (np.asarray(o.xyz, float), px(o.uv))
        return [d for d in out.values() if zt is None or float(d[0][2]) <= zt + 0.05]
    for i in range(k - 1, max(k - 1 - BACK_FRAMES, -1), -1):
        ds = [(np.asarray(o.xyz, float), px(o.uv)) for o in frames[i].objects.values()
              if o.cls == cls and o.visible and o.xyz is not None and o.uv is not None]
        if ds:
            return ds
    return []


def lift(frames, k: int, cls: str, point):
    """d1's estimate: xyz of the class detection whose pixel is nearest d1's point in the last LIFT_FRAMES frames."""
    best = (np.inf, None)
    for i in range(k - 1, max(k - 1 - LIFT_FRAMES, -1), -1):
        for o in frames[i].objects.values():
            if o.cls == cls and o.visible and o.xyz is not None and o.uv is not None:
                d = float(np.linalg.norm(px(o.uv) - np.asarray(point, float)))
                if d < best[0]:
                    best = (d, np.asarray(o.xyz, float))
    return best[1], best[0]


def reground(est_xy, dets, r: float):
    """(pixel [y, x] of the single candidate, n candidates)."""
    if est_xy is None:
        return None, 0
    c = [d for d in dets if np.linalg.norm(d[0][:2] - est_xy) <= r]
    return (c[0][1] if len(c) == 1 else None), len(c)


def match(pix, truth: dict):
    """Truth object id whose truth pixel is nearest, if within MATCH_PX; else 'PHANTOM'. Also the distance."""
    oid = min(truth, key=lambda o: np.linalg.norm(truth[o] - pix))
    d = float(np.linalg.norm(truth[oid] - pix))
    return (oid if d <= MATCH_PX else "PHANTOM"), d


def outcome(est_xy, dets, r, truth, correct, snap_obj, own=None):
    p, n = reground(est_xy, dets, r)
    if p is None and n == 0 and FALLBACK and own is not None:  # card 11b arm B: own pixel, no snapping
        obj, d = match(np.asarray(own, float), truth)
        return {"kind": "right" if obj == correct else "wrong", "obj": obj, "match_px": round(d, 1),
                "fidelity": obj == snap_obj, "fallback": True}
    if p is None:
        return {"kind": "event", "n": n}
    obj, d = match(p, truth)
    return {"kind": "right" if obj == correct else "wrong", "obj": obj, "match_px": round(d, 1),
            "fidelity": obj == snap_obj}


def swing_episode(ep: int, r: float) -> dict:
    goal, frames, decisions, rows = so.load("SwingXtimes", ep)
    n = so.repeats(goal)
    sm, ref = so.SwingMachine(n), so.SwingMachine(n)
    tt = so.truth_targets(rows[frames[0].t])
    ref.targets, truth = tt, {s: np.asarray(tt[s][1], float) for s in tt}
    k, out = 0, []
    for j, (nf, d1_label, d1_point, menu) in enumerate(decisions):
        while k < nf:
            sm.step(frames[k]); ref.step(frames[k]); k += 1
        if sm.targets is None and sm.state in ("go_right", "go_left"):
            sm.targets = so.ontable_targets(frames[:nf])
        move = so.label(menu, "top", "target")
        r_label, r_point = ref.choice(menu)
        r_side = so.side_at(r_point, tt) if r_label == move else None
        dets = current_dets(frames, nf, "target")
        row = {"j": j}
        for who, (lab, pt) in {"d1": (d1_label, d1_point), "sm": sm.choice(menu)}.items():
            if lab != move or r_label != move:
                row[who] = {"kind": "label_ok" if lab == r_label else "label_bad"}
                continue
            if pt is None:
                row[who] = {"kind": "event", "n": 0}
                continue
            if who == "sm":
                side = "right" if sm.state == "go_right" else "left"
                est, lift_px = sm.targets[side][0], None
            else:
                xyz, lift_px = lift(frames, nf, "target", pt)
                est = None if xyz is None else xyz[:2]
            row[who] = outcome(est, dets, r, truth, r_side, so.side_at(pt, tt), pt if who == "sm" else None)
            if lift_px is not None:
                row[who]["lift_px"] = round(lift_px, 1)
        row["d1_truth_snap_ok"] = (d1_label == r_label) and (d1_label != move or so.side_at(d1_point, tt) == r_side)
        out.append(row)
    return {"episode": ep, "rows": out}


def repick_episode(ep: int, r: float) -> dict:
    goal, frames, decisions, rows = vr.load(ep)
    n, target = so.repeats(goal), vr.demo_cube(rows)
    sm, ref = vr.RepickMachine(n, True, True, False), vr.RepickMachine(n, True)
    k, out, R = 0, [], vr.frame_rows(rows, frames)
    for j, (nf, d1_label, d1_point, menu) in enumerate(decisions):
        while k < nf:
            sm.step(frames[k]); ref.step(frames[k]); k += 1
        grow = R[int(frames[nf - 1].t)]
        truth = {g[1]: np.asarray(g[2], float) for g in grow["gt"] if vr.is_cube(g[0])}
        pick = so.label(menu, "pick")
        r_label = ref.choice(menu)[0]
        dets = current_dets(frames, nf, "cube")
        s_label, s_point, _ = sm.choice(menu)
        row = {"j": j}
        for who, (lab, pt) in {"d1": (d1_label, d1_point), "sm": (s_label, s_point)}.items():
            if lab != pick or r_label != pick:
                row[who] = {"kind": "label_ok" if lab == r_label else "label_bad"}
                continue
            if pt is None:
                row[who] = {"kind": "event", "n": 0}
                continue
            if who == "sm":
                est, lift_px = sm.est, None
            else:
                xyz, lift_px = lift(frames, nf, "cube", pt)
                est = None if xyz is None else xyz[:2]
            row[who] = outcome(est, dets, r, truth, target, vr.cube_at(pt, grow), pt if who == "sm" else None)
            if lift_px is not None:
                row[who]["lift_px"] = round(lift_px, 1)
        row["d1_truth_snap_ok"] = (d1_label == r_label) and (d1_label != pick or vr.cube_at(d1_point, grow) == target)
        out.append(row)
    return {"episode": ep, "rows": out}


def summarise(task: str, eps: list, won: dict, first_err: dict) -> dict:
    s = {w: {"right": 0, "wrong": 0, "phantom": 0, "event": 0, "fidelity_bad": 0, "rescued": [], "lift_flag": 0}
         for w in ("d1", "sm")}
    for e in eps:
        ep, first = e["episode"], first_err[e["episode"]]
        scored = e["rows"] if won[ep] else e["rows"][: (len(e["rows"]) if first is None else first + 1)]
        for w in ("d1", "sm"):
            ok_all = True
            for row in scored:
                o = row[w]
                if o["kind"] in ("right", "wrong", "event"):
                    s[w][o["kind"]] += 1
                    s[w]["phantom"] += o.get("obj") == "PHANTOM"
                    s[w]["fidelity_bad"] += o["kind"] != "event" and not o["fidelity"]
                    s[w]["lift_flag"] += o.get("lift_px", 0) > LIFT_FLAG_PX
                    s[w]["fallback"] = s[w].get("fallback", 0) + bool(o.get("fallback"))
                ok_all &= o["kind"] in ("right", "label_ok")
            if not won[ep] and first is not None and ok_all:
                s[w]["rescued"].append(ep)
            if won[ep] and ok_all:
                s[w].setdefault("won_kept", []).append(ep)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--radii", default="0.02,0.03,0.05,0.08,0.12")
    ap.add_argument("--episodes", default="60-79")
    ap.add_argument("--v2", action="store_true", help="card 11b: z gate + per-object recency")
    ap.add_argument("--fallback", action="store_true", help="card 11b arm B (implies --v2)")
    so.add_path_args(ap)
    a = ap.parse_args()
    so.set_paths(a)
    global V2, FALLBACK
    V2, FALLBACK = a.v2 or a.fallback, a.fallback
    tag = "_v2b" if FALLBACK else ("_v2a" if V2 else "")
    lo, hi = map(int, a.episodes.split("-"))
    report = {}
    for task, fn in (("SwingXtimes", swing_episode), ("VideoRepick", repick_episode)):
        won = so.won_table(task)
        first = {}
        for ep in range(lo, hi + 1):
            base = so.run_episode(task, ep, "ontable") if task == "SwingXtimes" else vr.run_episode(ep, True, True)
            first[ep] = base["first_d1_error"]
        for r in map(float, a.radii.split(",")):
            eps = [fn(ep, r) for ep in range(lo, hi + 1)]
            report.setdefault(task, {})[r] = summarise(task, eps, won, first)
            if r == 0.05:
                (so.ROOT / f"experiments/sm_offline/reground{tag}_{task}_r005.json").write_text(
                    json.dumps(eps, indent=1, default=str))
    totals = {r: sum(report[t][r]["sm"]["right"] - 2 * report[t][r]["sm"]["wrong"] for t in report)
              for r in report["SwingXtimes"]}
    report["choice_score_sm"] = totals
    report["chosen_r"] = min(totals, key=lambda r: (-totals[r], r))
    (so.ROOT / f"experiments/sm_offline/reground{tag}.json").write_text(json.dumps(report, indent=1, default=str))
    for t in ("SwingXtimes", "VideoRepick"):
        for r, v in report[t].items():
            print(t, r, {w: {k: (len(x) if isinstance(x, list) else x) for k, x in v[w].items()} for w in v})
    print("score", totals, "chosen", report["chosen_r"])


if __name__ == "__main__":
    main()
