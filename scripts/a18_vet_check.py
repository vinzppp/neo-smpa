"""A18: does the VET-Bench continuity condition 2d < Δ hold during the shuffles of the recorded dev episodes?
Truth version (sim truth from the perception logs, analysis only) and detection version (raw HODOR detections, the
target recognised by truth = an upper bound on association). Definitions: ai/notes/a18_vet_check.md §1.
CPU only; no model, no simulator.

    PYTHONPATH=$PWD python scripts/a18_vet_check.py > experiments/sm_offline/a18_vet_check.txt
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm_offline as so  # noqa: E402
import sm_offline_vr as vr  # noqa: E402

FOLLOW_M = vr.FOLLOW_M  # 0.03 m: a detection this close to the truth target is a sighting
MOVE_M = 0.002
TABLE_Z = 0.07


def xy(p):
    return np.asarray(p, float)[:2]


def px(p):
    return np.asarray(p, float)  # [y, x]


def truth_condition(series, target, key):
    """Per frame t (t-1 -> t): d of the target, d of any object, Δ = min target-other distance over t-1 and t."""
    out = []
    for (t0, a), (t1, b) in zip(series, series[1:]):
        if target not in a or target not in b:
            continue
        d_t = np.linalg.norm(key(b[target]) - key(a[target]))
        d_all = max(np.linalg.norm(key(b[k]) - key(a[k])) for k in b if k in a)
        oth = [np.linalg.norm(key(s[target]) - key(s[k])) for s in (a, b) for k in s if k != target]
        if not oth:
            continue
        out.append({"t": t1, "d": d_t, "d_all": d_all, "D": min(oth)})
    return out


def frac(rows, f):
    return round(sum(map(f, rows)) / len(rows), 3) if rows else None


def detection_check(win_ts, truth, dets, target, t_end):
    """Sightings of the target in the window, gap stats, and the nearest-neighbour / velocity follower checks."""
    sight = []  # (t, detected xy)
    for t in win_ts:
        if target not in truth[t]:
            continue
        g = xy(truth[t][target])
        near = [xy(d) for d in dets.get(t, []) if np.linalg.norm(xy(d) - g) <= FOLLOW_M]
        if near:
            sight.append((t, min(near, key=lambda p: np.linalg.norm(p - g))))
    gaps, nn_ok, vel_ok = [], [], []
    for k in range(1, len(sight)):
        (ta, pa), (tb, pb) = sight[k - 1], sight[k]
        gt_a, gt_b = xy(truth[ta][target]), xy(truth[tb][target])
        oth = [np.linalg.norm(gt_b - xy(v)) for n, v in truth[tb].items() if n != target]
        d_eff = np.linalg.norm(gt_b - gt_a)
        gaps.append({"t": tb, "frames": tb - ta, "d": d_eff, "D": min(oth) if oth else np.inf})
        cand = [xy(d) for d in dets.get(tb, [])]
        is_tgt = lambda p: np.linalg.norm(p - gt_b) <= FOLLOW_M  # noqa: E731
        if cand:
            nn_ok.append(is_tgt(min(cand, key=lambda p: np.linalg.norm(p - pa))))
            if k >= 2:
                tz, pz = sight[k - 2]
                pred = pa + (pa - pz) / (ta - tz) * (tb - ta)
                vel_ok.append(is_tgt(min(cand, key=lambda p: np.linalg.norm(p - pred))))
    end = None
    if sight and t_end in truth:
        (ta, pa) = sight[-1]
        cubes = truth[t_end]
        nearest = lambda p: min(cubes, key=lambda n: np.linalg.norm(xy(cubes[n]) - p))  # noqa: E731
        pred = pa
        if len(sight) >= 2:
            tz, pz = sight[-2]
            pred = pa + (pa - pz) / (ta - tz) * (t_end - ta)
        end = {"last_seen_t": ta, "frames_unseen_to_end": t_end - ta,
               "target_moved_after_last_seen_m": round(float(np.linalg.norm(xy(cubes[target]) - xy(truth[ta][target]))), 3),
               "hold_picks_target": nearest(pa) == target, "velocity_picks_target": nearest(pred) == target,
               "detections_at_end": len(dets.get(t_end, [])), "objects_at_end": len(cubes)}
    return sight, gaps, nn_ok, vel_ok, end


def summarise(name, truth_rows, truth_px, win_ts, moving_ts, sight, gaps, nn_ok, vel_ok, end):
    mv = [r for r in truth_rows if r["t"] in moving_ts]
    s = {
        "window_frames": len(win_ts), "target_moving_frames": len(mv),
        "truth_3d": {"frac_2d<D_target_moving": frac(mv, lambda r: 2 * r["d"] < r["D"]),
                     "frac_2d<D_window": frac(truth_rows, lambda r: 2 * r["d"] < r["D"]),
                     "frac_2dall<D_window(VET original)": frac(truth_rows, lambda r: 2 * r["d_all"] < r["D"]),
                     "max_d_mm": round(1000 * max((r["d"] for r in truth_rows), default=0), 1),
                     "min_D_mm": round(1000 * min((r["D"] for r in truth_rows), default=np.inf), 1),
                     "max_2d/D_moving": round(max((2 * r["d"] / r["D"] for r in mv), default=0), 3)},
        "truth_px": {"frac_2d<D_target_moving": frac([r for r in truth_px if r["t"] in moving_ts],
                                                     lambda r: 2 * r["d"] < r["D"]),
                     "max_d_px": round(max((r["d"] for r in truth_px), default=0), 1),
                     "min_D_px": round(min((r["D"] for r in truth_px), default=np.inf), 1)},
        "det": {"sightings_in_window": len(sight),
                "sightings_while_moving": sum(t in moving_ts for t, _ in sight),
                "gaps": len(gaps),
                "frac_gaps_2d<D": frac(gaps, lambda g: 2 * g["d"] < g["D"]),
                "max_gap_frames": max((g["frames"] for g in gaps), default=None),
                "max_gap_d_mm": round(1000 * max((g["d"] for g in gaps), default=0), 1),
                "nn_follower_ok": f"{sum(nn_ok)}/{len(nn_ok)}", "velocity_follower_ok": f"{sum(vel_ok)}/{len(vel_ok)}",
                "end": end},
    }
    return s


def repick(ep):
    _, frames, decisions, rows = vr.load(ep)
    target = vr.demo_cube(rows)
    t_dec = int(frames[decisions[0][0] - 1].t) if decisions else int(frames[-1].t)
    ts = sorted(t for t in rows if t <= t_dec)
    truth = {t: {g[1]: g[3] for g in rows[t]["gt"] if vr.is_cube(g[0])} for t in ts}
    tpx = {t: {g[1]: g[2] for g in rows[t]["gt"] if vr.is_cube(g[0])} for t in ts}
    dets = {t: [d[3] for d in rows[t]["per"] if vr.is_cube(d[0]) and d[3] is not None and d[3][2] < TABLE_Z]
            for t in ts}
    lifted = [t for t in ts if target in truth[t] and truth[t][target][2] > vr.LIFT_Z]
    start = lifted[-1] if lifted else ts[0]
    return target, ts, truth, tpx, dets, start, t_dec


def unmask(ep):
    path = next(so.PATHS["logs"].glob(f"VideoUnmaskSwap_ep{ep}_*.json.gz"))
    rows = {r["t"]: r for r in json.loads(gzip.open(path).read().splitlines()[0])["rows"]}
    ts = sorted(rows)
    demo_ts = [t for t in ts if rows[t]["demo"]]
    t_end = demo_ts[-1]
    ts = [t for t in ts if t <= t_end]
    truth = {t: {g[1]: g[3] for g in rows[t]["gt"] if g[1].startswith("bin_")} for t in ts}
    tpx = {t: {g[1]: g[2] for g in rows[t]["gt"] if g[1].startswith("bin_")} for t in ts}
    dets = {t: [d[3] for d in rows[t]["per"] if d[0] == "container" and d[3] is not None] for t in ts}
    first = next(t for t in ts if truth[t])
    cubes = {}  # last truth xy of each target cube before the bins cover them
    for t in ts:
        if t >= first:
            break
        cubes.update({g[1]: xy(g[3]) for g in rows[t]["gt"] if g[1].startswith("target_cube")})
    covering = [b for b, p in truth[first].items() if any(np.linalg.norm(xy(p) - c) < 0.02 for c in cubes.values())]
    return covering, ts, truth, tpx, dets, first, t_end, {"t_step": sorted({b - a for a, b in zip(ts, ts[1:])})}


def analyse(target, ts, truth, tpx, dets, start, t_end):
    win_all = [t for t in ts if start < t <= t_end]
    prev, win, moving = None, [], set()
    for t in win_all:
        cur = truth[t]
        if prev is not None:
            mv = [k for k in cur if k in prev and np.linalg.norm(np.asarray(cur[k]) - np.asarray(prev[k])) > MOVE_M]
            if mv:
                win.append(t)
            if target in mv:
                moving.add(t)
        prev = cur
    win_set = set(win)
    series = [(t, truth[t]) for t in win_all]
    rows3 = [r for r in truth_condition(series, target, xy) if r["t"] in win_set]
    rowsp = [r for r in truth_condition([(t, tpx[t]) for t in win_all], target, px) if r["t"] in win_set]
    # sightings: the frame at the start (before the shuffle) counts as an anchor, then every frame to the decision
    sight_ts = [t for t in ts if start <= t <= t_end]
    sight, gaps, nn_ok, vel_ok, end = detection_check(sight_ts, truth, dets, target, t_end)
    gaps = [g for g in gaps if g["t"] in win_set or any(t in win_set for t in range(g["t"] - g["frames"], g["t"]))]
    sight_w = [s for s in sight if s[0] in win_set]
    return summarise(target, rows3, rowsp, win, moving, sight_w, gaps, nn_ok, vel_ok, end)


def main():
    report = {"VideoRepick": {}, "VideoUnmaskSwap": {}}
    won = so.won_table("VideoRepick")
    for ep in range(60, 80):
        target, ts, truth, tpx, dets, start, t_end = repick(ep)
        s = analyse(target, ts, truth, tpx, dets, start, t_end)
        s.update(target=target, won=won.get(ep), window=[start, t_end])
        report["VideoRepick"][ep] = s
    so.PATHS["arm"] = "pd_direct"
    won_u = so.won_table("VideoUnmaskSwap")
    for ep in range(60, 80):
        covering, ts, truth, tpx, dets, first, t_end, info = unmask(ep)
        report["VideoUnmaskSwap"][ep] = {"won": won_u.get(ep), "covering": covering, **info,
                                         "bins": {b: analyse(b, ts, truth, tpx, dets, first, t_end) for b in covering}}
    out = so.ROOT / "experiments/sm_offline/a18_vet_check.json"
    out.write_text(json.dumps(report, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    # compact table
    print("VideoRepick: ep won | win mov | truth3d: 2d<D(mov) 2d<D(win) VET(win) maxd minD max2d/D | px 2d<D(mov) |"
          " det: seen(win/mov) gaps 2d<D maxgap(fr,mm) nn vel | end: unseen_fr moved_m hold vel det/objs")
    for ep, s in report["VideoRepick"].items():
        print(row(ep, s))
    print("\nVideoUnmaskSwap (one line per covering bin)")
    for ep, r in report["VideoUnmaskSwap"].items():
        for b, s in r["bins"].items():
            print(row(f"{ep}/{b}", {**s, "won": r["won"]}))
        print(f"  {ep} t_step {r['t_step']}")


def row(ep, s):
    t3, tp, d = s["truth_3d"], s["truth_px"], s["det"]
    e = d["end"] or {}
    return (f"{ep} {s['won']} | {s['window_frames']} {s['target_moving_frames']} | {t3['frac_2d<D_target_moving']} "
            f"{t3['frac_2d<D_window']} {t3['frac_2dall<D_window(VET original)']} {t3['max_d_mm']} {t3['min_D_mm']} "
            f"{t3['max_2d/D_moving']} | {tp['frac_2d<D_target_moving']} | {d['sightings_in_window']}/"
            f"{d['sightings_while_moving']} {d['gaps']} {d['frac_gaps_2d<D']} ({d['max_gap_frames']},{d['max_gap_d_mm']}) "
            f"{d['nn_follower_ok']} {d['velocity_follower_ok']} | {e.get('frames_unseen_to_end')} "
            f"{e.get('target_moved_after_last_seen_m')} {e.get('hold_picks_target')} {e.get('velocity_picks_target')} "
            f"{e.get('detections_at_end')}/{e.get('objects_at_end')}")


if __name__ == "__main__":
    main()
