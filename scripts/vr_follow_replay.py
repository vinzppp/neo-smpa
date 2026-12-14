"""Offline replay of VideoRepick's first decision: the Opus tables (programs rci) against the same tables with the
demo-grasp anchor followed by geometry (mode rcig). No simulator, no model call; truth only for scoring.

    PYTHONPATH=$PWD python scripts/vr_follow_replay.py RUN_DIR [--arm mem3dxprimc_m] [--episodes 85-99]

RUN_DIR holds dump/<arm>/VideoRepick_ep<N>.pkl, perception/log/VideoRepick_ep<N>_<arm>.json.gz and
out/*/confirmation/clean/VideoRepick_ep<N>_<arm>/result.json. The dumps' history up to the first command does not
depend on the arm's tables, so any arm's dump serves. Per episode: the truth cube the first pick point closes on
(sm_offline_vr.cube_at, at the decision's truth row), the demo's cube, whether that cube ended the demo away from
where the demo released it (FOLLOW_NEED_M), the events logged at the first decision, and the recorded outcome.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm_offline_vr as V  # noqa: E402

from arbiter_kb.memmod.replay import load, next_of, replay  # noqa: E402
from arbiter_kb.memmod.module import MemoryModule  # noqa: E402

FOLLOW_NEED_M = 0.02  # half a cube's 4 cm edge: the demo's cube ended the demo off its release point


def released_xy(rows, cube):
    """xy of the demo cube at the first demo row after its lift where it is back below LIFT_Z (its put-down)."""
    up = False
    for t in sorted(rows):
        r = rows[t]
        if not r["demo"]:
            continue
        g = next(g for g in r["gt"] if g[1] == cube)
        if g[3][2] > V.LIFT_Z:
            up = True
        elif up:
            return np.asarray(g[3][:2], float)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--arm", default="mem3dxprimc_m")
    ap.add_argument("--episodes", default="85-99")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.episodes.split("-"))
    out = []
    for ep in range(lo, hi + 1):
        d = load(a.run_dir / "dump" / a.arm / f"VideoRepick_ep{ep}.pkl")
        log = json.loads(gzip.open(a.run_dir / "perception/log" / f"VideoRepick_ep{ep}_{a.arm}.json.gz")
                         .read().splitlines()[0])
        rows = {r["t"]: r for r in log["rows"]}
        res = json.load(open(next(a.run_dir.glob(f"out/*/confirmation/clean/VideoRepick_ep{ep}_{a.arm}/result.json"))))
        frames, n0 = [], None
        for item in d["record"]:
            if item[0] == "feed":
                frames += list(item[1])
            elif item[0] == "chose":
                n0 = len(frames)
                break
        fr = V.frame_rows(rows, frames)
        row0 = fr[int(frames[n0 - 1].t)]
        cube = V.demo_cube(rows)
        last_demo = max(t for t, r in rows.items() if r["demo"])
        end_xy = np.asarray(next(g for g in rows[last_demo]["gt"] if g[1] == cube)[3][:2], float)
        rel = released_xy(rows, cube)
        scenes = sorted({g[0] for g in row0["gt"] if V.is_cube(g[0])})
        rec = {"episode": ep, "demo_cube": cube, "scene": scenes, "success": res.get("success"),
               "moved_off_release_m": None if rel is None else round(float(np.linalg.norm(end_xy - rel)), 3)}
        for prog in ("rci", "rcig"):
            m = MemoryModule(task="VideoRepick", programs=prog)
            first = {"record": [], "meta": d["meta"]}
            for item in d["record"]:  # up to and including the first command
                first["record"].append(item)
                if item[0] == "chose":
                    break
            text = replay(first, m)[0]
            nx = next_of(text)
            point = nx[1] if nx else None
            ev = sorted({e["kind"] for e in m.mem.cache.get("events", []) if e["decision"] == 0})
            rec[prog] = {"point": point, "picks": V.cube_at(point, row0), "events": ev}
            rec[prog]["right"] = rec[prog]["picks"] == cube
        out.append(rec)
    for r in out:
        print(r["episode"], r["scene"], "need" if (r["moved_off_release_m"] or 0) > FOLLOW_NEED_M else "no-need",
              r["moved_off_release_m"], "won" if r["success"] else "lost",
              *[f"{p}:{r[p]['point']}->{r[p]['picks']}({'R' if r[p]['right'] else 'W'}) {r[p]['events']}"
                for p in ("rci", "rcig")])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
