"""Offline check of the state-machine memory on VideoRepick (rules: experiments/sm_offline/RULES.md, VideoRepick).

    PYTHONPATH=$PWD python scripts/sm_offline_vr.py [--episodes 60-79]
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sm_offline import PATHS, ROOT, add_path_args, label, repeats, set_paths, won_table  # noqa: E402

from arbiter_kb.memmod.anchors import (FOLLOW_M, PICK_NEAR_M, RepickMachine, fit_camera,  # noqa: E402,F401
                                       project)

LIFT_Z = 0.05
NOSNAP_PX = None  # card 4: if set, a pick aims at a cube only within this many pixels of its truth pixel


def is_cube(cls: str) -> bool:
    return cls == "opaque_bin" or cls.endswith("cube")


def load(ep: int):
    d = pickle.load(open(PATHS["dumps"] / f"VideoRepick_ep{ep}.pkl", "rb"))
    log = json.loads(gzip.open(PATHS["logs"] / f"VideoRepick_ep{ep}_mem3dxd1_m.json.gz").read().splitlines()[0])
    frames, decisions = [], []
    for item in d["record"]:
        if item[0] == "feed":
            frames += list(item[1])
        elif item[0] == "chose":
            decisions.append((len(frames), item[1]["choice"], item[1].get("point"), item[2]))
    return d["meta"].task_goal, frames, decisions, {r["t"]: r for r in log["rows"]}


def row_offset(rows: dict, frames) -> int:
    """D = log demo rows - dumped demo frames (VideoRepick: 36 in every episode; SwingXtimes: 0)."""
    return sum(bool(r["demo"]) for r in rows.values()) - sum(bool(f.is_video) for f in frames)


def frame_rows(rows: dict, frames) -> dict:
    """{frame t: its log row} for every dumped frame (rows keyed by t). The D demo rows the dump never fed lie between
    the second-to-last and the last dumped demo frame, so the demo frames before the last read row t, and the last
    demo frame and every execution frame read row t + D. Evidence (perceived pixels, held cube at the hand):
    ai/notes/n1_done_truth.md sections 2 and 11. A row of the other phase than its frame is refused."""
    D = row_offset(rows, frames)
    last_demo = max((int(f.t) for f in frames if f.is_video), default=None)
    out = {}
    for f in frames:
        t = int(f.t)
        r = rows[t + (D if not f.is_video or t == last_demo else 0)]
        assert bool(r["demo"]) == bool(f.is_video), (t, D, r["demo"])
        out[t] = r
    return out


def demo_cube(rows) -> str:
    z = {}
    for r in rows.values():
        if r["demo"]:
            for g in r["gt"]:
                if is_cube(g[0]):
                    z[g[1]] = max(z.get(g[1], 0.0), g[3][2])
    return max(z, key=z.get) if max(z.values()) > LIFT_Z else None


def cube_at(point, row) -> str | None:
    """The truth cube a pick at pixel [y, x] closes on (nearest truth pixel; measured 21/21)."""
    if point is None:
        return None
    cs = [(g[1], np.asarray(g[2], float)) for g in row["gt"] if is_cube(g[0])]
    if not cs:
        return None
    c = min(cs, key=lambda c: np.linalg.norm(c[1] - np.asarray(point, float)))
    if NOSNAP_PX is not None and np.linalg.norm(c[1] - np.asarray(point, float)) > NOSNAP_PX:
        return None
    return c[0]


JOINT_GATE, JOINT_SEED_N, VEL_KEEP, COAST = 0.06, 5, 0.5, 0.9


class JointRepickMachine(RepickMachine):
    """Card 6: track all cubes jointly (count conserved, one-to-one assignment, constant velocity); identity is the
    track that holds the release anchor. Labels, anchoring and the pick pixel are as in RepickMachine (card 3)."""

    def __init__(self, n: int, v2: bool = False):
        super().__init__(n, follow=False, project=True, support=v2)
        self.seen, self.tracks, self.me, self.grasped, self.v2, self.grasp_xy = [], None, None, False, v2, None

    def step(self, f) -> None:
        dets3 = [np.asarray(o.xyz, float) for o in f.objects.values()
                 if o.cls == "cube" and o.visible and o.xyz is not None]
        if self.v2 and self.z_table is not None:  # card 10: support-plane gate (card 9)
            dets3 = [d for d in dets3 if d[2] <= self.z_table + 0.05]
        dets = [d[:2] for d in dets3]
        was_closed = self.closed
        super().step(f)  # labels, release anchor (self.est), pairs for the camera fit
        if self.closed and not was_closed:
            if not self.grasped:
                self.grasp_xy = np.asarray(f.ee_xyz, float)[:2].copy()
            self.grasped = True
        if not self.grasped:  # before the first grasp cubes are static: collect seeds
            self.seen.append(dets3)
            return
        if self.tracks is None and self.est is not None:  # first release: seed tracks, anchor replaces its cluster
            cl = []
            for ds in self.seen:
                if self.v2:
                    ds = [d for d in ds if d[2] <= self.z_table + 0.05]
                for d in (d[:2] for d in ds):
                    for c in cl:
                        if np.linalg.norm(c[0] / c[1] - d) <= 0.03:
                            c[0] += d; c[1] += 1; break
                    else:
                        cl.append([d.copy(), 1])
            pts = [c[0] / c[1] for c in cl if c[1] >= JOINT_SEED_N]
            pts = [p for p in pts if np.linalg.norm(p - self.est) > 0.05]
            if self.v2:  # card 10: drop the demo cube's own pre-grasp cluster
                pts = [p for p in pts if np.linalg.norm(p - self.grasp_xy) > 0.05]
            self.tracks = [[self.est.copy(), np.zeros(2)]] + [[p, np.zeros(2)] for p in pts]
            self.me = 0
        if self.tracks is None:
            return
        if self.closed:  # held by the robot: our track follows the hand
            self.tracks[self.me] = [np.asarray(f.ee_xyz, float)[:2].copy(), np.zeros(2)]
        if was_closed and not self.closed:  # own release: exact
            self.tracks[self.me] = [self.est.copy(), np.zeros(2)]
        if not self.closed:
            self._assign(dets)
        self.est = self.tracks[self.me][0].copy()
        if dets:
            d = min(dets, key=lambda x: np.linalg.norm(x - self.est))
            self.last_det = (int(f.t), None, bool(np.linalg.norm(d - self.est) <= PICK_NEAR_M))

    def _assign(self, dets) -> None:
        """One-to-one assignment, greedy on the global list of (track, detection) distances within the gate."""
        pred = [t[0] + t[1] for t in self.tracks]
        pairs = sorted((float(np.linalg.norm(d - p)), ti, di) for ti, p in enumerate(pred) for di, d in enumerate(dets))
        best, used = {}, set()
        for dist, ti, di in pairs:
            if dist <= JOINT_GATE and ti not in best and di not in used:
                best[ti] = di; used.add(di)
        for ti in range(len(self.tracks)):
            p, v = self.tracks[ti]
            di = best.get(ti)
            if di is None:
                self.tracks[ti] = [p + v, v * COAST]
            else:
                nv = VEL_KEEP * v + (1 - VEL_KEEP) * (dets[di] - p)
                self.tracks[ti] = [dets[di].copy(), nv]


def run_episode(ep: int, follow: bool = True, project: bool = False, joint: bool = False,
                support: bool = False) -> dict:
    goal, frames, decisions, rows = load(ep)
    n, target = repeats(goal), demo_cube(rows)
    sm = JointRepickMachine(n, support) if joint else RepickMachine(n, follow, project, support)
    ref = RepickMachine(n, follow)
    k, out, R = 0, [], frame_rows(rows, frames)
    for j, (nf, d1_label, d1_point, menu) in enumerate(decisions):
        while k < nf:
            sm.step(frames[k]); ref.step(frames[k]); k += 1
        row = R[int(frames[nf - 1].t)]
        pick = label(menu, "pick")
        r_label = ref.choice(menu)[0]
        s_label, s_point, unsure = sm.choice(menu)
        key = lambda lab, pt: (lab, (cube_at(pt, row) == target) if lab == pick else None)
        out.append({"j": j, "t": int(frames[nf - 1].t), "ref": (r_label, True if r_label == pick else None),
                    "d1": key(d1_label, d1_point), "sm": key(s_label, s_point), "sm_unsure": unsure,
                    "sm_state": sm.state, "sm_point": s_point, "d1_point": d1_point})
    first = next((o["j"] for o in out if o["d1"] != o["ref"]), None)
    return {"episode": ep, "goal_n": n, "demo_cube": target, "decisions": len(out), "first_d1_error": first,
            "sm_right_at_first_error": None if first is None else all(o["sm"] == o["ref"] for o in out[:first + 1]),
            "harm": [o["j"] for o in (out if first is None else out[:first]) if o["sm"] != o["ref"]],
            "unsure_before_first_error": [o["j"] for o in (out if first is None else out[:first + 1]) if o["sm_unsure"]],
            "sm_log": sm.log, "rows": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="60-79")
    ap.add_argument("--no-follow", action="store_true", help="ablation: anchor only, no following")
    ap.add_argument("--project", action="store_true", help="card 3: project the estimate through a fitted camera")
    ap.add_argument("--nosnap", type=float, default=None, help="card 4: pixel radius; no planner snapping")
    ap.add_argument("--joint", action="store_true", help="card 6: joint tracking of all cubes")
    ap.add_argument("--support", action="store_true", help="card 9: support-plane gate on cube detections")
    add_path_args(ap)
    a = ap.parse_args()
    set_paths(a)
    global NOSNAP_PX
    NOSNAP_PX = a.nosnap
    lo, hi = map(int, a.episodes.split("-"))
    summary = won_table("VideoRepick")
    res = [dict(run_episode(ep, not a.no_follow, a.project, a.joint, a.support), won=summary.get(ep))
           for ep in range(lo, hi + 1)]
    won, lost = [r for r in res if r["won"]], [r for r in res if r["won"] is False]
    report = {
        "variant": ("joint" + ("_v2" if a.support else "")) if a.joint else
                   "anchor" + ("" if a.no_follow else "+follow") + ("+project" if a.project else "")
                   + ("+support" if a.support else ""),
        "reference_sanity_won_with_d1_disagreement": [r["episode"] for r in won if r["first_d1_error"] is not None],
        "lost_rescued": [r["episode"] for r in lost if r["sm_right_at_first_error"]],
        "lost_not_rescued": [r["episode"] for r in lost if r["first_d1_error"] is not None
                             and not r["sm_right_at_first_error"]],
        "lost_no_decision_to_score": [r["episode"] for r in lost if r["first_d1_error"] is None],
        "won_harmed": [r["episode"] for r in won if r["harm"]],
        "unsure_events": {r["episode"]: r["unsure_before_first_error"] for r in res if r["unsure_before_first_error"]},
        "n_won": len(won), "n_lost": len(lost),
    }
    suffix = "" if a.nosnap is None else f"_nosnap{int(a.nosnap)}"
    out = ROOT / f"experiments/sm_offline/results_repick_{report['variant'].replace('+', '_')}{suffix}.json"
    out.write_text(json.dumps({"report": report, "episodes": res}, indent=1, default=str))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
