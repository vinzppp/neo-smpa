"""Offline check of the state-machine memory on recorded real-perception episodes (SwingXtimes).

Rules: experiments/sm_offline/RULES.md (fixed before this script). CPU only; no model, no simulator.

    python scripts/sm_offline.py [--episodes 60-79] [--out experiments/sm_offline/results_swing.json]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the pickled dumps need arbiter_kb
from arbiter_kb.memmod.anchors import (GRIP_CLOSED, GRIP_OPEN, HOLD_FRAMES, MERGE_M, TABLE_DZ,  # noqa: E402,F401
                                       extremes, label, px, support_z, table_clusters)
BACKUP = ROOT / "../../data/_perceived_s1/pod_backup/mm/results_perceived"
RULES = ROOT / "experiments/sm_offline/RULES.md"
# data paths (phase 3: settable for the held-out dumps; defaults = the dev run)
PATHS = {"dumps": BACKUP / "dump_direct_v2", "logs": BACKUP / "perception/log",
         "summary": BACKUP / "../../../summary_all.json", "arm": "pd_direct_v2"}


def add_path_args(ap) -> None:
    ap.add_argument("--dump-dir", default=None, help="dumps (default: dump_direct_v2 of the dev run)")
    ap.add_argument("--log-dir", default=None, help="truth logs (default: perception/log of the dev run)")
    ap.add_argument("--summary", default=None, help="summary json with per-episode success")
    ap.add_argument("--summary-arm", default=None, help="key of the arm in the summary (default pd_direct_v2)")


def set_paths(a) -> None:
    for key, val in (("dumps", a.dump_dir), ("logs", a.log_dir), ("summary", a.summary), ("arm", a.summary_arm)):
        if val:
            PATHS[key] = val if key == "arm" else Path(val)


def won_table(task: str) -> dict:
    return {s["episode"]: s["success"] for s in json.load(open(PATHS["summary"]))[PATHS["arm"]] if s["task"] == task}

NUMBERS = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5}
NEAR_M = 0.08
STATIC_M, PERSIST_N = 0.03, 10
ANOMALY_DECISIONS = 4


def repeats(goal: str) -> int:
    g = goal.lower()
    m = re.search(r"(\d+)\s*times", g) or re.search(r"\b(" + "|".join(NUMBERS) + r")\s+times?\b", g)
    if m:
        return int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1)]
    return 1


# ---- target sets ----------------------------------------------------------------------------------------------------
def verified_targets(frames) -> dict | None:
    """Static, persistent target tracks, merged by position; the 2 with the most sightings. None if fewer than 2."""
    seen: dict[str, list] = {}
    for f in frames:
        for oid, o in f.objects.items():
            if o.cls == "target" and o.visible and o.xyz is not None:
                seen.setdefault(oid, []).append((np.asarray(o.xyz, float)[:2], o.uv))
    clusters = []  # [xy_sum, n, uv_list]
    for sightings in seen.values():
        xy = np.array([s[0] for s in sightings])
        if len(xy) < PERSIST_N or float(np.max(np.ptp(xy, axis=0))) > STATIC_M:
            continue
        mean = xy.mean(axis=0)
        uvs = [s[1] for s in sightings if s[1] is not None]
        for c in clusters:
            if np.linalg.norm(c[0] / c[1] - mean) <= MERGE_M:
                c[0] += xy.sum(axis=0); c[1] += len(xy); c[2] += uvs
                break
        else:
            clusters.append([xy.sum(axis=0), len(xy), uvs])
    if len(clusters) < 2:
        return None
    top = sorted(clusters, key=lambda c: -c[1])[:2]
    pts = [(c[0] / c[1], np.mean(c[2], axis=0) if c[2] else None) for c in top]
    right, left = sorted(pts, key=lambda p: p[0][1])
    return {"right": (right[0], px(right[1])), "left": (left[0], px(left[1]))}


def extreme_targets(frames) -> dict | None:
    """EXPLORATORY (added after the registered run was read): d1's own choice, no filtering. Every target track's mean
    xy; right = smallest y, left = largest y. Used with the same commit-once rule."""
    seen: dict[str, list] = {}
    for f in frames:
        for oid, o in f.objects.items():
            if o.cls == "target" and o.visible and o.xyz is not None:
                seen.setdefault(oid, []).append((np.asarray(o.xyz, float)[:2], o.uv))
    if len(seen) < 2:
        return None
    pts = [(np.mean([s[0] for s in v], axis=0), [s[1] for s in v if s[1] is not None]) for v in seen.values()]
    pts.sort(key=lambda p: p[0][1])
    mean = lambda uvs: np.mean(uvs, axis=0) if uvs else None
    return {"right": (pts[0][0], px(mean(pts[0][1]))), "left": (pts[-1][0], px(mean(pts[-1][1])))}


ONTABLE_Z, ONTABLE_MIN_N = 0.05, 3


def ontable_targets(frames, z_max: float = ONTABLE_Z) -> dict | None:
    """EXPLORATORY, card 1 (ai/notes/sm_ideas.md): drop target tracks whose mean height is above ONTABLE_Z or that were
    seen fewer than ONTABLE_MIN_N times; merge the rest within MERGE_M; right = smallest y, left = largest y."""
    return extremes(table_clusters(frames, "target", z_max, ONTABLE_MIN_N, MERGE_M))  # shared with primitives (commit)


def support_targets(frames) -> dict | None:
    """EXPLORATORY, card 9: card 1 with the height limit taken from the robot's own grasp, not a fixed prior."""
    z = support_z(frames)
    return None if z is None else ontable_targets(frames, z + TABLE_DZ)


SELECT = {"verified": verified_targets, "extreme": extreme_targets, "ontable": ontable_targets,
          "support": support_targets}


def truth_targets(row) -> dict:
    """Targets from the simulator truth of one log row: {side: (xy, [y, x])}."""
    ts = sorted([(np.asarray(g[3], float)[:2], list(g[2])) for g in row["gt"] if g[0] == "target"],
                key=lambda p: p[0][1])
    return {"right": ts[0], "left": ts[-1]}


NOSNAP_PX = None  # card 4: if set, a point aims at a target only within this many pixels of its truth pixel


def side_at(point, tt: dict) -> str | None:
    """The side the planner executes for a pixel [y, x] (None without a point).

    RoboMME's "move to the top of the target" snaps the point to the nearer of the two TRUE targets' projected
    centres, with no distance limit (choice_action_mapping.select_target_with_pixel, available =
    [target_right, target_left]; same at robomme_benchmark 53673b3 and 69a2fe2: claim from a draft, code not re-read).
    Measured [evidence, scripts/sm_snapcheck.py + reviewer probe]: in all 445 recorded moves (SwingXtimes 60-79) the
    hand ended at the true target nearest the sent pixel. Only 10 of them are informative (pixel 42-91 px from both
    true targets AND the hand not already at the chosen target); in all 10 the hand ended 0.003-0.018 m from the true
    target nearest the pixel. RoboMME's paper (2603.04639, App. B.7) describes the same nearest-object mapping with no
    limit. So no limit here either.
    `tt` must be the episode-start truth targets: a later row drops a target the held cube covers."""
    if point is None:
        return None
    side = min(tt, key=lambda s: np.linalg.norm(np.asarray(tt[s][1], float) - np.asarray(point, float)))
    if NOSNAP_PX is not None and np.linalg.norm(np.asarray(tt[side][1], float) - np.asarray(point, float)) > NOSNAP_PX:
        return None
    return side


# ---- the state machine ----------------------------------------------------------------------------------------------
class SwingMachine:
    def __init__(self, n_swings: int):
        self.n, self.state, self.swings, self.log = n_swings, "pick", 0, []
        self.run = 0  # consecutive frames meeting the current exit condition
        self.targets = None

    def holding(self) -> bool:
        return self.state in ("go_right", "go_left", "put")

    def _exit_ok(self, f) -> bool:
        w, ee = float(f.gripper_width), np.asarray(f.ee_xyz, float)[:2]
        if self.state == "pick":
            return GRIP_CLOSED[0] < w < GRIP_CLOSED[1]
        if self.state in ("go_right", "go_left"):
            if self.targets is None:
                return False
            side = "right" if self.state == "go_right" else "left"
            return float(np.linalg.norm(ee - self.targets[side][0])) <= NEAR_M
        if self.state == "put":
            return w > GRIP_OPEN
        return False

    def step(self, f) -> None:
        self.run = self.run + 1 if self._exit_ok(f) else 0
        if self.run < HOLD_FRAMES:
            return
        prev = self.state
        if prev == "pick":
            self.state = "go_right"
        elif prev == "go_right":
            self.state = "go_left"
        elif prev == "go_left":
            self.swings += 1
            self.state = "put" if self.swings >= self.n else "go_right"
        elif prev == "put":
            self.state = "press"
        self.log.append((int(f.t), prev, self.state, self.swings))  # committed; never undone
        self.run = 0

    def choice(self, menu):
        if self.state == "pick":
            return label(menu, "pick"), None
        if self.state in ("go_right", "go_left"):
            if self.targets is None:
                return None, None  # cannot tell
            side = "right" if self.state == "go_right" else "left"
            return label(menu, "top", "target"), self.targets[side][1]
        if self.state == "put":
            return label(menu, "put"), None
        return label(menu, "press"), None


# ---- one episode ----------------------------------------------------------------------------------------------------
def load(task: str, ep: int):
    d = pickle.load(open(PATHS["dumps"] / f"{task}_ep{ep}.pkl", "rb"))
    log = json.loads(gzip.open(PATHS["logs"] / f"{task}_ep{ep}_mem3dxd1_m.json.gz").read().splitlines()[0])
    frames, decisions = [], []
    for item in d["record"]:
        if item[0] == "feed":
            frames += list(item[1])
        elif item[0] == "chose":
            decisions.append((len(frames), item[1]["choice"], item[1].get("point"), item[2]))
    return d["meta"].task_goal, frames, decisions, {r["t"]: r for r in log["rows"]}


def run_episode(task: str, ep: int, select: str = "verified") -> dict:
    goal, frames, decisions, rows = load(task, ep)
    n = repeats(goal)
    sm, ref = SwingMachine(n), SwingMachine(n)
    ref.targets = truth_targets(rows[frames[0].t])
    k, out, same_state = 0, [], 0
    for j, (n_frames, d1_label, d1_point, menu) in enumerate(decisions):
        while k < n_frames:
            sm.step(frames[k]); ref.step(frames[k]); k += 1
        if sm.targets is None and sm.state in ("go_right", "go_left"):
            sm.targets = SELECT[select](frames[:n_frames])  # committed once
        move = label(menu, "top", "target")
        r_label, r_point = ref.choice(menu)
        s_label, s_point = sm.choice(menu)
        key = lambda lab, pt: (lab, side_at(pt, ref.targets) if lab == move else None)
        same_state = same_state + 1 if out and out[-1]["sm_state"] == sm.state else 0
        out.append({"j": j, "t": int(frames[max(n_frames - 1, 0)].t), "ref": key(r_label, r_point),
                    "d1": key(d1_label, d1_point), "sm": key(s_label, s_point), "sm_state": sm.state,
                    "ref_state": ref.state, "sm_swings": sm.swings, "ref_swings": ref.swings,
                    "anomaly": same_state >= ANOMALY_DECISIONS})
    first = next((o["j"] for o in out if o["d1"] != o["ref"]), None)
    before = out if first is None else out[:first + 1]
    tt = truth_targets(rows[frames[0].t])
    committed_ok = None if sm.targets is None else all(
        np.linalg.norm(sm.targets[s][0] - tt[s][0]) <= MERGE_M for s in ("right", "left"))
    return {"task": task, "episode": ep, "goal_n": n, "decisions": len(out), "first_d1_error": first,
            # rescued = right at d1's first error AND never wrong before it (a machine already off track earlier
            # would not have reached that decision on the same frames)
            "sm_right_at_first_error": None if first is None else (
                out[first]["sm"] == out[first]["ref"] and all(o["sm"] == o["ref"] for o in out[:first])),
            "harm": [o["j"] for o in (out if first is None else out[:first]) if o["sm"] != o["ref"]],
            "committed_targets_ok": committed_ok, "anomaly_before_first_error": any(o["anomaly"] for o in before),
            "sm_log": sm.log, "ref_log": ref.log, "rows": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="60-79")
    ap.add_argument("--select", default="verified", choices=sorted(SELECT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--nosnap", type=float, default=None, help="card 4: pixel radius; no planner snapping")
    add_path_args(ap)
    a = ap.parse_args()
    set_paths(a)
    global NOSNAP_PX
    NOSNAP_PX = a.nosnap
    suffix = "" if a.nosnap is None else f"_nosnap{int(a.nosnap)}"
    out = a.out or str(ROOT / f"experiments/sm_offline/results_swing_{a.select}{suffix}.json")
    lo, hi = map(int, a.episodes.split("-"))
    summary = won_table("SwingXtimes")
    res = [dict(run_episode("SwingXtimes", ep, a.select), won=summary.get(ep)) for ep in range(lo, hi + 1)]
    won, lost = [r for r in res if r["won"]], [r for r in res if r["won"] is False]
    report = {
        "select": a.select + ("" if a.select == "verified" else " (exploratory)"),
        "rules_sha256": hashlib.sha256(RULES.read_bytes()).hexdigest()[:16],
        "reference_sanity_won_with_d1_disagreement": [r["episode"] for r in won if r["first_d1_error"] is not None],
        "lost_rescued": [r["episode"] for r in lost if r["sm_right_at_first_error"]],
        "lost_not_rescued": [r["episode"] for r in lost if r["first_d1_error"] is not None
                             and not r["sm_right_at_first_error"]],
        "lost_no_decision_to_score": [r["episode"] for r in lost if r["first_d1_error"] is None],
        "won_harmed": [r["episode"] for r in won if r["harm"]],
        "lost_harmed_before_first_error": [r["episode"] for r in lost if r["harm"]],
        "committed_targets_ok": {r["episode"]: r["committed_targets_ok"] for r in res},
        "n_won": len(won), "n_lost": len(lost),
    }
    Path(out).write_text(json.dumps({"report": report, "episodes": res}, indent=1, default=str))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
