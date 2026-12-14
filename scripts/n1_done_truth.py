"""N1 (ai/plans/stage_monitor.md §1.3, §8.2): every `done` check primc stored on the dev slot reconstructions (train
60-79, SwingXtimes and VideoRepick), judged against the simulator truth; and, descriptive only, the `pre` checks K4,
K5, K6. Truth definitions and how the truth row of a frame is found: ai/notes/n1_done_truth.md §1 (fixed before the
run). CPU only; no model, no simulator. Changes nothing under arbiter_kb/: the checks are observed by wrapping
primitives._done and the pre entries of primitives.CHECKS in this process only.

    PYTHONPATH=$PWD python scripts/n1_done_truth.py > /private/tmp/n1.txt   # writes experiments/sm_offline/n1_dev.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm_offline as so  # noqa: E402
import sm_offline_vr as vr  # noqa: E402
import sm_prim_offline as spo  # noqa: E402

from arbiter_kb.memmod import anchors, primitives as P  # noqa: E402

LIFT_DZ, NEAR_XY = 0.02, 0.03  # §8.2 K1 truth
ARRIVE_R = 0.1                 # §8.2 K3 truth
K5_R = anchors.PICK_NEAR_M     # K5's own radius
K4_R = 0.1                     # borrowed from K3 (n1_done_truth.md §1.3)
TASKS = ("SwingXtimes", "VideoRepick", "VideoUnmaskSwap")
# VideoUnmaskSwap has no slot reconstruction: the named-bridge dump of the pd_direct arm and the only truth log there is
# (mem3rxd1), which aligns by content to every execution frame with offset 0 (n1_done_truth.md §1.1).
VUS_DUMPS, VUS_LOG, VUS_ARM = "dump_direct", "{task}_ep{ep}_mem3rxd1_m.json.gz", "pd_direct"
DONE_K = {"grasped": "K1", "released": "K2", "arrived": "K3"}
PRE_K = {"places": "K4", "anchor_seen": "K5", "follow_kept": "K6"}


# ---- truth ----
class Truth:
    """The simulator truth of one episode, indexed by the dump's frame time (sm_offline_vr.frame_rows, shared with the
    scoring scripts)."""

    def __init__(self, task: str, frames, rows):
        self.by_t = {int(r["t"]): r for r in rows}
        self.D = vr.row_offset(self.by_t, frames)
        self.frame_ts = [int(f.t) for f in frames]
        self.by_frame = vr.frame_rows(self.by_t, frames)
        self.targets = so.truth_targets(rows[0]) if task == "SwingXtimes" else None
        self.demo = vr.demo_cube(self.by_t) if task == "VideoRepick" else None
        self.z0, self.names = {}, set()
        for f in frames:
            if f.is_video:
                continue
            for g in self.row(f.t)["gt"]:
                if vr.is_cube(g[0]):
                    self.z0.setdefault(g[1], float(g[3][2]))
                    self.names.add(g[1])

    def row(self, t):
        return self.by_frame[int(t)]

    def cubes(self, t) -> dict:
        return {g[1]: np.asarray(g[3], float) for g in self.row(t)["gt"] if vr.is_cube(g[0])}

    def held(self, t, ee) -> tuple[bool, list, bool]:
        """(K1 truth, the held objects with |z - ee z|, some cube of the episode missing from the row)."""
        c = self.cubes(t)
        ee = np.asarray(ee, float)
        h = [(n, round(float(p[2] - ee[2]), 4)) for n, p in c.items()
             if p[2] > self.z0.get(n, p[2]) + LIFT_DZ and np.linalg.norm(p[:2] - ee[:2]) < NEAR_XY]
        return bool(h), h, bool(self.names - set(c))

    def arrived(self, role, ee) -> bool:
        ee = np.asarray(ee, float)[:2]
        d = {s: float(np.linalg.norm(np.asarray(self.targets[s][0], float) - ee)) for s in self.targets}
        other = min(v for s, v in d.items() if s != role)
        return d[role] < ARRIVE_R and d[role] < other

    def demo_near(self, t, xy) -> bool | None:
        c = self.cubes(t)
        if self.demo not in c:
            return None
        return float(np.linalg.norm(c[self.demo][:2] - np.asarray(xy, float))) < K5_R


# ---- observation of primc's checks ----
DONE, PRE = [], {}


def _install() -> None:
    orig_done = P._done

    def done_spy(mem, c, i, s, places, bound, verdicts):
        key = (c.index, i)
        new = key not in verdicts
        out = orig_done(mem, c, i, s, places, bound, verdicts)
        if new and key in verdicts:  # stored now: record each check of this judgement (same state, same values)
            fr = mem.frames_of(c)
            vs = [bool(P.CHECKS[name][3](mem, c, s, places, bound, **params)) for name, params in s["done"]]
            assert all(vs) == verdicts[key], (c.index, i)  # the per-check values give the stored verdict
            for (name, params), v in zip(s["done"], vs):
                DONE.append({"command": c.index, "label": c.label, "step": i, "do": s.get("do"), "role": s.get("role"),
                             "check": name, "K": DONE_K[name], "decision": len(mem.commands()),
                             "verdict": v,
                             "frames": len(fr), "t": int(fr[-1].t) if fr else None,
                             "ee": [float(v) for v in fr[-1].obs.ee_xyz] if fr else None,
                             "width": float(fr[-1].obs.gripper_width) if fr else None})
        return out

    P._done = done_spy
    for name in PRE_K:
        k, action, at, fn = P.CHECKS[name]

        def pre_spy(mem, s, bound, _fn=fn, _name=name, **params):
            v = _fn(mem, s, bound, **params)
            key = (len(mem.commands()), s.get("do"), s.get("role"), _name)
            if key not in PRE:
                b = bound.get(s.get("role"))
                PRE[key] = {"decision": key[0], "do": key[1], "role": key[2], "check": _name, "K": PRE_K[_name],
                            "verdict": bool(v), "t": int(mem.frames()[-1].t) if mem.frames() else None,
                            "est": [float(x) for x in b["xy"]] if isinstance(b, dict) and "xy" in b else None,
                            "places": {r: [float(x) for x in bb["xy"]] for r, bb in bound.items()
                                       if isinstance(bb, dict) and bb.get("cls") == "target"}}
            return v

        P.CHECKS[name] = (k, action, at, pre_spy)


# ---- scoring ----
def judge_done(task, tr: Truth, d: dict) -> dict:
    d = dict(d)
    if d["frames"] == 0:
        d["truth"] = None
        d["why_unjudged"] = "no frame recorded for the command (primc passes it by default)"
        return d
    if d["K"] == "K3":
        d["truth"] = tr.arrived(d["role"], d["ee"])
        return d
    held, objs, missing = tr.held(d["t"], d["ee"])
    d["held_objs"], d["cube_missing_in_row"] = objs, missing
    d["truth"] = held if d["K"] == "K1" else not held
    return d


def judge_pre(task, tr: Truth, p: dict) -> dict:
    p = dict(p)
    if p["K"] == "K4":
        pl = p["places"]
        p["truth"] = (all(s in pl for s in ("right", "left")) and all(
            float(np.linalg.norm(np.asarray(pl[s]) - np.asarray(tr.targets[s][0], float)[:2])) < K4_R
            for s in ("right", "left"))) if pl else None
        if not p["verdict"]:
            p["truth_note"] = "2 true targets exist in every episode"
    else:
        p["truth"] = None if p["est"] is None or p["t"] is None else tr.demo_near(p["t"], p["est"])
    return p


def tally(items, won) -> dict:
    out = {}
    for K in sorted({x["K"] for x in items}):
        xs = [x for x in items if x["K"] == K]
        j = [x for x in xs if x["truth"] is not None]
        agree = sum(x["verdict"] == x["truth"] for x in j)
        fn = [x for x in j if not x["verdict"] and x["truth"]]
        fp = [x for x in j if x["verdict"] and not x["truth"]]
        out[K] = {"judged": len(xs), "with_truth": len(j), "unjudged": len(xs) - len(j), "agree": agree,
                  "rate": None if not j else round(agree / len(j), 4), "fn_check_no_truth_yes": len(fn),
                  "fp_check_yes_truth_no": len(fp),
                  "fn_on_d1_won": sum(bool(won.get(x["ep"])) for x in fn),
                  "verdict_counts": dict(Counter(f"check={x['verdict']},truth={x['truth']}" for x in xs))}
    return out


def episode(task: str, ep: int):
    """(the dump primc is replayed on, the truth frames, the truth rows): the slot reconstruction and
    hodor_slot_replay's truth for SwingXtimes and VideoRepick; the named-bridge dump for VideoUnmaskSwap."""
    if task == "VideoUnmaskSwap":
        dump = spo.load(so.PATHS["dumps"].parent / VUS_DUMPS / f"{task}_ep{ep}.pkl")
        log = so.PATHS["logs"] / VUS_LOG.format(task=task, ep=ep)
        return dump, spo.mem_frames(dump), json.loads(gzip.open(log).read())["rows"]
    import hodor_slot_replay as H
    return (spo.slots_dump(task, ep), *H.A.load(task, ep))


def won_of(task: str) -> dict:
    if task != "VideoUnmaskSwap":
        return so.won_table(task)
    return {s["episode"]: s["success"] for s in json.load(open(so.PATHS["summary"]))[VUS_ARM] if s["task"] == task}


def run(task: str, eps) -> dict:
    won = won_of(task)
    done, pre, d_of = [], [], {}
    for ep in eps:
        DONE.clear(); PRE.clear()
        sd, frames, rows = episode(task, ep)
        spo.program_decisions(task, sd, "primc")
        tr = Truth(task, frames, rows)
        assert [int(f.t) for f in spo.mem_frames(sd)] == tr.frame_ts, (task, ep)  # memory frames = dump frames
        d_of[ep] = tr.D
        done += [dict(judge_done(task, tr, d), ep=ep, won=won.get(ep)) for d in DONE]
        pre += [dict(judge_pre(task, tr, p), ep=ep, won=won.get(ep)) for p in PRE.values()]
    n1 = tally(done, won)
    fn_cmds = {(x["ep"], x["command"]) for x in done if x["truth"] is not None and not x["verdict"] and x["truth"]}
    won_fn_decisions = sorted(c for c in fn_cmds if won.get(c[0]))
    held_dz = [dz for x in done for _, dz in x.get("held_objs", [])]
    return {
        "truth_row_offset_D": d_of,
        "done": n1,
        "n1_rate_ok": {K: (v["rate"] is not None and v["rate"] >= 0.9) for K, v in n1.items()},
        "d1_won_fn_decisions": {"count": len(won_fn_decisions), "commands": won_fn_decisions,
                                "ok": len(won_fn_decisions) <= 1},
        "held_obj_z_minus_hand_z": None if not held_dz else
        {"n": len(held_dz), "min": min(held_dz), "max": max(held_dz)},
        "cube_missing_in_row": sum(bool(x.get("cube_missing_in_row")) for x in done),
        "pre_descriptive": tally(pre, won),
        "records_done": done,
        "records_pre": pre,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="60-79")
    ap.add_argument("--out", default=str(so.ROOT / "experiments/sm_offline/n1_dev.json"))
    a = ap.parse_args()
    lo, hi = map(int, a.episodes.split("-"))
    _install()
    report = {"rules": "ai/notes/n1_done_truth.md §1; ai/plans/stage_monitor.md §1.3, §8.2. Dev set: not evidence.",
              "episodes": [lo, hi]}
    for task in TASKS:
        report[task] = run(task, range(lo, hi + 1))
    Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    for task in TASKS:
        r = report[task]
        print(task, "D", sorted(set(r["truth_row_offset_D"].values())))
        for K, v in r["done"].items():
            print(" done", K, {k: v[k] for k in v if k != "verdict_counts"}, v["verdict_counts"])
        print(" d1-won FN decisions", r["d1_won_fn_decisions"])
        print(" held obj z - hand z", r["held_obj_z_minus_hand_z"], "cube missing in row", r["cube_missing_in_row"])
        for K, v in r["pre_descriptive"].items():
            print(" pre", K, {k: v[k] for k in v if k != "verdict_counts"}, v["verdict_counts"])


if __name__ == "__main__":
    main()
