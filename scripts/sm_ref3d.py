"""Card 5: xy error of the machine's object reference (3D) vs the right truth object, on the shared prefix.

    PYTHONPATH=$PWD python scripts/sm_ref3d.py
"""
import sys
from pathlib import Path

import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm_offline as S  # noqa: E402
import sm_offline_vr as V  # noqa: E402

INSIDE = 0.02
D = Path(__file__).resolve().parents[1] / "experiments/sm_offline"
FIRST = {t: {e["episode"]: e["first_d1_error"] for e in json.load(open(D / f))["episodes"]}
         for t, f in [("sw", "results_swing_ontable.json"), ("vr", "results_repick_anchor_follow_project.json")]}


def summary(name, errs):
    e = np.array([x[0] for x in errs]); r = np.array([x[0] / x[1] for x in errs])
    print(f"{name:34s} n {len(e):3d}  inside {np.mean(e <= INSIDE):.2f}  median err {np.median(e):.3f} m  "
          f"p90 {np.percentile(e, 90):.3f} m  ratio>0.5 {int(np.sum(r > 0.5))}")


# SwingXtimes: committed target xy for the side the machine moves to; truth target xy of that side
sw = []
for ep in range(60, 80):
    if ep == 73:
        continue
    goal, frames, dec, rows = S.load("SwingXtimes", ep)
    tt = S.truth_targets(rows[frames[0].t])
    m, k = S.SwingMachine(S.repeats(goal)), 0
    last = FIRST["sw"][ep] if FIRST["sw"][ep] is not None else len(dec) - 1
    for n, lab, pt, menu in dec[:last + 1]:
        while k < n:
            m.step(frames[k]); k += 1
        if m.targets is None and m.state in ("go_right", "go_left"):
            m.targets = S.ontable_targets(frames[:n])
        if m.state in ("go_right", "go_left") and m.targets is not None:
            side = "right" if m.state == "go_right" else "left"
            other = "left" if side == "right" else "right"
            p = m.targets[side][0]
            sw.append((float(np.linalg.norm(p - tt[side][0])), float(np.linalg.norm(p - tt[other][0]))))
summary("SwingXtimes machine (ontable)", sw)

# VideoRepick: machine estimate xy at pick decisions vs the demo cube truth xy at that row
vr = []
for ep in range(60, 80):
    goal, frames, dec, rows = V.load(ep)
    tgt = V.demo_cube(rows)
    m, k, R = V.RepickMachine(V.repeats(goal), True, True), 0, V.frame_rows(rows, frames)
    last = FIRST["vr"][ep] if FIRST["vr"][ep] is not None else len(dec) - 1
    for n, lab, pt, menu in dec[:last + 1]:
        while k < n:
            m.step(frames[k]); k += 1
        if m.state in ("watch", "pick") and m.est is not None:
            row = R[int(frames[n - 1].t)]
            cs = {g[1]: np.asarray(g[3][:2], float) for g in row["gt"] if V.is_cube(g[0])}
            if tgt in cs:
                others = [np.linalg.norm(m.est - v) for c, v in cs.items() if c != tgt]
                vr.append((float(np.linalg.norm(m.est - cs[tgt])), float(min(others))))
summary("VideoRepick machine (anchor+follow)", vr)
