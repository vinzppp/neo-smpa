"""Check the scorer's snap model (side_at) against where the hand actually went (robot state is exact).

For every "move to the top of the target" decision in SwingXtimes 60-79 (dump_direct_v2) followed by frames, compare
side_at(point) with the true target nearest to the hand at the last frame before the next decision (xy).
    python scripts/sm_snapcheck.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import sm_offline as S  # noqa: E402

agree, disagree, far = 0, [], 0
for ep in range(60, 80):
    goal, frames, dec, rows = S.load("SwingXtimes", ep)
    tt = S.truth_targets(rows[frames[0].t])
    for j, (n, lab, pt, menu) in enumerate(dec):
        if lab != S.label(menu, "top", "target") or pt is None:
            continue
        end = dec[j + 1][0] if j + 1 < len(dec) else len(frames)
        if end <= n:
            continue
        ee = np.asarray(frames[end - 1].ee_xyz, float)[:2]
        d = {s: float(np.linalg.norm(ee - tt[s][0])) for s in tt}
        went = min(d, key=d.get)
        if d[went] > 0.05:
            far += 1
            continue
        if S.side_at(pt, tt) == went:
            agree += 1
        else:
            disagree.append((ep, j, pt, went, round(d[went], 3)))
print(f"agree {agree}, disagree {len(disagree)}, hand not within 0.05 m of a target {far}")
for x in disagree:
    print("  ", x)
