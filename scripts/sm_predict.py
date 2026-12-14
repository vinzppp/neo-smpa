"""Card 7 (A5): mismatch between the memory's expected end point and where the hand actually went (exact state).

    PYTHONPATH=$PWD python scripts/sm_predict.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm_offline as S  # noqa: E402
import sm_offline_vr as V  # noqa: E402

MISMATCH_M = 0.08
D = Path(__file__).resolve().parents[1] / "experiments/sm_offline"


def referent(frame, point):
    """Perceived xyz (xy) of the detection whose pixel is nearest d1's point [y, x]."""
    ds = [(np.linalg.norm(np.array([o.uv[1], o.uv[0]]) - np.asarray(point, float)), np.asarray(o.xyz, float)[:2])
          for o in frame.objects.values() if o.visible and o.uv is not None and o.xyz is not None]
    return min(ds, key=lambda x: x[0])[1] if ds else None


def run(task, loader, eps, results, kind):
    first = {e["episode"]: e["first_d1_error"] for e in json.load(open(D / results))["episodes"]}
    won = {e["episode"]: e["won"] for e in json.load(open(D / results))["episodes"]}
    out = {}
    for ep in eps:
        goal, frames, dec, rows = loader(ep)
        mism = []
        for j, (n, lab, pt, menu) in enumerate(dec):
            if pt is None or lab != (S.label(menu, "top", "target") if kind == "move" else S.label(menu, "pick")):
                continue
            end = dec[j + 1][0] if j + 1 < len(dec) else len(frames)
            if end <= n:
                continue
            ref = referent(frames[n - 1], pt)
            if ref is None:
                continue
            if kind == "move":
                hand = np.asarray(frames[end - 1].ee_xyz, float)[:2]
            else:
                cl = [f for f in frames[n:end] if S.GRIP_CLOSED[0] < f.gripper_width < S.GRIP_CLOSED[1]]
                if not cl:
                    continue
                hand = np.asarray(cl[0].ee_xyz, float)[:2]
            if np.linalg.norm(hand - ref) > MISMATCH_M:
                mism.append(j)
        out[ep] = {"won": won[ep], "first_error": first[ep], "mismatch": mism}
    lost = {e: v for e, v in out.items() if v["won"] is False and v["first_error"] is not None}
    caught = [e for e, v in lost.items() if any(m <= v["first_error"] + 1 for m in v["mismatch"])]
    early = [e for e, v in lost.items() if any(m < v["first_error"] for m in v["mismatch"])]
    fa = [e for e, v in out.items() if v["won"] and v["mismatch"]]
    print(f"{task}: lost with a first error {len(lost)}, caught (<= first error + 1) {len(caught)} {caught}, "
          f"mismatch before the first error {early}; won with a false alarm {len(fa)}/9 {fa}")
    return out


res = {"SwingXtimes": run("SwingXtimes", lambda ep: S.load("SwingXtimes", ep), range(60, 80),
                          "results_swing_ontable.json", "move"),
       "VideoRepick": run("VideoRepick", V.load, range(60, 80), "results_repick_anchor_follow_project.json", "pick")}
(D / "predict_mismatch.json").write_text(json.dumps(res, indent=1, default=str))
