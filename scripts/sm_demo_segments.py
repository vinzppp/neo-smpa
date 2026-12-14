"""Card 8 (A7): demo step types from gripper events vs the dataset's simple subgoals.

    PYTHONPATH=$PWD python scripts/sm_demo_segments.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from arbiter_kb.sources import lerobot as L

R = Path(__file__).resolve().parents[1] / "../../data/robomme_lerobot/npz"


def kind(text: str) -> str:
    t = text.lower()
    if "pick" in t:
        return "pick"
    if any(w in t for w in ("put", "drop", "place")):
        return "put"
    return "other"


def events_v2(w):
    """POST HOC variant (after the card-8 run was read): a closing that ends below 0.01 m (closed on nothing) is a
    press ("other"), not a pick; its opening is not a put. Uses the machine's existing GRIP_CLOSED band."""
    out, t, closed = [], 1, False
    while t < len(w):
        if not closed and w[t] < 0.07 <= w[t - 1]:
            s = t
            while t < len(w) and w[t] < 0.07:
                t += 1
            out.append("pick" if np.median(w[s:t]) > 0.01 else "other")
            if out[-1] == "pick" and t < len(w):
                out.append("put")
            continue
        t += 1
    return out


V2 = "--v2" in sys.argv
for task in ("VideoRepick", "VideoPlaceOrder"):
    ok, n, misses = 0, 0, Counter()
    for p in sorted(R.glob(f"{task}_*.npz")):
        ep = L.load(p)
        dm = np.asarray(ep["demo"], bool)
        if not dm.any():
            continue
        n += 1
        w = ep["width"][dm]
        pred = events_v2(w) if V2 else \
            ["pick" if w[t] < 0.07 else "put" for t in range(1, len(w)) if (w[t] < 0.07) != (w[t - 1] < 0.07)]
        true = [kind(s) for a, b, s in L.segments(ep["simple"]) if dm[a] and s.lower() != "static"]
        if pred == true:
            ok += 1
        else:
            misses[(tuple(pred), tuple(true))] += 1
    print(f"{task}: demos {n}, step sequence matches {ok} ({ok / max(n, 1):.0%})")
    for k, v in misses.most_common(3):
        print(f"   miss x{v}: events {k[0]} vs subgoals {k[1]}")
