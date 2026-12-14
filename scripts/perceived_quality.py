"""Perception quality of a perceived run (stress/perceived_capture.py logs), against the simulator records kept in
the same rows. No model call.

  python scripts/perceived_quality.py /root/mm/results_perceived/perception/log [--arm mem3dxd1_m] [--json OUT]

Per task, for the object kinds the d1 programs read (container, cube, target; and button for the text):
  recall      share of (row, simulator object) pairs with a perceived record of the same kind within RADIUS_PX
  false_pos   perceived records per row with no simulator object of the same kind within RADIUS_PX
  identity    for each simulator object, the share of its matched rows that carry its most frequent perceived name
              (1.0 = the tracker kept one slot on it throughout); swaps = changes of the matched name over time
A colour word counts: a simulator "red cube" matches only a perceived "red cube" or a perceived uncoloured "cube".
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

RADIUS_PX = 12.0
KINDS = ("container", "cube", "target", "button")


def kind(label: str) -> str | None:
    label = (label or "").lower()
    for k in KINDS:
        if label.endswith(k):
            return k
    return None


def compatible(gt_label: str, per_label: str) -> bool:
    if kind(gt_label) != kind(per_label):
        return False
    g, p = gt_label.split(), per_label.split()
    return len(p) == 1 or len(g) == 1 or g[0] == p[0]  # an uncoloured perceived cube may be any cube


def gt_labeller(task: str):
    """The label MEMI's text gives a simulator actor (its per-task rename first: VideoRepick's cubes are bin_<i>; a
    button's base has none). Needs MEMI (the pod); without it the recorded object_type is used."""
    try:
        from memi.plan.rollout.scene import classify_object_type
        from memi.plan.rollout.segments import _RENAMED
    except ImportError:
        return lambda g: g[0]
    rule = _RENAMED.get(task)

    def label(g):
        name = rule[0].sub(rule[1], g[1]) if rule else g[1]
        return classify_object_type(name, task) or ""
    return label


def score(log: dict, task: str = "") -> dict:
    gl = gt_labeller(task)
    hit = defaultdict(lambda: [0, 0])  # kind -> [matched, total]
    fp, n_rows = Counter(), 0
    names = defaultdict(list)  # gt actor -> matched perceived names over time
    for row in log["rows"]:
        n_rows += 1
        gt = [[gl(g), *g[1:]] for g in row["gt"]]
        gt = [g for g in gt if kind(g[0])]
        per = [p for p in row["per"] if kind(p[0])]
        used = set()
        for g in gt:
            best = None
            for j, p in enumerate(per):
                if j in used or not compatible(g[0], p[0]) or not g[2] or not p[2]:
                    continue
                d = math.dist(g[2], p[2])
                if d <= RADIUS_PX and (best is None or d < best[0]):
                    best = (d, j)
            k = kind(g[0])
            hit[k][1] += 1
            if best is not None:
                used.add(best[1])
                hit[k][0] += 1
                names[g[1]].append(per[best[1]][1])
        for j, p in enumerate(per):
            if j not in used and not any(compatible(g[0], p[0]) and g[2] and p[2] and math.dist(g[2], p[2]) <= RADIUS_PX
                                         for g in gt):
                fp[kind(p[0])] += 1
    ident, swaps = [], 0
    for seq in names.values():
        if len(seq) >= 3:
            ident.append(Counter(seq).most_common(1)[0][1] / len(seq))
            swaps += sum(a != b for a, b in zip(seq, seq[1:]))
    return {"rows": n_rows,
            "recall": {k: round(m / t, 3) for k, (m, t) in hit.items() if t},
            "gt_objects": {k: t for k, (_, t) in hit.items()},
            "false_pos_per_row": {k: round(v / max(n_rows, 1), 3) for k, v in fp.items()},
            "identity": round(sum(ident) / len(ident), 3) if ident else None, "swaps": swaps,
            "s_per_frame": log.get("s_per_frame"), "frames": log.get("frames"), "demo_cache": log.get("demo_cache")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logdir", type=Path)
    ap.add_argument("--arm", default="")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = {}
    for f in sorted(a.logdir.glob(f"*_{a.arm}*.json.gz" if a.arm else "*.json.gz")):
        with gzip.open(f, "rt") as fh:
            out[f.name.replace(".json.gz", "")] = score(json.load(fh), f.name.split("_ep")[0])
    by_task = defaultdict(list)
    for name, s in out.items():
        by_task[name.split("_ep")[0]].append(s)
    for task, rows in sorted(by_task.items()):
        rec = defaultdict(list)
        for s in rows:
            for k, v in s["recall"].items():
                rec[k].append(v)
        ident = [s["identity"] for s in rows if s["identity"] is not None]
        print(f"{task:16s} n={len(rows):3d} recall " + " ".join(f"{k}={sum(v) / len(v):.2f}" for k, v in sorted(rec.items()))
              + f"  identity={sum(ident) / len(ident) if ident else float('nan'):.2f}"
              + f"  swaps/ep={sum(s['swaps'] for s in rows) / len(rows):.1f}"
              + f"  s/frame={sum(s['s_per_frame'] or 0 for s in rows) / len(rows):.2f}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
