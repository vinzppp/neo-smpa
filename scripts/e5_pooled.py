"""E5: three independent blind designs on validation 35-49, each and pooled (E2_PREREG.md section 10).

    python scripts/e5_pooled.py RUN_DIR [--exclude Task:ep,...] [--out JSON]

RUN_DIR holds the rows of every arm (rglob result.json). Pooled = the mean success of the three designs per
(task, episode) pair; contrasts are paired differences with the task-stratified bootstrap of E2.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.common_harness_report import primary_eligible, primary_success  # noqa: E402
from scripts.confirmation_report import load_rows, stratified_ci  # noqa: E402
from scripts.e2_report import ci_at  # noqa: E402

DESIGNS = ["blind_code_m", "blind_code_m_b", "blind_code_m_c"]
REFS = ["mm_m", "kb_m", "bsg2_m", "opus_code_m", "ld_m"]
TASKS = ["RouteStick", "SwingXtimes", "VideoUnmaskSwap", "StopCube", "VideoRepick"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    excluded = {(t, int(e)) for t, e in (x.split(":") for x in a.exclude.split(",") if x)}
    by_pair = defaultdict(dict)
    for r in load_rows(a.run):
        key = (r["task"], int(r["episode"]))
        if key not in excluded:
            by_pair[key][r["arm"]] = r
    arms = DESIGNS + REFS
    complete = {k: v for k, v in by_pair.items() if all(x in v and primary_eligible(v[x]) for x in arms)}
    s = {k: {x: float(primary_success(v[x])) for x in arms} for k, v in complete.items()}
    for v in s.values():
        v["pooled"] = float(np.mean([v[d] for d in DESIGNS]))
    out = {"n_pairs": len(s), "excluded_pairs": sorted(f"{t}:{e}" for t, e in excluded),
           "success": {x: {"total": sum(v[x] for v in s.values()),
                           "by_task": {t: sum(v[x] for k, v in s.items() if k[0] == t) for t in TASKS}}
                       for x in arms + ["pooled"]},
           "contrasts": {}}
    totals = [out["success"][d]["total"] / len(s) for d in DESIGNS]
    out["spread"] = {"rates": totals, "min": min(totals), "max": max(totals), "sd": float(np.std(totals, ddof=1))}
    for left in DESIGNS + ["pooled"]:
        for right in REFS:
            values = {k: v[left] - v[right] for k, v in s.items()}
            out["contrasts"][f"{left} - {right}"] = {
                "ci95": stratified_ci(values), "ci975": ci_at(values, 0.975),
                "by_task": {t: stratified_ci({k: x for k, x in values.items() if k[0] == t}) for t in TASKS}}
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
