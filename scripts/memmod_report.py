"""memmod d1 evaluation report (experiments/memmod_design/PREREG.md, section Evaluation).

    python scripts/memmod_report.py EVAL_RUN_DIR [BSG_RUN_DIR] [--io IO_RUN_DIR] [--out JSON]

Successes per arm and task; mem3xd1_m minus the mean of E5's three blind designs and minus each design, paired by
(task, episode) with the task-stratified bootstrap of E2 (10,000 resamples, seed 0, as scripts/e5_pooled.py);
mem3dxd1_m with and without controller fallbacks; how often mem3xd1_m's controller did what NEXT said; program
exceptions and infrastructure errors per arm; the BSG ablation on VideoUnmaskSwap if its run is given.
A pair enters a contrast only if both of its rows are primary-eligible (infrastructure errors are excluded pairwise).
--io adds the instruction-only control (PREREG.md): its arms next to the others, d1 minus io, io minus the mean of
the blind designs, io minus iol, and for each io arm how often the controller followed NEXT and how often NEXT was null.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.common_harness_report import primary_eligible, primary_success  # noqa: E402
from scripts.confirmation_report import load_rows, stratified_ci  # noqa: E402

MAIN, DIRECT = "mem3xd1_m", "mem3dxd1_m"
DESIGNS = ["blind_code_m", "blind_code_m_b", "blind_code_m_c"]
BSG = [MAIN, "mem3sxd1_m", "mem3nxd1_m"]
IO, IOL = "mem3xior0_m", "mem3xiolr0_m"
TASKS = ["RouteStick", "SwingXtimes", "VideoUnmaskSwap", "StopCube", "VideoRepick"]


def table(rows: list[dict], arms: list[str], tasks: list[str]) -> dict:
    out = {}
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm]
        out[arm] = {t: [sum(primary_success(r) for r in mine if r["task"] == t and primary_eligible(r)),
                        sum(primary_eligible(r) for r in mine if r["task"] == t)] for t in tasks}
        out[arm]["total"] = [sum(v[0] for v in out[arm].values()), sum(v[1] for v in out[arm].values())]
    return out


def contrast(by_pair: dict, left: str, right) -> dict:
    """left minus right (an arm, or a list of arms whose mean is taken) over pairs where all rows are eligible."""
    rights = right if isinstance(right, list) else [right]
    values = {}
    for key, arms in by_pair.items():
        if all(a in arms and primary_eligible(arms[a]) for a in [left, *rights]):
            values[key] = float(primary_success(arms[left])) - float(np.mean([primary_success(arms[a]) for a in rights]))
    return {"n_pairs": len(values), "ci95": stratified_ci(values),
            "by_task": {t: stratified_ci({k: v for k, v in values.items() if k[0] == t}) for t in TASKS}}


def calls(row: dict) -> list[dict]:
    return [c for c in ((row.get("policy") or {}).get("log") or []) if isinstance(c, dict) and c.get("kind") == "decide"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("bsg", type=Path, nargs="?")
    ap.add_argument("--io", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows = load_rows(a.run)
    arms = [MAIN, DIRECT, *DESIGNS]
    if a.io:
        rows += load_rows(a.io)
        arms += [IO, IOL]
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[(r["task"], int(r["episode"]))][r["arm"]] = r
    out = {"rows": len(rows), "rows_per_arm": dict(Counter(r["arm"] for r in rows)),
           "success": table(rows, arms, TASKS)}

    out["contrasts"] = {f"{MAIN} - mean(blind designs)": contrast(by_pair, MAIN, DESIGNS),
                        **{f"{MAIN} - {d}": contrast(by_pair, MAIN, d) for d in DESIGNS}}

    direct = [r for r in rows if r["arm"] == DIRECT and primary_eligible(r)]
    clean = [r for r in direct if not any(c.get("fallback") is True for c in calls(r))]
    out[DIRECT] = {"success": [sum(map(primary_success, direct)), len(direct)],
                   "episodes_with_fallback": len(direct) - len(clean),
                   "success_without_fallback": [sum(map(primary_success, clean)), len(clean)]}

    followed = Counter(json.dumps(c.get("followed")) for r in rows if r["arm"] == MAIN for c in calls(r))
    n = sum(followed.values())
    out[f"{MAIN} followed"] = {k: [v, round(v / n, 3) if n else None] for k, v in sorted(followed.items())}
    if a.io:
        out["io_contrasts"] = {f"{MAIN} - {IO}": contrast(by_pair, MAIN, IO),
                               f"{IO} - mean(blind designs)": contrast(by_pair, IO, DESIGNS),
                               f"{IO} - {IOL}": contrast(by_pair, IO, IOL)}
        for arm in (IO, IOL):
            mine = [c for r in rows if r["arm"] == arm for c in calls(r)]
            f = Counter(json.dumps(c.get("followed")) for c in mine)
            null = sum(c.get("next") is None for c in mine)
            out[f"{arm} followed"] = {k: [v, round(v / len(mine), 3)] for k, v in sorted(f.items())}
            out[f"{arm} next_null"] = [null, len(mine), round(null / len(mine), 3) if mine else None]

    out["episodes_with_memory_errors"] = {
        arm: sum(bool((r.get("policy") or {}).get("memory_errors")) for r in rows if r["arm"] == arm) for arm in arms}
    out["infrastructure_errors"] = {
        arm: {"not_eligible": sum(not primary_eligible(r) for r in rows if r["arm"] == arm),
              "outcomes": dict(Counter(r.get("outcome") for r in rows if r["arm"] == arm))} for arm in arms}

    if a.bsg:
        brows = [r for r in load_rows(a.bsg) if r["task"] == "VideoUnmaskSwap"]
        brows += [r for r in rows if r["arm"] == MAIN and r["task"] == "VideoUnmaskSwap"]
        out["bsg_ablation_VideoUnmaskSwap"] = {
            "success": {arm: v["VideoUnmaskSwap"] for arm, v in table(brows, BSG, ["VideoUnmaskSwap"]).items()},
            "infrastructure_errors": {arm: sum(not primary_eligible(r) for r in brows if r["arm"] == arm) for arm in BSG}}
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
