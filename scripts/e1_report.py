"""E1 (exploratory) summary: per-task success per arm, paired differences with task-stratified bootstrap intervals,
calls, tokens and cost per arm.

    python scripts/e1_report.py results/e1/<run_id> --manifest experiments/e1_task_view_v1.json --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arbiter_kb.experiment_manifest import load_manifest  # noqa: E402
from scripts.common_harness_report import dollars, primary_eligible, primary_success, terminal_status  # noqa: E402
from scripts.confirmation_report import load_rows, stratified_ci  # noqa: E402


def summarize(rows: list[dict], arms: list[str], tasks: list[str], prices: dict, reference: str = "bsg2_m") -> dict:
    by_pair: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_pair[(row["task"], int(row["episode"]))][row["arm"]] = row
    complete = {k: v for k, v in by_pair.items() if all(a in v and primary_eligible(v[a]) for a in arms)}
    per_arm = {}
    for arm in arms:
        cells = [v[arm] for v in complete.values()]
        log = [c for r in cells for c in ((r.get("policy") or {}).get("log") or [])]
        per_arm[arm] = {
            "success_by_task": {t: sum(primary_success(v[arm]) for (task, _), v in complete.items() if task == t)
                                for t in tasks},
            "success": sum(primary_success(r) for r in cells), "n": len(cells),
            "calls": len(log), "calls_by_kind": dict(Counter(c.get("kind") for c in log)),
            "input_tokens": sum(int(((r.get("policy") or {}).get("usage") or {}).get("input_tokens", 0)) for r in cells),
            "output_tokens": sum(int(((r.get("policy") or {}).get("usage") or {}).get("output_tokens", 0))
                                 for r in cells),
            "cost_usd": round(sum(dollars(r, prices) for r in cells), 6),
            "terminal": dict(Counter(terminal_status(r) for r in cells)),
        }
    n_by_task = {t: sum(task == t for task, _ in complete) for t in tasks}
    contrasts = {}
    for other in arms:
        if other == reference or reference not in arms:
            continue
        values = {k: float(int(primary_success(v[reference])) - int(primary_success(v[other])))
                  for k, v in complete.items()}
        contrasts[f"{reference} - {other}"] = {
            "estimate_ci95": stratified_ci(values), "n_pairs": len(values),
            "left_only": sum(x > 0 for x in values.values()), "right_only": sum(x < 0 for x in values.values()),
            "by_task": {t: stratified_ci({k: x for k, x in values.items() if k[0] == t}) for t in tasks},
        }
    incomplete = sorted(f"{t} ep{e}" for (t, e), v in by_pair.items() if (t, e) not in complete)
    return {"arms": per_arm, "n_by_task": n_by_task, "contrasts": contrasts, "incomplete_pairs": incomplete,
            "all_rows_cost_usd": round(sum(dollars(r, prices) for r in rows), 6)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--manifest", type=Path, default=ROOT / "experiments/e1_task_view_v1.json")
    ap.add_argument("--reference", default="bsg2_m")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    spec, _ = load_manifest(a.manifest)
    rows = load_rows(a.run)
    arms = [x for x in spec["arms"] if any(r["arm"] == x for r in rows)]
    out = summarize(rows, arms, spec["tasks"], spec["prices_per_million"], a.reference)
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
