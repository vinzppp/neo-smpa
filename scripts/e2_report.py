"""E2 summary for one evaluation set: the E1 summary (reference bsg2_m), plus 97.5% CIs for the two primary
contrasts and the secondary gen_iter contrasts.

    python scripts/e2_report.py <run_dir> --manifest <manifest> --out <json>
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

from arbiter_kb.experiment_manifest import load_manifest  # noqa: E402
from scripts.common_harness_report import primary_eligible, primary_success  # noqa: E402
from scripts.confirmation_report import load_rows, stratified_ci  # noqa: E402
from scripts.e1_report import summarize  # noqa: E402

PRIMARY = [("bsg2_m", "kb_m"), ("bsg2_m", "mm_m")]
SECONDARY = [("bsg2_m", "ld_m"), ("gen_iter", "mm_m"), ("gen_iter", "bsg2_m"), ("gen_iter", "kb_m"),
             ("opus_code_m", "bsg2_m"), ("opus_code_m", "mm_m"), ("opus_code_m", "kb_m"),
             ("blind_code_m", "bsg2_m"), ("blind_code_m", "opus_code_m"), ("blind_code_m", "ld_m"),
             ("blind_code_m", "gen_iter")]
E5_PRIMARY = [("blind_code_m", "mm_m"), ("blind_code_m", "kb_m")]  # E2_PREREG.md section 9


def ci_at(values: dict, level: float, n_boot: int = 10_000, seed: int = 0) -> list[float]:
    """stratified_ci with another level (same resampling as scripts/confirmation_report.stratified_ci)."""
    groups = [np.asarray([v for (t, _), v in sorted(values.items()) if t == name], float)
              for name in sorted({t for t, _ in values})]
    rng = np.random.default_rng(seed)
    draws = np.mean(np.stack([g[rng.integers(0, len(g), (n_boot, len(g)))].mean(axis=1) for g in groups]), axis=0)
    tail = (1 - level) / 2 * 100
    return [float(np.mean([g.mean() for g in groups])), float(np.percentile(draws, tail)),
            float(np.percentile(draws, 100 - tail))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--extra-arms", default="", help="arms beyond the manifest's, e.g. blind_code_m")
    ap.add_argument("--exclude", default="", help="pairs to leave out, e.g. VideoUnmaskSwap:35,StopCube:49")
    a = ap.parse_args()
    excluded = {(t, int(e)) for t, e in (x.split(":") for x in a.exclude.split(",") if x)}
    spec, _ = load_manifest(a.manifest)
    rows = [r for r in load_rows(a.run) if (r["task"], int(r["episode"])) not in excluded]
    arms = [x for x in spec["arms"] + [y for y in a.extra_arms.split(",") if y] if any(r["arm"] == x for r in rows)]
    out = summarize(rows, arms, spec["tasks"], spec["prices_per_million"], "bsg2_m")
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[(row["task"], int(row["episode"]))][row["arm"]] = row
    complete = {k: v for k, v in by_pair.items() if all(x in v and primary_eligible(v[x]) for x in arms)}
    tests = {}
    for kind, pairs in (("primary", PRIMARY), ("e5_primary", E5_PRIMARY), ("secondary", SECONDARY)):
        for left, right in pairs:
            if left not in arms or right not in arms:
                continue
            values = {k: float(int(primary_success(v[left])) - int(primary_success(v[right])))
                      for k, v in complete.items()}
            tests[f"{left} - {right}"] = {
                "kind": kind, "n_pairs": len(values), "ci95": stratified_ci(values), "ci975": ci_at(values, 0.975),
                "left_only": sum(x > 0 for x in values.values()), "right_only": sum(x < 0 for x in values.values()),
                "by_task": {t: stratified_ci({k: x for k, x in values.items() if k[0] == t}) for t in spec["tasks"]}}
    out["tests"] = tests
    out["excluded_pairs"] = sorted(f"{t}:{e}" for t, e in excluded)
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
