"""Card 4 table: per task and radius, episodes whose recorded prefix is right for d1 vs for the machine.

A machine is "right on the shared prefix" if it agrees with the reference at every decision up to and including
d1's first error (or at every decision when d1 has none). d1 is right if it has no error. Reads the result files.
    python scripts/sm_nosnap_table.py
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "experiments/sm_offline"
RUNS = [("SwingXtimes", "results_swing_ontable"), ("VideoRepick", "results_repick_anchor_follow_project")]
for task, stem in RUNS:
    for suf in ["", "_nosnap20", "_nosnap10", "_nosnap5"]:
        eps = json.load(open(D / f"{stem}{suf}.json"))["episodes"]
        scored = [e for e in eps if e["decisions"] > 1 or e["first_d1_error"] is not None]
        d1 = sum(e["first_d1_error"] is None for e in scored)
        sm = sum(all(o["sm"] == o["ref"] for o in (e["rows"] if e["first_d1_error"] is None
                                                     else e["rows"][:e["first_d1_error"] + 1])) for e in scored)
        print(f"{task:12s} {suf or 'snap':10s} scored {len(scored)}  d1 right {d1}  machine right {sm}")
