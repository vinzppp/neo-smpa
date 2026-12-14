"""Do the VideoRepick offline cards change when the truth row is aligned to the memory frame by content?

scripts/sm_offline_vr.py scores a pick with the log row `rows[frames[nf - 1].t]`, i.e. log row index = memory frame
index. The dump can skip log rows (VideoRepick 68: 36 demo rows never fed), so that row can be from another moment.
This script reruns sm_offline_vr.run_episode unchanged, except that the rows are re-keyed so that rows[f.t] is the log
row aligned to frame f by content (arch_review_idswitch.align). CPU only; no model, no simulator.

    PYTHONPATH=$PWD python scripts/arch_review_vr_realign.py > experiments/sm_offline/realign_repick.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_review_idswitch as A  # noqa: E402
import sm_offline_vr as V  # noqa: E402

VARIANTS = {  # name in the stored results file -> run_episode arguments (follow, project, joint, support)
    "anchor_follow": (True, False, False, False),
    "anchor_follow_project": (True, True, False, False),
    "anchor_follow_project_support": (True, True, False, True),
    "joint_v2": (True, False, True, True),
}
orig_load = V.load


def aligned_load(ep: int):
    goal, frames, decisions, rows = orig_load(ep)
    log_rows = [rows[t] for t in sorted(rows)]
    idx = A.align(frames, log_rows)
    out = dict(rows)
    moved = 0
    for f, r in zip(frames, idx):
        if r is not None:
            moved += r != f.t
            out[f.t] = log_rows[r]
    aligned_load.moved[ep] = (moved, len(frames))
    return goal, frames, decisions, out


aligned_load.moved = {}


def report(res: list[dict]) -> dict:
    won, lost = [r for r in res if r["won"]], [r for r in res if r["won"] is False]
    return {"lost_rescued": [r["episode"] for r in lost if r["sm_right_at_first_error"]],
            "lost_not_rescued": [r["episode"] for r in lost if r["first_d1_error"] is not None
                                 and not r["sm_right_at_first_error"]],
            "lost_no_decision_to_score": [r["episode"] for r in lost if r["first_d1_error"] is None],
            "won_harmed": [r["episode"] for r in won if r["harm"]],
            "won_with_d1_disagreement": [r["episode"] for r in won if r["first_d1_error"] is not None]}


def main() -> None:
    summary = V.won_table("VideoRepick")
    out = {}
    for name, (follow, project, joint, support) in VARIANTS.items():
        rows = {}
        for mode, loader in (("index", orig_load), ("aligned", aligned_load)):
            V.load = loader
            res = [dict(V.run_episode(ep, follow, project, joint, support), won=summary.get(ep)) for ep in range(60, 80)]
            rows[mode] = report(res)
            rows[mode + "_first_error"] = {r["episode"]: r["first_d1_error"] for r in res}
        V.load = orig_load
        stored = json.load(open(V.ROOT / f"experiments/sm_offline/results_repick_{name}.json"))["report"]
        out[name] = {"stored": {k: stored.get(k) for k in ("lost_rescued", "lost_not_rescued", "won_harmed")}, **rows}
        print(name)
        for mode in ("index", "aligned"):
            print(f"  {mode:8s}", json.dumps(rows[mode]))
        diff = {e: (rows["index_first_error"][e], rows["aligned_first_error"][e]) for e in range(60, 80)
                if rows["index_first_error"][e] != rows["aligned_first_error"][e]}
        print("  first d1 error decision differs (index, aligned):", diff)
    print("rows moved by alignment (moved, frames):", aligned_load.moved)
    (V.ROOT / "experiments/sm_offline/realign_repick.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
