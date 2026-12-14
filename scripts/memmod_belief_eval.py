"""Offline comparison of belief providers behind memmod's belief("Inside", cube) (design step 4; no model call).

For every episode of a source (VideoUnmaskSwap traces with ground truth), the frames go through the memory module
once per provider; at the last frame the reference task program's NEXT (which container to pick for the first
target cube) and every cube's belief are scored against the truth.

  python scripts/memmod_belief_eval.py --source perceived --split test            # 90 held-out HODOR traces
  python scripts/memmod_belief_eval.py --source perceived --split test --raw      # without identity re-linking
  python scripts/memmod_belief_eval.py --source synthetic --split train

Columns: top-1 = share of cubes whose most likely container is the true one; silent = wrong with confidence >= tau;
unsure = confidence < tau; NEXT ok = the task program's recommended container is the first target's true container;
flagged = share of wrong NEXTs that carry the UNCERTAIN line (the low-confidence guard caught them).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arbiter_kb.memmod import MemoryModule  # noqa: E402
from arbiter_kb.memmod.replay import next_of  # noqa: E402
from arbiter_kb.params import Params  # noqa: E402

MENU = [{"label": "a", "action": "pick up the container", "need_parameter": True},
        {"label": "b", "action": "put down the container", "need_parameter": False}]


def source(name: str, raw: bool):
    if name == "synthetic":
        from arbiter_kb.sources.synthetic import SyntheticSource

        return SyntheticSource()
    from arbiter_kb.sources.perceived import PerceivedSource

    return PerceivedSource(r=0.08, dz=0.01, relinked=not raw)  # occlusion step as chosen on G train (perceived_qa.py)


def truths(src, ep: int) -> tuple[list[str], dict]:
    """(target cubes in order, {cube id: acceptable container ids}) in the ids the memory sees."""
    if hasattr(src, "ground_truth"):
        gt = src.ground_truth(ep)
        return list(gt.targets), {c: [b] for c, b in gt.cube_to_bin.items()}
    sys.path.insert(0, str(ROOT / "scripts"))
    from perceived_qa import truth  # truth in perceived ids; None where the true container has no track at the end

    d = src.load(ep)
    t = truth(d)
    cubes = {f"cube_{k[3:]}": v for k, v in t.items() if k.startswith("q1_") and v}
    first = f"cube_{d['meta']['colors'][0]}"
    return ([first] if first in cubes else []), cubes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="perceived", choices=["perceived", "synthetic"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--raw", action="store_true", help="perceived: tracker ids as they are (no re-linking)")
    ap.add_argument("--providers", default="bsg,simple")
    ap.add_argument("--programs", default="ref")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--params", default=str(ROOT / "params.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    params, src = Params.load(Path(a.params)), source(a.source, a.raw)
    if a.split == "test" and a.source == "perceived":
        print("note: the perceived test half (episodes 10-19 of each setting) was already read by the October audit")
    rows = {p: {"cubes": 0, "top1": 0, "silent": 0, "unsure": 0, "episodes": 0, "next_ok": 0, "next_wrong": 0,
                "flagged": 0} for p in a.providers.split(",")}
    for ep in src.episodes(a.split):
        meta, frames = src.meta(ep), list(src.frames(ep))
        targets, truth_of = truths(src, ep)
        for name, r in rows.items():
            m = MemoryModule(params, "VideoUnmaskSwap", programs=a.programs, belief=name, tau=a.tau)
            m.reset(meta)
            m.set_menu(MENU)
            m.feed(frames)
            for cube, truth in truth_of.items():
                ans = m.mem.belief("Inside", cube)
                r["cubes"] += 1
                r["top1"] += ans.value in truth
                r["silent"] += ans.value not in truth and ans.conf >= a.tau
                r["unsure"] += ans.conf < a.tau
            if not targets:
                continue
            text = m.text()
            nxt = next_of(text)
            picked = m.mem.object_at(nxt[1]) if nxt and nxt[1] else None
            ok = picked in truth_of[targets[0]]
            r["episodes"] += 1
            r["next_ok"] += ok
            r["next_wrong"] += not ok
            r["flagged"] += (not ok) and ("UNCERTAIN" in text or nxt is None)
    print(f"{a.source} {a.split}" + (" raw ids" if a.raw else "") + f", tau {a.tau}, programs {a.programs}")
    print(f"{'provider':8s} {'cubes':>5s} {'top-1':>7s} {'silent':>7s} {'unsure':>7s} {'episodes':>8s} {'NEXT ok':>8s} "
          f"{'flagged':>9s}")
    for name, r in rows.items():
        c, e = max(1, r["cubes"]), max(1, r["episodes"])
        print(f"{name:8s} {r['cubes']:5d} {r['top1'] / c:7.1%} {r['silent'] / c:7.1%} {r['unsure'] / c:7.1%} "
              f"{r['episodes']:8d} {r['next_ok'] / e:8.1%} {r['flagged']:4d}/{r['next_wrong']:<4d}")
    if a.out:
        Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
