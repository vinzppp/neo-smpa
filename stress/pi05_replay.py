"""Offline check of the per-chunk step tables against the simulator's own subgoals (no simulator, no pi0.5).

Input: a run of pi05_episode with PI05_SUBGOAL=oracle and PI05_FRAMES_DIR set: pi0.5 followed the simulator's
sentences, the frames the memory was fed are in <frames>/<Task>_ep<N>.pkl and the sentence of every chunk is in the
episode's result.json. Here the same frames are fed to a fresh memory 16 at a time, and after each chunk the step
table (mode --programs, `stream`) is asked as pi05_episode asks it. The arm's path is the recorded one, so the
comparison holds only up to the first chunk at which our sentence differs from the simulator's in kind (the pixel in
`<y, x>` is ignored); from there on the real arm would have gone elsewhere.

usage: pi05_replay.py <frames dir> <out dir with result.json files> [--programs rcis]
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arbiter_kb.memmod import replay as R  # noqa: E402
from pi05_episode import Sentences  # noqa: E402
from pi05_subgoal import Translator, step_of  # noqa: E402


def kind(sentence) -> str:
    return re.sub(r"<[^>]*>", "<>", str(sentence))


def oracle_chunks(result: dict) -> list[tuple[str, int]]:
    """The simulator's sentence and the number of frames of every chunk of the recorded episode, in order."""
    return [(c["subgoal"], c["rows"]) for d in result["decisions"] for c in d.get("chunks") or []]


def replay(dump: dict, result: dict, programs: str) -> list[dict]:
    memory = R.make(dump["task"], programs=programs)
    n = sum(dump["captured"])
    frames, menu = dump["frames"], dump["menu"]
    memory.reset(dump["meta"])
    memory.feed(frames[:len(frames) - n])
    sentences, rows, at = Sentences(Translator(dump["task"], result["goal"])), [], len(frames) - n
    for k, (want, size) in enumerate(oracle_chunks(result)):
        memory.set_menu(menu)
        nxt = R.next_of(memory.text())
        cmd = None if nxt is None else {"choice": nxt[0], "point": nxt[1]}
        memory.chose(cmd, menu)
        view = memory.last_view
        action = "" if cmd is None else next((str(o["action"]) for o in menu if o["label"] == cmd["choice"]), "")
        button = next((p for p in (memory.mem.pixel(o) for o in memory.mem.objects(cls="button")) if p), None)
        ours = sentences.next(cmd, view, action, button)
        rows.append({"chunk": k, "step": step_of(getattr(view, "state", None)), "ours": ours, "oracle": want,
                     "same": ours is not None and kind(ours) == kind(want), "why": getattr(view, "why", "")})
        memory.feed(frames[at:at + size])
        at += size
        if cmd is not None:
            memory.executed("executed", "ongoing")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--programs", default="rcis")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    results = {}
    for path in Path(a.out).rglob("result.json"):
        r = json.loads(path.read_text())
        if (r["task"], r["episode"]) in results:
            raise SystemExit(f"two results for {r['task']} episode {r['episode']} under {a.out}")
        results[(r["task"], r["episode"])] = r
    total = same = 0
    for path in sorted(Path(a.frames).glob("*.pkl")):
        dump = pickle.loads(path.read_bytes())
        rows = replay(dump, results[(dump["task"], dump["episode"])], a.programs)
        first = next((r["chunk"] for r in rows if not r["same"]), None)
        valid = rows if first is None else rows[:first + 1]
        total, same = total + len(valid), same + sum(r["same"] for r in valid)
        print(f"{dump['task']} ep{dump['episode']}: {len(rows)} chunks, first difference at chunk {first}")
        if first is not None:
            r = rows[first]
            print(f"   step {r['step']} ({r['why']}): ours {r['ours']!r} | simulator {r['oracle']!r}")
        if a.verbose:
            for r in rows:
                print(f"   {r['chunk']:3d} step {r['step']} {'=' if r['same'] else 'X'} {kind(r['ours'])} | {kind(r['oracle'])}")
    print(f"chunks compared (up to and including each episode's first difference): {total}, same kind: {same}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
