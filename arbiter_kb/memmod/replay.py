"""Offline replay of recorded episodes, and the raw-trace probe. No simulator, no model call.

A dump is {"task", "meta", "record"} with record items ("feed", frames), ("menu", menu), ("chose", command, menu),
("executed", result, status), ("text", text): the format bsg2_memory.enable_dump (BSG2_DUMP) and
memmod.module (MEMMOD_DUMP) both write. A replay feeds the same calls to another memory and collects the text it
would have shown at each decision. The commands are the recorded ones, so a replay answers "given this history, what
would this memory have said", not "what would have happened": it is a debugging tool, not an evaluation.
Texts are aligned by decision: one text per ("chose", ...) item, the last one asked for before it. Older dumps hold
several ("text", ...) items per decision (the harness asks more than once); those are handled the same way.

CLI (from the repository root):
  python -m arbiter_kb.memmod.replay texts  DUMP [--programs ref] [--belief bsg]
  python -m arbiter_kb.memmod.replay trace  DUMP [--who ee] [--phase demo] [--every 5]
  python -m arbiter_kb.memmod.replay issues DUMP
  python -m arbiter_kb.memmod.replay diff   DUMP_OR_DIR --a programs=ref,belief=bsg --b programs=ref,belief=simple
  python -m arbiter_kb.memmod.replay agree  DUMP_OR_DIR [--programs ref] [--belief bsg] [--against opus|recorded]
"""
from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import numpy as np

from ..params import Params
from .module import MemoryModule

NEXT = re.compile(r"choose '([^']*)'(?:,? point:? (null|None|\[\s*-?\d+\s*,\s*-?\d+\s*\]))?")


def load(path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def dumps(path) -> list[Path]:
    p = Path(path)
    return sorted(p.glob("*.pkl")) if p.is_dir() else [p]


def replay(dump: dict, memory) -> list[str]:
    """Feed the recorded calls to `memory`; return its text at each recorded decision (texts[k] is what it would
    have shown before the k-th recorded command)."""
    memory.reset(dump["meta"])
    texts, menu_seen = [], False
    for item in dump["record"]:
        if item[0] == "feed":
            memory.feed(item[1])
        elif item[0] == "menu":
            menu_seen = True
            if hasattr(memory, "set_menu"):
                memory.set_menu(item[1])
        elif item[0] == "chose":
            if not menu_seen and hasattr(memory, "set_menu"):  # a dump without menu items
                memory.set_menu(item[2])
            texts.append(memory.text())
            menu_seen = False
            memory.chose(item[1], item[2])
        elif item[0] == "executed":
            memory.executed(item[1], item[2])
    return texts


def recorded_texts(dump: dict) -> list[str]:
    """The texts the dump recorded, one per decision (the last ("text", ...) item before each command)."""
    out, last = [], None
    for item in dump["record"]:
        if item[0] == "text":
            last = item[1]
        elif item[0] == "chose":
            out.append(last or "")
            last = None
    return out


def recorded_commands(dump: dict) -> list[dict | None]:
    return [item[1] for item in dump["record"] if item[0] == "chose"]


def next_of(text: str) -> tuple[str, list | None] | None:
    """(choice, point) of the text's NEXT line (the last line that starts with "NEXT"), or None when there is no
    such line or it names no choice. A "choose 'x'" anywhere else in the text (a state line) is not a command."""
    line = next((s.strip() for s in reversed((text or "").splitlines()) if s.strip().startswith("NEXT")), "")
    m = NEXT.findall(line)
    if not m:
        return None
    choice, point = m[-1]
    return choice, None if point in ("", "null", "None") else [int(v) for v in re.findall(r"-?\d+", point)]


def same_next(a, b, point_px: float = 12.0) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a[0] != b[0] or (a[1] is None) != (b[1] is None):
        return False
    return a[1] is None or float(np.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1])) <= point_px


def make(task: str, params: Params | None = None, programs: str = "ref", belief: str = "bsg") -> MemoryModule:
    return MemoryModule(params or Params(), task, programs=programs, belief=belief)


def trace(memory: MemoryModule, who: str = "ee", phase: str | None = None, every: int = 5,
          t0: int | None = None, t1: int | None = None) -> str:
    """Raw positions over time as a text table (the design-time probe): t, phase, x, y, z (m), the finger opening for
    the end effector, and the timeline's flags. Flagged frames are always shown."""
    rows = [f"raw trace of {who} (world metres: +x forward, +y robot's left, +z up); every {every} frames, flagged "
            "frames always", "    t phase      x      y      z" + ("  fingers" if who == "ee" else "") + "  flags"]
    for k, f in enumerate(memory.mem.frames(phase)):
        if (t0 is not None and f.t < t0) or (t1 is not None and f.t > t1):
            continue
        flags = sorted(x for x in f.flags if who == "ee" or x.endswith(":" + who) or x == "phase_start")
        if k % max(1, every) and not flags:
            continue
        if who == "ee":
            xyz, extra = np.asarray(f.obs.ee_xyz, float), f"  {float(f.obs.gripper_width):7.3f}"
        else:
            o = f.obs.objects.get(who)
            xyz, extra = (None if o is None or not o.visible or o.xyz is None else np.asarray(o.xyz, float)), ""
        pos = "   (not visible)     " if xyz is None else f"{xyz[0]:6.3f} {xyz[1]:6.3f} {xyz[2]:6.3f}"
        rows.append(f"{f.t:5d} {f.phase:5s} {pos}{extra}  {' '.join(flags)}")
    return "\n".join(rows)


def _config(text: str) -> dict:
    return dict(kv.split("=", 1) for kv in text.split(",") if kv)


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["texts", "trace", "issues", "diff", "agree"])
    ap.add_argument("path")
    ap.add_argument("--programs", default="ref")
    ap.add_argument("--belief", default="bsg")
    ap.add_argument("--params", default=None, help="params.json (default: Params())")
    ap.add_argument("--who", default="ee")
    ap.add_argument("--phase", default=None)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--a", default="programs=ref,belief=bsg")
    ap.add_argument("--b", default="programs=ref,belief=simple")
    ap.add_argument("--against", default="recorded", choices=["recorded", "opus"])
    a = ap.parse_args()
    params = Params.load(Path(a.params)) if a.params else Params()
    if a.cmd in ("texts", "trace", "issues"):
        dump = load(a.path)
        memory = make(dump["task"], params, a.programs, a.belief)
        texts = replay(dump, memory)
        if a.cmd == "texts":
            for k, t in enumerate(texts):
                print(f"===== decision {k}\n{t}\n")
            for e in memory.errors:
                print("PROGRAM ERROR\n" + e["traceback"])
        elif a.cmd == "trace":
            print(trace(memory, a.who, a.phase, a.every))
        else:
            for row in memory.mem.issues():
                print(row)
        return
    total = same = 0
    for path in dumps(a.path):
        dump = load(path)
        if a.cmd == "diff":
            ta = replay(dump, make(dump["task"], params, **_config(a.a)))
            tb = replay(dump, make(dump["task"], params, **_config(a.b)))
            na, nb = [next_of(t) for t in ta], [next_of(t) for t in tb]
            label = "text"
            eq = [x == y for x, y in zip(ta, tb)]
            nx = [same_next(x, y) for x, y in zip(na, nb)]
            print(f"{path.name}: {len(eq)} decisions, identical text {sum(eq)}, same NEXT {sum(nx)}"
                  + ("" if all(nx) else f"  first NEXT difference at decision {nx.index(False)}: {na[nx.index(False)]} "
                                        f"vs {nb[nx.index(False)]}"))
            total, same = total + len(nx), same + sum(nx)
        else:
            mine = [next_of(t) for t in replay(dump, make(dump["task"], params, a.programs, a.belief))]
            if a.against == "opus":
                from ..opus_code_memory import OpusMemory

                other = [next_of(t) for t in replay(dump, OpusMemory(params, dump["task"]))]
            else:
                other = [None if c is None else (str(c.get("choice")), c.get("point")) for c in recorded_commands(dump)]
            n = min(len(mine), len(other))
            eq = [same_next(mine[k], other[k]) if a.against == "opus" else
                  (mine[k] is not None and other[k] is not None and mine[k][0] == other[k][0]) for k in range(n)]
            print(f"{path.name}: {sum(eq)}/{n} decisions agree with {a.against}"
                  + ("" if all(eq) else f"  first difference at decision {eq.index(False)}: {mine[eq.index(False)]} "
                                        f"vs {other[eq.index(False)]}"))
            total, same = total + n, same + sum(eq)
    print(f"TOTAL: {same}/{total}")


if __name__ == "__main__":
    _main()
