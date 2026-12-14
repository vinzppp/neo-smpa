"""Does the primitive library (programs/prim) choose exactly what d1 (programs/d1) chooses? No model, no simulator.

Replays recorded dumps through both program sets (belief bsg, as the d1 arms) and compares the NEXT line of every
decision: choice and point, exactly. Also checks that the d1 replay reproduces the recorded command.

    PYTHONPATH=$PWD python scripts/sm_prim_check.py DUMP_DIR [DUMP_DIR ...] > experiments/sm_offline/prim_check.txt
    --programs prim1: the commit-once mode instead of prim (ai/notes/prim_commit_once.md)
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from arbiter_kb.memmod.replay import dumps, load, make, next_of, recorded_commands, replay


def main() -> None:
    args = sys.argv[1:]
    programs = "prim"
    if "--programs" in args:
        k = args.index("--programs")
        programs, args = args[k + 1], args[:k] + args[k + 2:]
    tot, diff_by_task, rec_by_task, first = Counter(), Counter(), Counter(), []
    for d in args:
        for path in dumps(d):
            dump = load(path)
            task = dump["task"]
            a = [next_of(t) for t in replay(dump, make(task, programs="d1", belief="bsg"))]
            b = [next_of(t) for t in replay(dump, make(task, programs=programs, belief="bsg"))]
            rec = recorded_commands(dump)
            tot[task] += len(a)
            for k, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    diff_by_task[task] += 1
                    first.append(f"{Path(d).name}/{path.name} decision {k}: d1 {x} prim {y}")
            # the direct arm executes NEXT; a decision without NEXT went to the controller (fallback)
            rec_by_task[task] += sum(1 for x, c in zip(a, rec) if x is not None and c is not None
                                     and (x[0] != str(c.get("choice")) or (x[1] or None) != (c.get("point") or None)))
    for task in sorted(tot):
        print(f"{task}: decisions {tot[task]}, prim differs from d1 {diff_by_task[task]}, "
              f"d1 replay differs from the recorded command {rec_by_task[task]}")
    print(f"TOTAL decisions {sum(tot.values())}, differ {sum(diff_by_task.values())}")
    print("\n".join(first))


if __name__ == "__main__":
    main()
