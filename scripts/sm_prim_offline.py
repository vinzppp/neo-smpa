"""Offline score of the commit-once primitive library (programs/prim1) next to the state machines, on the recorded
dev episodes. Rules: experiments/sm_offline/RULES.md (truth snapping as sm_offline*.py; realistic snapping R = 0.05 m
as sm_reground.py --v2). CPU only; no model, no simulator. Design: ai/notes/prim_commit_once.md.

    PYTHONPATH=$PWD python scripts/sm_prim_offline.py [--episodes 60-79] > experiments/sm_offline/prim1_offline.txt
    PYTHONPATH=$PWD python scripts/sm_prim_offline.py --won-diffs > experiments/sm_offline/prim1_won_diffs.txt
    PYTHONPATH=$PWD python scripts/sm_prim_offline.py --slots > experiments/sm_offline/prim1_offline_slots.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sm_offline as so  # noqa: E402
import sm_offline_vr as vr  # noqa: E402
import sm_reground as sr  # noqa: E402

from arbiter_kb.memmod.replay import dumps, load, make, next_of, replay, same_next  # noqa: E402

KEYS = ("right", "wrong", "phantom", "event", "rescued", "won_kept")  # realistic-snap counts reported
WON_DIRS = {"dump_direct_v2": "pd_direct_v2", "dump_direct": "pd_direct", "dump_luna_v2": "pd_luna_v2"}


def won_diffs() -> None:
    """Acceptance 2b: every decision of a d1-won episode where prim1's NEXT differs from d1's, classified."""
    summary = json.load(open(so.PATHS["summary"]))
    kinds = Counter()
    for d, arm in WON_DIRS.items():
        won = {(r["task"], r["episode"]) for r in summary[arm] if r["success"]}
        n = 0
        for path in dumps(so.PATHS["dumps"].parent / d):
            dump = load(path)
            task, ep = dump["task"], dump["meta"].episode
            if (task, ep) not in won:
                continue
            a = [next_of(t) for t in replay(dump, make(task, programs="d1", belief="bsg"))]
            b = [next_of(t) for t in replay(dump, make(task, programs="prim1", belief="bsg"))]
            n += len(a)
            for k, (x, y) in enumerate(zip(a, b)):
                if x == y:
                    continue
                kind = ("pixel<=12" if same_next(x, y) else "label" if (x or (None,))[0] != (y or (None,))[0]
                        else "pixel>12")
                kinds[d, task, kind] += 1
                if kind != "pixel<=12":
                    print(f"{d}/{task}_ep{ep} decision {k}: {kind}: d1 {x} prim1 {y}")
        print(f"{d}: decisions in won episodes {n}")
    for key in sorted(kinds):
        print(*key, kinds[key])


def program_decisions(task: str, dump: dict, programs: str) -> tuple[list, list]:
    """[(choice, point, est_xy or None)] per recorded decision, and the events, replaying `programs` on `dump`."""
    m = make(task, programs=programs, belief="bsg")
    m.reset(dump["meta"])
    out, menu_seen = [], False
    for item in dump["record"]:
        if item[0] == "feed":
            m.feed(item[1])
        elif item[0] == "menu":
            menu_seen = True
            m.set_menu(item[1])
        elif item[0] == "chose":
            if not menu_seen:
                m.set_menu(item[2])
            nxt = next_of(m.text()) or (None, None)
            est = m.mem.cache.get("est")
            out.append((nxt[0], nxt[1], est[2] if est and est[0] == len(m.mem.commands()) else None))
            menu_seen = False
            m.chose(item[1], item[2])
        elif item[0] == "executed":
            m.executed(item[1], item[2])
    assert not m.errors, m.errors[0]
    return out, m.mem.cache.get("events", [])


def slots_dump(task: str, ep: int) -> dict:
    """The dump with memi_slots memory frames, built exactly as scripts/hodor_slot_replay.py builds its "slots"
    variant (imported lazily: the import installs a MEMI stand-in when MEMI is absent)."""
    import arch_review_vr_rescore as R
    import hodor_slot_replay as H
    dump = load(so.PATHS["dumps"] / f"{task}_ep{ep}.pkl")
    frames, rows = H.A.load(task, ep)
    slots, st = H.rebuild(task, dump, H.stream_rows(frames, rows, H.align(task, dump, frames, rows)), "memi_slots")
    return R.with_frames(dump, slots, st.meta)


def mem_frames(dump: dict) -> list:
    return [f for it in dump["record"] if it[0] == "feed" for f in it[1]]


def demo_cube_seen_while_moving(ep: int) -> tuple[int, int]:
    """VideoRepick, up to the first decision: (frames in which the truth demo cube moved, of them the frames with a
    perceived cube detection on the table (z < 0.07 m) within FOLLOW_M of it). Diagnostic only (uses the truth)."""
    _, frames, decisions, rows = vr.load(ep)
    tgt, prev, moved, seen = vr.demo_cube(rows), None, 0, 0
    for f in frames[:decisions[0][0]]:
        g = [np.asarray(x[3], float)[:2] for x in rows.get(f.t, {"gt": []})["gt"] if x[1] == tgt]
        if not g:
            continue
        if prev is not None and np.linalg.norm(g[0] - prev) > 0.002:
            moved += 1
            seen += any(np.linalg.norm(np.asarray(o.xyz, float)[:2] - g[0]) <= vr.FOLLOW_M
                        for o in f.objects.values() if o.cls == "cube" and o.visible and o.xyz is not None
                        and o.xyz[2] < 0.07)
        prev = g[0]
    return moved, seen


def score(task: str, ep: int, slots: bool = False, progs: tuple = ("prim1",)) -> dict:
    """Every variant's truth-snap key and realistic-snap outcome at every decision of one episode. Variants: d1 (the
    recorded commands: a decision without NEXT went to the controller's fallback, whose choice was recorded),
    d1_replay (d1's NEXT replayed on the same dump: no NEXT counts as wrong, like every program row), prim1, and with
    `slots` d1_slots and prim1_slots (replayed on the memi_slots dump; compare d1_slots with d1_replay). The
    machine's rows come from sm_offline*.py / sm_reground.py unchanged."""
    if task == "SwingXtimes":
        base = so.run_episode(task, ep, "ontable")
        _, frames, decisions, rows = so.load(task, ep)
        tt = so.truth_targets(rows[frames[0].t])
        rg = sr.swing_episode(ep, 0.05)
    else:
        base = vr.run_episode(ep, True, True)
        _, frames, decisions, rows = vr.load(ep)
        frow = vr.frame_rows(rows, frames)
        target = vr.demo_cube(rows)
        rg = sr.repick_episode(ep, 0.05)
    dump = load(so.PATHS["dumps"] / f"{task}_ep{ep}.pkl")
    var = {"d1": ([(lab, pt, None) for _, lab, pt, _ in decisions], frames, [])}
    var["d1_replay"] = (program_decisions(task, dump, "d1")[0], frames, [])
    for prog in progs:
        p, ev = program_decisions(task, dump, prog)
        var[prog] = (p, frames, ev)
    if slots:
        sd = slots_dump(task, ep)
        var["d1_slots"] = (program_decisions(task, sd, "d1")[0], mem_frames(sd), [])
        for prog in progs:
            p, ev = program_decisions(task, sd, prog)
            var[prog + "_slots"] = (p, mem_frames(sd), ev)
    first, cls = base["first_d1_error"], sr.CLS[task]
    out = {"episode": ep, "first": first, "machine": {
        "keys": [o["sm"] for o in base["rows"]], "rg": [r["sm"] for r in rg["rows"]], "events": []},
        "d1_sr_rg": [r["d1"] for r in rg["rows"]]}
    for name, (dec, fr, events) in var.items():
        assert len(dec) == len(decisions) == len(base["rows"]) and len(fr) == len(frames), (task, ep, name)
        keys, rgo = [], []
        for (lab, pt, est), (nf, _l, _p, menu), o in zip(dec, decisions, base["rows"]):
            move = so.label(menu, "top", "target") if task == "SwingXtimes" else so.label(menu, "pick")
            if task == "SwingXtimes":
                truth, correct, obj = {s: np.asarray(tt[s][1], float) for s in tt}, o["ref"][1], so.side_at(pt, tt)
            else:
                grow = frow[int(frames[nf - 1].t)]
                truth = {g[1]: np.asarray(g[2], float) for g in grow["gt"] if vr.is_cube(g[0])}
                correct, obj = target, vr.cube_at(pt, grow)
            keys.append((lab, (obj if task == "SwingXtimes" else obj == target) if lab == move else None))
            if lab != move or o["ref"][0] != move:
                rgo.append({"kind": "label_ok" if lab == o["ref"][0] else "label_bad"})
                continue
            if pt is not None and est is None:  # d1-style: the 3D estimate lifted from the point (card 11b rule)
                xyz, _ = sr.lift(fr, nf, cls, pt)
                est = None if xyz is None else xyz[:2]
            rgo.append({"kind": "event", "n": 0} if pt is None or est is None else
                       sr.outcome(np.asarray(est, float)[:2], sr.current_dets(fr, nf, cls), 0.05, truth, correct, obj))
        out[name] = {"keys": keys, "rg": rgo, "events": events}
    upto = len(base["rows"]) if first is None else first + 1
    for name in [n for n in out if isinstance(out[n], dict) and "keys" in out[n]]:
        v, ref = out[name], [o["ref"] for o in base["rows"]]
        v["right_at_first"] = None if first is None else all(a == b for a, b in zip(v["keys"][:upto], ref))
        v["harm"] = [j for j, (a, b) in enumerate(zip(v["keys"][:upto if first is None else first], ref)) if a != b]
    if "prim1" in out:
        out["prim1_vs_machine"] = [(j, a, b) for j, (a, b) in enumerate(zip(out["machine"]["keys"][:upto],
                                                                             out["prim1"]["keys"][:upto])) if a != b]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="60-79")
    ap.add_argument("--won-diffs", action="store_true", help="acceptance 2b: prim1 vs d1 on d1-won episodes")
    ap.add_argument("--slots", action="store_true", help="also d1 and prim1 on the memi_slots memory (slow)")
    ap.add_argument("--programs", default="prim1", help="comma-separated program sets or modes scored in place of "
                    "prim1 (default prim1)")
    ap.add_argument("--out", default=None, help="output json (default experiments/sm_offline/prim1_offline[_slots].json)")
    a = ap.parse_args()
    progs = tuple(a.programs.split(","))
    if a.won_diffs:
        return won_diffs()
    sr.V2 = True  # the frozen re-grounding rule (card 11b)
    lo, hi = map(int, a.episodes.split("-"))
    names = ["machine", "d1", "d1_replay", *progs] + (["d1_slots", *(p + "_slots" for p in progs)] if a.slots else [])
    report = {}
    for task in ("SwingXtimes", "VideoRepick"):
        won = so.won_table(task)
        res = [score(task, ep, a.slots, progs) for ep in range(lo, hi + 1)]
        lost = [r for r in res if won[r["episode"]] is False]
        w = [r for r in res if won[r["episode"]]]
        first = {r["episode"]: r["first"] for r in res}
        rg = {n: sr.summarise(task, [{"episode": r["episode"], "rows": [{"d1": o, "sm": o} for o in r[n]["rg"]]}
                                     for r in res], won, first)["sm"] for n in names}
        sr_d1 = sr.summarise(task, [{"episode": r["episode"], "rows": [{"d1": o, "sm": o} for o in r["d1_sr_rg"]]}
                                    for r in res], won, first)["sm"]
        report[task] = {
            "truth_snap": {n: {"lost_rescued": [r["episode"] for r in lost if r[n]["right_at_first"]],
                               "won_harmed": [r["episode"] for r in w if r[n]["harm"]],
                               "lost_harmed_before_first": [r["episode"] for r in lost if r[n]["harm"]]}
                           for n in names},
            "lost_no_decision_to_score": [r["episode"] for r in lost if r["first"] is None],
            "realistic_R005": {n: {k: v.get(k, []) for k in KEYS} for n, v in rg.items()},
            "check_d1_realistic_equals_sm_reground": all(rg["d1"].get(k) == sr_d1.get(k) for k in KEYS),
            "events": {n: {r["episode"]: dict(Counter(e["kind"] for e in r[n]["events"])) for r in res
                           if r[n]["events"]} for n in names if n.removesuffix("_slots") in progs},
            "prim1_vs_machine_before_first": {r["episode"]: r["prim1_vs_machine"] for r in res
                                              if r.get("prim1_vs_machine")},
        }
        if task == "VideoRepick":
            report[task]["lost_demo_cube_moving_frames_seen"] = {r["episode"]: demo_cube_seen_while_moving(
                r["episode"]) for r in lost}
    out = Path(a.out) if a.out else so.ROOT / f"experiments/sm_offline/prim1_offline{'_slots' if a.slots else ''}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
