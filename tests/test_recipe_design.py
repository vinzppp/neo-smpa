"""scripts/recipe_design.py: the loader's validation, the prompts (no leak of existing programs, no episode outside
train 0-9), the budget locks, and that a generated table file runs exactly as the new method's mode does."""
import copy
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from arbiter_kb.memmod import primitives
from arbiter_kb.memmod.module import PROGRAMS, MemoryModule
from arbiter_kb.params import Params
from arbiter_kb.types import EpisodeMeta, FrameObs, ObjObs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(monkeypatch, tmp_path, design="rcx"):
    monkeypatch.setenv("RECIPE_DESIGN", design)
    monkeypatch.delenv("RECIPE_BUDGET_USD", raising=False)
    rd = importlib.reload(importlib.import_module("scripts.recipe_design"))
    monkeypatch.setattr(rd, "DIR", tmp_path / "design")
    monkeypatch.setattr(rd, "LOG", tmp_path / "design" / f"log_{design}")
    monkeypatch.setattr(rd, "PROGRAMS", tmp_path / "programs")
    return rd


def hand_table(task):
    """A hand-written table, as a fixture only (it never reaches a prompt: test_prompts_...)."""
    spec = importlib.util.spec_from_file_location(f"hand_{task}", PROGRAMS / "primc" / f"{task}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return copy.deepcopy(module.RECIPE)


def answer_of(tables):
    return "\n\n".join("```json\n" + json.dumps({"task": t, "recipe": r}) + "\n```" for t, r in tables.items())


SWING = {"labels": {"pick": [["pick"]], "move": [["target"]], "put": [["put"]], "press": [["press"]]},
         "roles": {"c": {"bind": "colour", "cls": "cube"},
                   "t": {"bind": "extremes", "cls": "target", "sides": ["right", "left"]}},
         "steps": [{"do": "pick", "role": "c", "done": [["grasped", {}]]},
                   {"repeat": "goal_number", "body": [
                       {"do": "move", "role": "right", "pre": [["places", {"k": 2}]], "done": [["arrived", {"r": 0.1}]]}]},
                   {"do": "put"}, {"do": "press", "terminal": True}],
         "hold": {"verify": True, "lift": "role"}}


def test_validate_accepts_a_table_and_names_each_kind_of_error(monkeypatch, tmp_path):
    rd = load(monkeypatch, tmp_path)
    menu = rd.task_info()["SwingXtimes"]["menu"]
    assert rd.validate("SwingXtimes", SWING, menu) == ([], [])

    def errors(change):
        t = copy.deepcopy(SWING)
        change(t)
        return " | ".join(rd.validate("SwingXtimes", t, menu)[0])

    assert "unknown recipe keys" in errors(lambda t: t.update(code="import os"))
    assert "no alternative is found on the menu" in errors(lambda t: t["labels"].update(pick=[["grab"]]))
    assert "bind kind" in errors(lambda t: t["roles"]["c"].update(bind="nearest"))
    assert "takes exactly the keys" in errors(lambda t: t["roles"]["c"].update(index=0))
    assert "is not a label name" in errors(lambda t: t["steps"][0].update(do="grab"))
    assert "is not one of" in errors(lambda t: t["steps"][0].update(role="t"))  # the extremes role itself: its sides only
    assert "needs a point" in errors(lambda t: t["steps"][0].pop("role"))
    assert "is not a check" in errors(lambda t: t["steps"][0].update(done=[["lifted", {}]]))
    assert "not a `pre` check" in errors(lambda t: t["steps"][0].update(pre=[["grasped", {}]]))
    assert "does not take" in errors(lambda t: t["steps"][0].update(done=[["grasped", {"action": "block"}]]))
    assert "k is 1 or 2" in errors(lambda t: t["steps"][1]["body"][0].update(pre=[["places", {"k": 3}]]))
    assert "arrived needs a role with a place" in errors(lambda t: t["steps"][1]["body"][0].update(done=[["arrived", {}]]))
    assert "visit needs a role" in errors(lambda t: t["steps"][0].update(visit=0.1))
    assert "repeat is" in errors(lambda t: t["steps"][1].update(repeat="forever"))
    assert "can only be true or false" in errors(lambda t: t["steps"][3].update(terminal="yes"))
    assert errors(lambda t: t["steps"][0].update(wait=False, terminal=False)) == ""  # false: as left out
    # shapes validate() did not foresee are rejections, never crashes (judge wraps it)
    for change in (lambda t: t["steps"][0].update(role=["c"]), lambda t: t["steps"][0].update(done=[[["grasped"], {}]]),
                   lambda t: t.update(need=[["c"]]), lambda t: t["steps"][2].update(done=None, role="c"),
                   lambda t: t["steps"][0].update(pre=[["anchor_seen", {}]], role={"a": 1})):
        t = copy.deepcopy(SWING)
        change(t)
        valid, rejected, _ = rd.judge(answer_of({"SwingXtimes": t}))
        assert "SwingXtimes" in rejected and "SwingXtimes" not in valid
    # a hider role is located lazily: in `need` it would never bind, so the loader rejects it
    hand = hand_table("VideoUnmaskSwap")
    hand["need"] = ["hider0"]
    assert "never a hider role" in " ".join(rd.validate("VideoUnmaskSwap", hand, rd.task_info()["VideoUnmaskSwap"]["menu"])[0])
    assert '"hold"' in errors(lambda t: t["hold"].update(lift="object"))
    assert 'label named "pick"' in errors(lambda t: (t["labels"].update(grab=t["labels"].pop("pick")),
                                                    t["steps"][0].update(do="grab")))
    assert "more than one extremes role" in errors(lambda t: t["roles"].update(
        u={"bind": "extremes", "cls": "target", "sides": ["left"]}))
    # every hand-written table passes: the loader is not stricter than what the interpreter runs today
    for task in rd.TASKS:
        assert rd.validate(task, hand_table(task), rd.task_info()[task]["menu"])[0] == []
    # the parameters a table may set are the check functions' own keyword arguments
    assert {n: rd.check_params(n) for n in primitives.CHECKS} == {
        "grasped": [], "released": [], "arrived": ["r"], "places": ["k", "cls"], "anchor_seen": [], "follow_kept": []}


def test_answer_is_read_as_data_only(monkeypatch, tmp_path):
    rd = load(monkeypatch, tmp_path)
    marker = tmp_path / "ran"
    answer = (answer_of({"SwingXtimes": SWING})
              + f"\n```python\nopen({str(marker)!r}, 'w').write('x')\n```\n"
              + '```json\n{"task": "StopCube", "recipe": {"labels": {}, "steps": []}, "run": "os.system"}\n```\n'
              + "```json\n{not json}\n```")
    valid, errors, _ = rd.judge(answer)
    assert sorted(valid) == ["SwingXtimes"] and sorted(errors) == sorted(set(rd.TASKS) - {"SwingXtimes"})
    assert not marker.exists()
    assert any("not JSON" in e for e in errors["StopCube"])


def test_interface_text_comes_from_the_source(monkeypatch, tmp_path):
    rd = load(monkeypatch, tmp_path)
    doc = rd.interface_doc()
    for name, (k, action, at, fn) in primitives.CHECKS.items():
        assert f'"{name}"  ({k}; allowed in `{at}` only' in doc and " ".join(fn.__doc__.split()) in doc
        assert ("blocks: no next command" if action == "block" else "passes:") in doc.split(f'"{name}"  (')[1][:200]
    assert "Recipe keys (all data)" in doc and f"REDO_MAX = {primitives.REDO_MAX}" in doc
    assert "def run(mem, recipe, commit: bool = False)" in doc and "FLAT_DZ = " in doc
    assert "holds the five recipes" not in doc  # the paragraph about the hand-written tables is left out


@pytest.mark.parametrize("design", ["rcx", "rcp", "rci"])
def test_prompts_hold_no_existing_program_and_no_episode_outside_train_0_9(monkeypatch, tmp_path, design):
    rd = load(monkeypatch, tmp_path, design)
    if design == "rcp":
        with pytest.raises(SystemExit):
            rd.prompt_r0()  # no HODOR sample file: nothing to send
        text = rd.prompt_r0(gap=True)
        assert rd.GAP in text
    else:
        text = rd.prompt_r0()
    assert ("SAMPLE EPISODES" in text) == (design != "rci") and ("HOW ROBOMME WRITES" in text) == (design != "rci")
    squeezed = "".join(text.split())
    for task in rd.TASKS:  # no hand-written table, whole or by step, in JSON or Python form
        for directory in ("prim", "primc"):
            spec = importlib.util.spec_from_file_location("x", PROGRAMS / directory / f"{task}.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for form in (json.dumps, repr):
                assert "".join(form(module.RECIPE["steps"]).split()) not in squeezed
                assert "".join(form(module.RECIPE["labels"]).split()) not in squeezed or not module.RECIPE["labels"]
    assert "the episode ends there and counts as failed" in text and "3 executed commands in a row" in text
    assert '"no_op"' in text and "only executed" not in text.lower().replace("only executed commands move", "")
    line = (PROGRAMS / "primc" / "SwingXtimes.py").read_text().splitlines()[8].strip()
    with pytest.raises(SystemExit, match="leak"):
        rd.leak_check(text + "\n" + line)
    step = json.dumps(hand_table("SwingXtimes")["steps"][1]["body"][0], indent=3)  # JSON form, other spacing
    with pytest.raises(SystemExit, match="leak"):
        rd.leak_check(text + "\n" + step)
    for bad in ("--- train ep85: fail", "train 85", "train episodes 85-99", "SwingXtimes_ep85.pkl", "test ep3", "val 12"):
        with pytest.raises(SystemExit, match="held-out"):
            rd.heldout_check(text + "\n" + bad)
    assert "THE OBJECTS AND CLASSES IN THE RECORD" in text and '"block": "cube"' in text and "goal_colors" in text
    rd.heldout_check(text)


def _fake_response(usage):
    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    return R(json.dumps({"model": "m", "usage": usage,
                         "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}]}).encode())


def _fake_error():
    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    return R(json.dumps({"error": {"message": "overloaded", "code": 529}}).encode())


def test_budget_locks(monkeypatch, tmp_path):
    rd = load(monkeypatch, tmp_path)
    import scripts.e4_opus_code as e4
    monkeypatch.setattr(e4, "key", lambda: "not-a-key")
    sent = []
    monkeypatch.setattr(rd.urllib.request, "urlopen", lambda req, timeout: sent.append(req) or _fake_response({}))
    msg = [{"role": "user", "content": "hi"}]
    with pytest.raises(SystemExit, match="no call named"):
        rd.call("r4", msg)
    with pytest.raises(SystemExit, match="leak"):  # checked before anything else
        rd.call("r0", [{"role": "user", "content": (PROGRAMS / "primc" / "SwingXtimes.py").read_text()}])
    answer, usage = rd.call("r0", msg)  # a response without a cost is booked at the token prices, never as free
    assert answer == "hello" and usage["cost_estimated"] and usage["cost"] >= rd.MAX_TOKENS * rd.USD_PER_TOKEN[1]
    assert rd.spent() == usage["cost"] and not (rd.LOG / rd.PENDING).exists()
    with pytest.raises(SystemExit, match="already made"):
        rd.call("r0", msg)
    (rd.LOG / rd.PENDING).write_text("r1 started\n")
    with pytest.raises(SystemExit, match="left no record"):
        rd.call("r1", msg)
    with pytest.raises(SystemExit):
        rd.record_lost(-5)
    rd.record_lost(0.7)  # booked under its own name: the round's name stays free
    assert abs(rd.spent() - usage["cost"] - 0.7) < 1e-9 and not (rd.LOG / rd.PENDING).exists()
    assert (rd.LOG / "lost_1.json").exists() and not (rd.LOG / "r1.json").exists()
    with pytest.raises(SystemExit):
        rd.record_lost(0.1)  # nothing pending
    monkeypatch.setattr(rd.urllib.request, "urlopen", lambda req, timeout: _fake_error())
    with pytest.raises(SystemExit, match="no answer"):  # an error body is not an answer: no record, the marker stays
        rd.call("r1", msg)
    assert not (rd.LOG / "r1.json").exists() and (rd.LOG / rd.PENDING).exists()
    rd.record_lost(0.0)
    monkeypatch.setattr(rd.urllib.request, "urlopen", lambda req, timeout: sent.append(req) or _fake_response({}))
    with pytest.raises(SystemExit, match="could cost"):  # bounded by the request's real length
        rd.call("r1", [{"role": "user", "content": "x" * 2_000_000}])
    rd.save("r2", {"usage": {"cost": rd.BUDGET_USD - rd.spent() - rd.RESERVE_USD + 0.01}})
    with pytest.raises(SystemExit, match="budget stop"):
        rd.call("r3", msg)
    assert len(sent) == 1
    monkeypatch.setenv("RECIPE_BUDGET_USD", "99")  # the environment can lower the cap, not raise it
    assert importlib.reload(rd).BUDGET_USD == rd.DESIGNS["rcx"]["budget"]
    monkeypatch.setenv("RECIPE_BUDGET_USD", "1")
    assert importlib.reload(rd).BUDGET_USD == 1.0


def _episode(m, info):
    """A fixed synthetic episode through one module; the text of every decision."""
    objs = [("cube_red", "cube"), ("cube_blue", "cube"), ("bin_0", "container"), ("bin_1", "container"),
            ("target_0", "target"), ("target_1", "target"), ("button", "button")]

    def frames(t0, n, video):
        out = []
        for t in range(t0, t0 + n):
            o = {oid: ObjObs(oid, cls, True, np.array([0.1 * i - 0.3, 0.2 * (i % 3) - 0.2, 0.01 if cls == "target" else 0.02]),
                             np.array([128 + 10 * i, 100 + i], float), 1.0) for i, (oid, cls) in enumerate(objs)}
            out.append(FrameObs(t, o, np.array([0.0, 0.01 * (t % 10), 0.1]), 0.03 if 70 < t < 130 else 0.08, video))
        return out

    m.reset(EpisodeMeta("robomme_common", 0, "train", info["goals"][0], [(o, c, {}) for o, c in objs], None, None))
    m.feed(frames(0, 60, True) + frames(60, 1, False))
    texts, t = [], 61
    for i in range(8):
        m.set_menu(info["menu"])
        texts.append(m.text())
        label = info["menu"][i % len(info["menu"])]["label"]
        m.chose({"choice": label, "point": [100, 120]}, info["menu"])
        m.executed("executed" if i % 4 != 3 else "no_op", "ongoing")
        m.feed(frames(t, 15, False) if i % 4 != 3 else [])
        t += 15
    return texts + [m.text()], list(m.mem.cache.get("events", []))


def test_store_check_and_a_generated_file_runs_as_the_new_methods_mode(monkeypatch, tmp_path):
    rd = load(monkeypatch, tmp_path)
    tables = {t: hand_table(t) for t in rd.TASKS}
    bad = copy.deepcopy(tables["StopCube"])
    bad["steps"][0]["done"] = [["finished", {}]]
    valid, errors, _ = rd.judge(answer_of({**tables, "StopCube": bad}))
    stored = rd.store(0, valid, errors, None)
    assert stored["StopCube"]["status"] == "invalid" and not (rd.round_dir(0) / "StopCube.py").exists()
    problems, _ = rd.check(0)
    assert sorted(problems) == ["StopCube"] and "is not a check" in problems["StopCube"]
    valid1, errors1, _ = rd.judge(answer_of({**tables, "SwingXtimes": {"labels": {}, "steps": []}}))
    stored1 = rd.store(1, valid1, errors1, 0)  # a rejected table keeps the earlier round's
    assert stored1["SwingXtimes"]["status"] == "rejected; kept round 0" and stored1["StopCube"]["status"] == "written"
    assert stored1["SwingXtimes"]["recipe"] == tables["SwingXtimes"]
    assert sorted(rd.check(1)[0]) == ["SwingXtimes"]
    info = rd.task_info()
    for task in rd.TASKS:
        if task == "VideoUnmaskSwap":
            continue  # its hand-written file trims the table for one-colour goals in code; a table cannot
        mine = _episode(MemoryModule(Params(), task, programs=rd.round_dir(1)), info[task])
        mode = _episode(MemoryModule(Params(), task, programs="primcn"), info[task])
        assert mine == mode and "NEXT" in mine[0][0]
    stray = rd.round_dir(0) / "StopCube.py"  # a file put by hand where the script stored no table
    stray.write_text((rd.round_dir(1) / "StopCube.py").read_text())
    with pytest.raises(SystemExit, match="did not store"):
        rd.check(0)
    stray.unlink()
    path = rd.round_dir(1) / "SwingXtimes.py"
    path.write_text(path.read_text().replace("0.1", "0.2"))
    with pytest.raises(SystemExit, match="by hand"):
        rd.check(1)


def _row(task, episode, arm, success, split="train", bridge="memi_named"):
    return {"task": task, "episode": episode, "arm": arm, "success": success, "split": split, "goal": "g",
            "outcome": "success" if success else "no_next", "terminal": {"status": "x", "reason": "y"},
            "observation": {"bridge": bridge}, "decisions": [],
            "policy": {"log": [], "memory_events": [{"decision": 1, "kind": "bind_missing", "role": "target", "n": 1}] * 2}}


def _write_rows(run, rows):
    for r in rows:
        d = run / f"{r['task']}_ep{r['episode']}_{r['arm']}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps(r))


def test_only_train_0_9_reaches_feedback_and_selection_takes_the_best_total(monkeypatch, tmp_path):
    rd = load(monkeypatch, tmp_path)
    tables = {t: hand_table(t) for t in rd.TASKS}
    for k in (0, 1, 2):
        rd.store(k, *rd.judge(answer_of(tables))[:2], None)
    run = tmp_path / "run"
    wins = {0: 6, 1: 8, 2: 8}  # successes per task: rounds 1 and 2 tie, the earlier one is taken
    for k, n in wins.items():
        _write_rows(run, [_row(t, e, rd.arm(k), e < n) for t in rd.TASKS for e in range(10)])
    log = rd.episode_log(_row("SwingXtimes", 9, rd.arm(0), False))
    assert "ended by: no_next" in log and log.count("bind_missing") == 1
    rd.select(run, 2)
    curve = json.loads((rd.DIR / "train_curve_rcx.json").read_text())
    assert curve["selected_round"] == 1 and curve[rd.arm(1)]["total"] == [40, 50]
    assert (rd.PROGRAMS / "rcx" / "SwingXtimes.py").read_text() == (rd.round_dir(1) / "SwingXtimes.py").read_text()
    with pytest.raises(SystemExit, match="already made"):
        rd.select(run, 2)
    for bad_row in (_row("SwingXtimes", 85, rd.arm(3), True), _row("SwingXtimes", 3, rd.arm(3), True, split="test"),
                    _row("SwingXtimes", 3, rd.arm(3), True, bridge="memi_slots")):
        other = tmp_path / f"run_{bad_row['episode']}_{bad_row['split']}_{bad_row['observation']['bridge']}"
        _write_rows(other, [bad_row])
        with pytest.raises(SystemExit):
            rd.train_rows(other, rd.arm(3), rd.FEEDBACK_EPISODES, rd.CFG["bridge"])


def test_instruction_only_design_has_one_round_and_freezes_it(monkeypatch, tmp_path):
    rd = load(monkeypatch, tmp_path, "rci")
    assert rd.allowed_names() == {"r0", "r0_resend", "r0_fix"} and rd.BUDGET_USD == 5.0
    sys.path.insert(0, str(ROOT / "stress"))
    import mop_policy as mp
    from arbiter_kb.memmod.module import MODES
    for name in ("rcx", "rcxr0", "rcpr3", "rci"):  # plain directories: the manifest names the bridge, no mode needed
        assert mp.mem3_config(f"mem3dx{name}_m") == (name, "bsg") and mp.mem3_direct(f"mem3dx{name}_m")
        assert name not in MODES
    rd.store(0, *rd.judge(answer_of({t: hand_table(t) for t in rd.TASKS}))[:2], None)
    with pytest.raises(SystemExit, match="revision rounds"):
        rd.revise(tmp_path, 0, tmp_path)
    rd.select(None, 0)
    assert sorted(p.name for p in (rd.PROGRAMS / "rci").glob("*.py")) == sorted(f"{t}.py" for t in rd.TASKS)


def test_verify_checks_a_mode_arm_against_the_mode_fingerprint(monkeypatch, tmp_path):
    """verify: rows of mem3dxrcig_m (the rci tables, geometric follow) pass with rcig's fingerprint; rows of
    mem3dxrci_m with programs/rci's, as before; a row carrying the other one's fingerprint fails."""
    rd = load(monkeypatch, tmp_path, "rci")
    from arbiter_kb.memmod.module import fingerprint

    def rows_of(sha):
        return {"VideoRepick": [{"task": "VideoRepick", "split": "test", "episode": 0, "observation":
                                 {"bridge": "memi_slots"}, "policy": {"statuses": {"direct": 3},
                                                                      "memory_module_sha256": sha}}]}
    shas = {"mem3dxrci_m": fingerprint(rd.PROGRAMS / "rci", "VideoRepick", "bsg"),
            "mem3dxrcig_m": fingerprint("rcig", "VideoRepick", "bsg")}
    assert shas["mem3dxrci_m"] != shas["mem3dxrcig_m"]
    for arm, sha in shas.items():
        monkeypatch.setattr(rd.md, "rows", lambda run_dir, arm_name, sha=sha: rows_of(sha))
        rd.verify(tmp_path, arm, "memi_slots")
        other = shas["mem3dxrci_m" if arm == "mem3dxrcig_m" else "mem3dxrcig_m"]
        monkeypatch.setattr(rd.md, "rows", lambda run_dir, arm_name, sha=other: rows_of(sha))
        with pytest.raises(SystemExit):
            rd.verify(tmp_path, arm, "memi_slots")
