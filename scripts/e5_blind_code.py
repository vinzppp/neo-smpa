"""E5 blind_code_m: Claude Opus 5.5 writes a memory module and revises it from its own train-episode results only.

The round-0 prompt is built by this script from code and data files (no hand-written task hints):
RoboMME's goal-template source (fae9f73), the menus and three train goals per task, the dataclass fields, the
public signatures and docstrings of the KB building blocks, the memory interface and engineering requirements.
The designer never sees confirmation, E1 or E2 logs, other arms' code, validation or test data.

  prompt                 write the round-0 prompt to experiments/e5_blind_code/prompt_r0.txt (no call)
  write                  round 0: one call -> arbiter_kb/blind_code/bc_r0.py
  smoke K                run bc_rK on synthetic frames; prints the traceback if it crashes
  fix K                  one automatic fix call with the smoke traceback (replaces bc_rK.py)
  revise RUN_DIR K       feedback from the bc_rK train rows -> one call -> bc_r{K+1}.py
  select RUN_DIR K_MAX   the round with the most train successes (ties -> earlier) -> blind_code_m.py
  spend                  total recorded designer cost

Every prompt and answer is written to experiments/e5_blind_code/log/. The OpenRouter key is read from the repo .env
inside this process and never printed or written.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import os
import re
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.e4_opus_code import key  # noqa: E402  (reads OPENROUTER_API_KEY from the repo .env)

MODEL = "anthropic/claude-opus-5.5"
DIR = ROOT / "experiments/e5_blind_code"
# Independent designs share the round-0 prompt and protocol: E5_DESIGN=a (arms bc_r*, frozen blind_code_m),
# b (bcb_r*, blind_code_m_b), c (bcc_r*, blind_code_m_c). Each design has its own log and sees nothing of the others.
DESIGN = os.environ.get("E5_DESIGN", "a")
ARM = {"a": "bc", "b": "bcb", "c": "bcc"}[DESIGN]
FROZEN = "blind_code_m" + ("" if DESIGN == "a" else f"_{DESIGN}")
LOG = DIR / ("log" if DESIGN == "a" else f"log_{DESIGN}")
MODULES = ROOT / "arbiter_kb/blind_code"
GOAL_SOURCE = DIR / "robomme_task_goal_fae9f73.py.txt"  # RoboMME src/robomme/robomme_env/utils/task_goal.py
TASK_INFO = ROOT / "experiments/e4_opus_code/task_info.json"  # menus and train goals (train eps 0-9)
TASKS = ["RouteStick", "SwingXtimes", "VideoUnmaskSwap", "StopCube", "VideoRepick"]
BUDGET_USD = 4.3 if DESIGN == "a" else 3.5  # designer calls per design (caps: $10 total for a; $15 for a+b+c)
CALL_RESERVE_USD = 1.2  # no call starts unless this much budget is left
MAX_FAILED, DECISION_MEMORY_CHARS, EPISODE_CHARS, TEXT_LIMIT = 5, 600, 4000, 8000

SYSTEM = "You are an expert software engineer. Answer with one Python module in a single ```python block."
INSTRUCTION = ("Write a Python memory module. Before each decision of a robot controller it produces a text that "
               "helps the controller choose its next command in the five tasks below.")
CONTROLLER = """HOW THE CONTROLLER WORKS
A language model controls a robot arm through a menu of high-level commands. At each decision it sees: the task goal;
the observation text since its previous decision (each visible object by kind with its pixel position [y, x] in a
256 x 256 front image, the gripper's pixel position, height and finger opening, each with a timestep t); the menu;
and, at the first decision only, the demonstration video's observation text if the task has one. It never sees
earlier steps again. It also sees a MEMORY text, which your module writes. The controller answers with
{"choice": "<label>", "point": [y, x] or null}; a point is a pixel in the front image (row y, column x), needed by
commands that act on an object. An episode allows at most 50 decisions."""
INTERFACE = """THE INTERFACE (the harness calls these methods in this order)
```python
class MemoryModule:
    def __init__(self, params: Params, task: str): ...  # task is one of the five names above
    def reset(self, meta: EpisodeMeta) -> None: ...   # once per episode, before any frame
    def feed(self, frames: list[FrameObs]) -> None: ...  # all new frames: first the demonstration frames and the
                                                     # first execution frame, then after each command the frames
                                                     # recorded while it executed
    def set_menu(self, menu: list[dict]) -> None: ...  # before each decision; items {"label", "action", "need_parameter"}
    def note_segment(self, segment: str) -> None: ...  # before each decision: the observation text the controller sees
    def text(self) -> str: ...                     # before each decision: the MEMORY text shown to the controller
    def chose(self, command: dict | None, menu: list[dict]) -> None: ...  # the controller's command, e.g.
                                                     # {"choice": "a", "point": [94, 152]}, or None if unparseable
    def executed(self, result: str, status: str) -> None: ...  # after execution, e.g. result "executed",
                                                     # status "ongoing" (or an error text)
```"""
REQUIREMENTS = f"""REQUIREMENTS
- One module: Python 3.11 standard library, numpy and the arbiter_kb package above. Define the class MemoryModule
  exactly as above.
- Deterministic; fast (thousands of frames per episode). An exception inside a method is caught by the harness, and
  text() then shows an error line instead of your text.
- text() longer than {TEXT_LIMIT} characters is cut.

Answer with the complete module in one ```python block."""
REVISE = """Your module was run with the controller on {n} train episodes of each task. The results and logs follow.

{feedback}

Revise the module so that the controller succeeds on more new episodes of these tasks. Answer with the complete
module in one ```python block."""


# ---- round-0 prompt, built from files -------------------------------------------------------------------------------

def goal_templates() -> str:
    """The `elif env == "<Task>":` blocks of RoboMME's task_goal.py for the five tasks, verbatim."""
    lines, out = GOAL_SOURCE.read_text().splitlines(), []
    for task in TASKS:
        start = next(i for i, s in enumerate(lines) if re.match(rf'\s+(el)?if env == ["\']{task}["\']:', s))
        end = next(i for i in range(start + 1, len(lines)) if re.match(r"\s+(elif env ==|return )", lines[i]))
        out.append("\n".join(lines[start:end]).rstrip())
    return "\n\n".join(out)


def tasks_text() -> str:
    info, out = json.loads(TASK_INFO.read_text()), []
    for task in TASKS:
        v = info[task]
        out.append(f"{task}\n  example goals (train episodes): " + "\n                                  ".join(v["goals"][:3])
                   + "\n  menu: " + "; ".join(f"{m['label']}. {m['action']}" + (" [needs a point]" if m["need_parameter"]
                                                                                  else "") for m in v["menu"]))
    return "\n".join(out)


def _fields(cls, comments: bool = False) -> str:
    """Field lines; with comments=True the field lines of the class source as written (trailing comments kept,
    class docstring left out)."""
    if not comments:
        return "\n".join(f"    {f.name}: {f.type}" for f in dataclasses.fields(cls))
    names = {f.name for f in dataclasses.fields(cls)}
    return "\n".join("    " + line.strip() for line in inspect.getsource(cls).splitlines()
                     if re.match(r"\s+(\w+)\s*:", line) and re.match(r"\s+(\w+)", line).group(1) in names)


def _methods(cls, names=None) -> str:
    out = []
    for name, fn in inspect.getmembers(cls, inspect.isfunction):
        if (name.startswith("_") and name != "__init__") or (names and name not in names):
            continue
        doc = inspect.getdoc(fn) if name != "__init__" else None
        out.append(f"    def {name}{inspect.signature(fn)}: ..." + (f"  # {' '.join(doc.split())}" if doc else ""))
    return "\n".join(out)


def api_text() -> str:
    """Field lists, public signatures and docstrings, extracted with inspect (no hand-written usage notes)."""
    import arbiter_kb.detectors as dm
    import arbiter_kb.kb as kbm
    import arbiter_kb.systems.arbiter_kb as am
    import arbiter_kb.types as tm
    from arbiter_kb.common_observation import CORE_CLASSES
    from arbiter_kb.params import Params

    kb_attrs = sorted(k for k in vars(kbm.KB([])).keys() if not k.startswith("_"))
    parts = ["# arbiter_kb.types: " + " ".join(inspect.getdoc(tm).split())]
    for cls in (tm.ObjObs, tm.FrameObs, tm.EpisodeMeta):
        parts.append(f"@dataclass\nclass {cls.__name__}:\n{_fields(cls, comments=True)}")
    parts.append(f"# arbiter_kb.params\n@dataclass\nclass Params:\n{_fields(Params)}\n{_methods(Params, {'load'})}")
    parts.append(f"# arbiter_kb.common_observation\nCORE_CLASSES = {sorted(CORE_CLASSES)!r}")
    parts.append(f"# arbiter_kb.systems.arbiter_kb: {inspect.getdoc(am)}\nclass ArbiterKBSystem:\n"
                 f"{_methods(am.ArbiterKBSystem)}\n    kb: KB")
    parts.append(f"# arbiter_kb.kb: {inspect.getdoc(kbm)}\nclass KB:\n    # attributes: {', '.join(kb_attrs)}\n"
                 + _methods(kbm.KB))
    for cls in (kbm.ObjectFrame, kbm.Belief, kbm.Distribution, kbm.Evidence, kbm.Event):
        doc = inspect.getdoc(cls) or ""
        doc = "" if doc.startswith(cls.__name__ + "(") else doc
        parts.append(f"@dataclass\nclass {cls.__name__}:" + (f'\n    """{doc}"""' if doc else "")
                     + f"\n{_fields(cls)}\n{_methods(cls)}".rstrip())
    parts.append(f"# arbiter_kb.detectors: {inspect.getdoc(dm)}\nclass Detectors:\n{_methods(dm.Detectors)}")
    return "\n\n".join(parts)


def prompt_r0() -> str:
    return "\n\n".join([
        INSTRUCTION, CONTROLLER,
        "THE TASKS (example goals as the controller receives them, and the menu)\n" + tasks_text(),
        "HOW ROBOMME WRITES THE GOALS (its source code, src/robomme/robomme_env/utils/task_goal.py)\n```python\n"
        + goal_templates() + "\n```",
        "THE PACKAGE arbiter_kb (installed; units: metres, world frame; signatures and documentation only)\n```python\n"
        + api_text() + "\n```",
        INTERFACE, REQUIREMENTS])


# ---- model calls ----------------------------------------------------------------------------------------------------

def spent() -> float:
    return sum(float((json.loads(p.read_text()).get("usage") or {}).get("cost") or 0) for p in LOG.glob("*.json"))


def call(messages: list[dict]) -> tuple[str, dict]:
    if spent() + CALL_RESERVE_USD > BUDGET_USD:
        raise SystemExit(f"budget stop: spent {spent():.2f} of {BUDGET_USD}")
    body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": SYSTEM}, *messages],
                       "max_tokens": 48000, "reasoning": {"max_tokens": 16000}}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, headers={
        "Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        data = json.loads(r.read())
    usage = data.get("usage") or {}
    usage["latency_s"] = round(time.time() - t0, 1)
    usage["model_returned"] = data.get("model")
    usage["finish_reason"] = data["choices"][0].get("finish_reason")
    return data["choices"][0]["message"]["content"], usage


def code_of(answer: str) -> str:
    m = re.findall(r"```python\n(.*?)```", answer, re.S)
    return max(m, key=len) if m else ""


def save(name: str, record: dict) -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / f"{name}.json").write_text(json.dumps({"model": MODEL, "system": SYSTEM, **record}, indent=1) + "\n")


def history(k: int) -> list[dict]:
    """Round-0 prompt and the current module bc_rK as the designer's answer (no earlier rounds)."""
    return [{"role": "user", "content": (DIR / "prompt_r0.txt").read_text()},
            {"role": "assistant", "content": "```python\n" + (MODULES / f"{ARM}_r{k}.py").read_text() + "```"}]


def write() -> None:
    prompt = prompt_r0()
    if DESIGN == "a":
        (DIR / "prompt_r0.txt").write_text(prompt)
    elif prompt != (DIR / "prompt_r0.txt").read_text():
        raise SystemExit("the generated round-0 prompt differs from the committed prompt_r0.txt")
    answer, usage = call([{"role": "user", "content": prompt}])
    save("r0", {"round": 0, "prompt": prompt, "answer": answer, "usage": usage})
    code = code_of(answer)
    if not code:
        raise SystemExit("round 0: no python block (truncated?) " + json.dumps(usage))
    (MODULES / f"{ARM}_r0.py").write_text(code)
    print(json.dumps({k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "cost", "finish_reason")}))


# ---- smoke on synthetic frames --------------------------------------------------------------------------------------

def smoke(k: int) -> str | None:
    """Synthetic frames only: every task, a fake demonstration + execution, every interface method."""
    import importlib.util

    from arbiter_kb.params import Params
    from arbiter_kb.types import EpisodeMeta, FrameObs, ObjObs

    try:
        spec = importlib.util.spec_from_file_location(f"{ARM}_r{k}_smoke", MODULES / f"{ARM}_r{k}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        info = json.loads(TASK_INFO.read_text())
        rng = np.random.default_rng(0)
        for task in TASKS:
            v = info[task]
            objs = [("cube_red", "cube", {"color": "red"}), ("cube_blue", "cube", {"color": "blue"}),
                    ("bin_0", "container", {}), ("bin_1", "container", {}), ("target_0", "target", {}),
                    ("target_1", "target", {}), ("button", "button", {}), ("waypoint_0", "waypoint", {})]
            m = mod.MemoryModule(Params.load(ROOT / "params.json"), task)
            m.reset(EpisodeMeta("robomme_common", 0, "train", v["goals"][0], objs, None, None))

            def frames(t0, n, video):
                out = []
                for t in range(t0, t0 + n):
                    o = {}
                    for i, (oid, cls, _) in enumerate(objs):
                        vis = not (oid.startswith("cube") and 20 < t < 40)
                        xyz = np.array([0.1 * i - 0.3, 0.05 * np.sin(t / 7 + i), 0.02]) if vis else None
                        uv = np.array([128 + 10 * i, 100 + (t % 30)], float) if vis else None
                        o[oid] = ObjObs(oid, cls, vis, xyz, uv, 1.0)
                    out.append(FrameObs(t, o, np.array([0.0, 0.01 * (t % 10), 0.1 + 0.05 * np.cos(t)]),
                                        0.08 if t % 20 < 10 else 0.0, video))
                return out

            m.feed(frames(0, 60, True) + frames(60, 1, False))
            t = 61
            for i in range(8):
                m.set_menu(v["menu"])
                m.note_segment(f"t={t}\n  gripper at [60, 120]  height 0.150  fingers 100% open\n  cube at [94, 152]")
                assert isinstance(m.text(), str), "text() must return str"
                label = v["menu"][i % len(v["menu"])]["label"]
                m.chose({"choice": label, "point": [int(rng.integers(0, 256)), 120]} if i % 3 else
                        ({"choice": label, "point": None} if i % 5 else None), v["menu"])
                m.executed("executed" if i % 4 else "failed: no object at point", "ongoing")
                m.feed(frames(t, 15, False) if i % 2 else [])
                t += 15
            print(f"--- {task} (synthetic) text():\n{m.text()[:1200]}\n")
        return None
    except Exception:
        return traceback.format_exc()


def fix(k: int) -> None:
    tb = smoke(k)
    if tb is None:
        print("smoke passes; nothing to fix")
        return
    prompt = ("The module crashed in a smoke test on synthetic input. Traceback:\n\n" + tb
              + "\nAnswer with the complete corrected module in one ```python block.")
    answer, usage = call(history(k) + [{"role": "user", "content": prompt}])
    save(f"r{k}_fix", {"round": k, "traceback": tb, "prompt": prompt, "answer": answer, "usage": usage})
    code = code_of(answer)
    if code:
        shutil.copy(MODULES / f"{ARM}_r{k}.py", LOG / f"{ARM}_r{k}_before_fix.py.txt")
        (MODULES / f"{ARM}_r{k}.py").write_text(code)
    print(json.dumps({k2: usage.get(k2) for k2 in ("prompt_tokens", "completion_tokens", "cost", "finish_reason")}))


# ---- feedback from train rows ---------------------------------------------------------------------------------------

def rows(run_dir: Path, arm: str) -> dict[str, list[dict]]:
    out = {task: [] for task in TASKS}
    for path in sorted(run_dir.rglob(f"*_{arm}/result.json")):
        row = json.loads(path.read_text())
        if row.get("arm") == arm and row.get("task") in out:
            out[row["task"]].append(row)
    for task in out:
        out[task].sort(key=lambda r: int(r["episode"]))
    return out


def cut(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n // 3] + "\n  ...\n" + text[-(2 * n) // 3:]


def episode_log(row: dict) -> str:
    calls = [c for c in (row.get("policy") or {}).get("log") or [] if c.get("kind") == "decide"]
    term = row.get("terminal") or {}
    lines = [f"--- train ep{row['episode']}: {term.get('status') or row.get('outcome')} ({term.get('reason', '')}), "
             f"{len(calls)} decisions", f"  goal: {row.get('goal')}"]
    if row.get("error"):
        lines.append(f"  episode error: {str(row['error'])[:500]}")
    for d, c in zip(row.get("decisions") or [], calls):
        mem = (c.get("memory_before") or "").strip()
        mem = mem if len(mem) <= DECISION_MEMORY_CHARS else mem[:DECISION_MEMORY_CHARS] + " ..."
        lines.append(f"[decision {d.get('index')}] t={d.get('t_from')}..{d.get('t_to')}  MEMORY:")
        lines.extend("    " + s for s in mem.splitlines())
        lines.append(f"  command: {c.get('command')}  result: {d.get('result')} {d.get('error') or ''}".rstrip())
    body = cut("\n".join(lines[2:]), EPISODE_CHARS)
    errors = (row.get("policy") or {}).get("memory_errors") or []
    tb = ("\n  module exceptions (first): " + errors[0]["method"] + "\n" + errors[0]["traceback"]) if errors else ""
    return "\n".join(lines[:2]) + "\n" + body + tb


def feedback(run_dir: Path, k: int) -> tuple[str, dict]:
    by_task, parts, counts = rows(run_dir, f"{ARM}_r{k}"), [], {}
    for task in TASKS:
        task_rows = by_task[task]
        if not task_rows:
            raise SystemExit(f"no {ARM}_r{k} rows for {task}")
        failed = [r for r in task_rows if not r.get("success")]
        counts[task] = [len(task_rows) - len(failed), len(task_rows)]
        n_err = sum(bool((r.get("policy") or {}).get("memory_errors")) for r in task_rows)
        parts.append(f"===== {task}: {counts[task][0]} of {counts[task][1]} succeeded"
                     + (f"; the module raised exceptions in {n_err} episodes" if n_err else "") + "\n"
                     + "\n".join(f"  ep{r['episode']} ({'success' if r.get('success') else 'failed'}): {r.get('goal')}"
                                 for r in task_rows)
                     + ("\nLOGS OF FAILED EPISODES (each decision: the MEMORY text your module wrote, cut to "
                        f"{DECISION_MEMORY_CHARS} characters; the command; its result)\n"
                        + "\n\n".join(episode_log(r) for r in failed[:MAX_FAILED]) if failed else ""))
    return "\n\n".join(parts), counts


def revise(run_dir: Path, k: int) -> None:
    text, counts = feedback(run_dir, k)
    n = max(c[1] for c in counts.values())
    prompt = REVISE.format(n=n, feedback=text)
    answer, usage = call(history(k) + [{"role": "user", "content": prompt}])
    save(f"r{k + 1}", {"round": k + 1, "from_round": k, "train_counts": counts, "prompt": prompt, "answer": answer,
                       "usage": usage})
    code = code_of(answer)
    if not code:  # no usable answer: the next round runs the previous module unchanged
        code = (MODULES / f"{ARM}_r{k}.py").read_text()
        print("no python block; kept previous module")
    (MODULES / f"{ARM}_r{k + 1}.py").write_text(code)
    print(json.dumps({k2: usage.get(k2) for k2 in ("prompt_tokens", "completion_tokens", "cost", "finish_reason")}))


def select(run_dir: Path, k_max: int) -> None:
    curve = {}
    for k in range(k_max + 1):
        by_task = rows(run_dir, f"{ARM}_r{k}")
        curve[f"{ARM}_r{k}"] = {t: [sum(bool(r.get("success")) for r in by_task[t]), len(by_task[t])] for t in TASKS}
        curve[f"{ARM}_r{k}"]["total"] = [sum(v[0] for v in curve[f"{ARM}_r{k}"].values()),
                                      sum(v[1] for v in curve[f"{ARM}_r{k}"].values())]
    best = max(range(k_max + 1), key=lambda k: (curve[f"{ARM}_r{k}"]["total"][0], -k))
    curve["selected_round"] = best
    shutil.copy(MODULES / f"{ARM}_r{best}.py", MODULES / f"{FROZEN}.py")
    (DIR / f"train_curve{'' if DESIGN == 'a' else '_' + DESIGN}.json").write_text(json.dumps(curve, indent=1) + "\n")
    print(json.dumps(curve, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prompt":
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / "prompt_r0.txt").write_text(prompt_r0())
        print((DIR / "prompt_r0.txt").read_text())
    elif cmd == "write":
        write()
    elif cmd == "smoke":
        tb = smoke(int(sys.argv[2]))
        print("SMOKE PASS" if tb is None else "SMOKE FAIL\n" + tb)
    elif cmd == "fix":
        fix(int(sys.argv[2]))
    elif cmd == "revise":
        revise(Path(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "select":
        select(Path(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "spend":
        print(f"{spent():.4f}")
