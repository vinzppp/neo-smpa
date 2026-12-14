"""A designer model writes the five task programs on the memory module's API, and revises them from train results.

Protocol as E5 (scripts/e5_blind_code.py): the same designer model, one call per round that writes everything, the
same train episodes, the same number of rounds, the same budget, the same selection rule. What differs is what the
designer is given:
  - the API section is generated from arbiter_kb/memmod (design.api_doc), so it lists what can be asked;
  - round 0 also gets a dossier of sample episodes (train, recorded with the no-program arm mem3xledger_m): what the
    record of a real episode holds (objects, events, flags, the hand's trace) and what the controller sees;
  - the revision feedback shows, per failed episode, the end of each MEMORY text (with its NEXT line), the
    controller's answer and whether it did what NEXT said, the record's data-quality flags, and the hand's trace over
    the last decisions. It stops with an error if an episode's dump is missing (no silent "no trace").

  prompt                      print the round-0 prompt (no call); needs the dossier
  dossier RUN_DIR DUMPS       build experiments/memmod_design/dossier.txt from the mem3xledger_m rows and dumps
  write                       round 0: one call -> arbiter_kb/memmod/programs/<D>r0/<Task>.py (five files)
  smoke K                     run round K on synthetic frames; prints tracebacks and lint warnings (no call)
  fix K                       one fix call if the smoke run fails
  revise RUN_DIR K DUMPS      feedback from the mem3x<D>rK_m train rows -> one call -> round K+1
  select RUN_DIR K_MAX        the round with the most train successes over all tasks (ties -> earlier), as E5 ->
                              programs/<D>/ ; the per-task curve is written too but not used for selection
  spend                       total recorded designer cost

MEMMOD_INPUT=io: the instruction-only control (round 0 from goals, menus and the API docs only; no code, no data).

D is MEMMOD_DESIGN (default d1; lower-case letters and digits). Harness arms: mem3x<D>r<K>_m for a round,
mem3x<D>_m for the selected programs, mem3dx<D>_m the same executed without the controller (diagnostic),
mem3sx... / mem3nx... the other belief providers. Budget: MEMMOD_BUDGET_USD (default 3.5) per design; no call
starts with less than MEMMOD_RESERVE_USD (default 1.0) left. Every prompt and answer is written to
experiments/memmod_design/log_<D>/. The OpenRouter key is read from the repo .env inside this process and never
printed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arbiter_kb.memmod import replay as rp  # noqa: E402
from arbiter_kb.memmod.design import api_doc, smoke  # noqa: E402
from arbiter_kb.memmod.module import PROGRAMS  # noqa: E402

MODEL = os.environ.get("MEMMOD_DESIGNER", "anthropic/claude-opus-5.5")
DESIGN = os.environ.get("MEMMOD_DESIGN", "d1")
assert re.fullmatch(r"[a-z0-9]+", DESIGN) and not re.search(r"r\d+$", DESIGN) and DESIGN != "ledger", \
    "MEMMOD_DESIGN: letters/digits, not ending in r<K>, not 'ledger'"
DIR = ROOT / "experiments/memmod_design"
LOG = DIR / f"log_{DESIGN}"
DOSSIER = DIR / "dossier.txt"
LEDGER_ARM = "mem3xledger_m"
GOAL_SOURCE = ROOT / "experiments/e5_blind_code/robomme_task_goal_fae9f73.py.txt"
TASK_INFO = ROOT / "experiments/e4_opus_code/task_info.json"  # menus and train goals (train eps 0-9)
TASKS = ["RouteStick", "SwingXtimes", "VideoUnmaskSwap", "StopCube", "VideoRepick"]
BUDGET_USD = float(os.environ.get("MEMMOD_BUDGET_USD", "3.5"))
RESERVE_USD = float(os.environ.get("MEMMOD_RESERVE_USD", "1.0"))
MAX_FAILED, MEMORY_CHARS, ANSWER_CHARS, OBS_CHARS, EPISODE_CHARS, TRACE_CHARS, TRACED = 5, 700, 240, 300, 5000, 2200, 2
DOSSIER_EPISODES, DOSSIER_TRACE_CHARS, DOSSIER_EVENTS = 2, 1800, 50

SYSTEM = ("You are an expert software engineer. Answer with five Python files, each in its own ```python block whose "
          "first line is the comment `# file: <Task>.py`.")
INSTRUCTION = """Write the task programs for five robot tasks: one Python file per task, each defining
`view(mem) -> TaskView`. A memory module records everything that happens in an episode and calls the task's function
before each decision of a robot controller. The function reads the record through `mem` and returns what the
controller needs for its next command: a few state lines, the next command, and how sure it is."""
CONTROLLER = """HOW THE CONTROLLER WORKS
A language model controls a robot arm through a menu of high-level commands. At each decision it sees: the task goal;
the observation text since its previous decision (each visible object by kind with its pixel position [y, x] in a
256 x 256 front image, the gripper's pixel position, height and finger opening, each with a timestep t); the menu;
and, at the first decision only, the demonstration video's observation text if the task has one. It never sees
earlier steps again. It also sees a MEMORY text, rendered from the TaskView your function returns: your state lines,
the recent commands, and a last line "NEXT: <why> -> choose '<choice>', point [y, x]". The controller answers with
{"choice": "<label>", "point": [y, x] or null}; a point is a pixel in the front image (row y, column x), needed by
commands that act on an object. An episode allows at most 50 decisions."""
REQUIREMENTS = """REQUIREMENTS
- Five files, named RouteStick.py, SwingXtimes.py, VideoUnmaskSwap.py, StopCube.py, VideoRepick.py. Each: Python 3.11
  standard library, numpy, and `from arbiter_kb.memmod import TaskView`; defines `view(mem)`; shares no code with
  the others.
- Read the episode only through `mem`. Deterministic; fast (it runs before every decision).
- The state lines are for the controller: short, no world coordinates, no record times, no object ids. Positions
  reach it only as the pixel point.
- An exception inside view() is caught; the controller then gets a task-agnostic record without a NEXT line.

Answer with the five complete files, each in its own ```python block whose first line is `# file: <Task>.py`."""
REVISE = """Your programs were run with the controller on {n} train episodes of each task. The results and logs follow.

{feedback}

Revise the programs so that the controller succeeds on more new episodes of these tasks. Answer with the five
complete files (unchanged ones too), each in its own ```python block whose first line is `# file: <Task>.py`."""


def round_dir(k: int) -> Path:
    return PROGRAMS / f"{DESIGN}r{k}"


def arm(k: int) -> str:
    return f"mem3x{DESIGN}r{k}_m"


def goal_template(task: str) -> str:
    lines = GOAL_SOURCE.read_text().splitlines()
    start = next(i for i, s in enumerate(lines) if re.match(rf'\s+(el)?if env == ["\']{task}["\']:', s))
    end = next(i for i in range(start + 1, len(lines)) if re.match(r"\s+(elif env ==|return )", lines[i]))
    return "\n".join(lines[start:end]).rstrip()


def task_text(task: str) -> str:
    v = json.loads(TASK_INFO.read_text())[task]
    return (f"{task}\n  example goals (train episodes): " + "\n                                  ".join(v["goals"][:3])
            + "\n  menu: " + "; ".join(f"{m['label']}. {m['action']}" + (" [needs a point]" if m["need_parameter"] else "")
                                       for m in v["menu"]))


def prompt_r0() -> str:
    if os.environ.get("MEMMOD_INPUT") == "io":  # instruction-only control: goals, menus and the API; no RoboMME code, no data
        return "\n\n".join([
            INSTRUCTION, CONTROLLER,
            "THE TASKS (example goals as the controller receives them, and the menus)\n" + "\n".join(map(task_text, TASKS)),
            "THE MEMORY MODULE (installed as arbiter_kb.memmod; generated from its source: signatures and "
            "documentation)\n```python\n" + api_doc() + "\n```",
            REQUIREMENTS])
    if not DOSSIER.is_file():
        raise SystemExit(f"no {DOSSIER}: record {LEDGER_ARM} on train episodes 0-{DOSSIER_EPISODES - 1} with "
                         "MEMMOD_DUMP set, then run `dossier RUN_DIR DUMPS`")
    return "\n\n".join([
        INSTRUCTION, CONTROLLER,
        "THE TASKS (example goals as the controller receives them, and the menus)\n" + "\n".join(map(task_text, TASKS)),
        "HOW ROBOMME WRITES THE GOALS (its source code, src/robomme/robomme_env/utils/task_goal.py)\n```python\n"
        + "\n\n".join(map(goal_template, TASKS)) + "\n```",
        "THE MEMORY MODULE (installed as arbiter_kb.memmod; generated from its source: signatures and "
        "documentation)\n```python\n" + api_doc() + "\n```",
        "SAMPLE EPISODES (train episodes run with no task program: the controller alone, with a task-agnostic "
        "record. For each: what the record holds, read through the API above, and what the controller did)\n"
        + DOSSIER.read_text().rstrip(),
        REQUIREMENTS])


# ---- model calls ----------------------------------------------------------------------------------------------------

def spent() -> float:
    return sum(float((json.loads(p.read_text()).get("usage") or {}).get("cost") or 0) for p in LOG.glob("*.json"))


def call(messages: list[dict]) -> tuple[str, dict]:
    from scripts.e4_opus_code import key  # reads OPENROUTER_API_KEY from the repo .env

    if spent() + RESERVE_USD > BUDGET_USD:
        raise SystemExit(f"budget stop: spent {spent():.2f} of {BUDGET_USD}")
    body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": SYSTEM}, *messages],
                       "max_tokens": 48000, "reasoning": {"max_tokens": 16000}}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, headers={
        "Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    usage = data.get("usage") or {}
    usage.update(latency_s=round(time.time() - t0, 1), model_returned=data.get("model"),
                 finish_reason=data["choices"][0].get("finish_reason"))
    return data["choices"][0]["message"]["content"], usage


def files_of(answer: str) -> dict[str, str]:
    """{task: code} of the ```python blocks that start with `# file: <Task>.py` (the last block of a task wins)."""
    out = {}
    for block in re.findall(r"```python\n(.*?)```", answer or "", re.S):
        m = re.match(r"\s*#\s*file:\s*(\w+)\.py", block)
        if m and m.group(1) in TASKS:
            out[m.group(1)] = block
    return out


def files_text(k: int) -> str:
    return "\n\n".join("```python\n" + (round_dir(k) / f"{t}.py").read_text().rstrip() + "\n```" for t in TASKS)


def save(name: str, record: dict) -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / f"{name}.json").write_text(json.dumps({"model": MODEL, "system": SYSTEM, **record}, indent=1) + "\n")


def _report(usage: dict, files: dict) -> None:
    print(json.dumps({**{k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "cost", "finish_reason")},
                      "files": sorted(files)}))


def _store(k: int, files: dict, previous: int | None) -> None:
    """Write round k; a task the answer left out keeps the previous round's file (round 0: that is an error)."""
    round_dir(k).mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        code = files.get(task)
        if code is None and previous is None:
            raise SystemExit(f"round {k}: no file for {task} in the answer (truncated?)")
        if code is None:
            code = (round_dir(previous) / f"{task}.py").read_text()
            print(f"{task}: no file in the answer; kept round {previous}")
        (round_dir(k) / f"{task}.py").write_text(code if code.endswith("\n") else code + "\n")


def write() -> None:
    if round_dir(0).exists() and any(round_dir(0).glob("*.py")):
        raise SystemExit(f"{round_dir(0)} exists")
    prompt = prompt_r0()
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"prompt_r0_{DESIGN}.txt").write_text(prompt)
    answer, usage = call([{"role": "user", "content": prompt}])
    save("r0", {"round": 0, "prompt": prompt, "answer": answer, "usage": usage})
    files = files_of(answer)
    _report(usage, files)
    _store(0, files, None)


def run_smoke(k: int) -> tuple[dict, dict]:
    warnings: dict = {}
    failed = smoke(round_dir(k), {t: v for t, v in json.loads(TASK_INFO.read_text()).items() if t in TASKS},
                   warnings=warnings)
    return failed, warnings


def lint_text(warnings: dict) -> str:
    return "\n".join(f"  {task}: {w}" for task, ws in warnings.items() for w in ws)


def history(k: int) -> list[dict]:
    """The round-0 prompt and round k's files as the designer's answer (no earlier rounds), as E5."""
    return [{"role": "user", "content": (DIR / f"prompt_r0_{DESIGN}.txt").read_text()},
            {"role": "assistant", "content": files_text(k)}]


def fix(k: int) -> None:
    failed, warnings = run_smoke(k)
    if not failed:
        print("smoke passes; no call")
        return
    prompt = ("These programs fail a run on synthetic frames:\n\n"
              + "\n\n".join(f"--- {t}.py\n{tb[-3000:]}" for t, tb in failed.items())
              + ("\n\nThe state lines of some programs contain things the controller cannot use:\n" + lint_text(warnings)
                 if warnings else "")
              + "\n\nFix them. Answer with the five complete files (unchanged ones too), each in its own ```python "
                "block whose first line is `# file: <Task>.py`.")
    answer, usage = call(history(k) + [{"role": "user", "content": prompt}])
    save(f"r{k}_fix", {"round": k, "prompt": prompt, "answer": answer, "usage": usage})
    files = files_of(answer)
    _report(usage, files)
    _store(k, files, k)


# ---- reading rows and dumps -----------------------------------------------------------------------------------------

def rows(run_dir: Path, arm_name: str) -> dict[str, list[dict]]:
    out = {task: [] for task in TASKS}
    for path in sorted(run_dir.rglob(f"*_{arm_name}/result.json")):
        row = json.loads(path.read_text())
        if row.get("arm") == arm_name and row.get("task") in out:
            out[row["task"]].append(row)
    for task in out:
        out[task].sort(key=lambda r: int(r["episode"]))
    return out


def cut(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n // 3] + "\n  ...\n" + text[-(2 * n) // 3:]


def tail(text: str, n: int) -> str:
    """The end of a text (a MEMORY text ends with its NEXT line), with its first line kept."""
    text = (text or "").strip()
    if len(text) <= n:
        return text
    head = text.splitlines()[0][:120]
    return head + "\n... " + text[-(n - len(head)):]


def one_line(text, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n] + " ..."


def rounded(value, digits: int = 3):
    """Floats of a nested value rounded (event data carries full-precision world coordinates)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    return value


def dump_of(dumps: Path, task: str, episode: int) -> dict:
    path = Path(dumps) / f"{task}_ep{episode}.pkl"
    if not path.is_file():
        raise SystemExit(f"no dump {path}: run the arm with MEMMOD_DUMP=<dir> and pass that directory")
    return rp.load(path)


def calls_of(row: dict) -> list[dict]:
    return [c for c in (row.get("policy") or {}).get("log") or [] if c.get("kind") == "decide"]


def header(row: dict) -> list[str]:
    term = row.get("terminal") or {}
    return [f"--- train ep{row['episode']}: {term.get('status') or row.get('outcome')} ({term.get('reason', '')}), "
            f"{len(calls_of(row))} decisions", f"  goal: {row.get('goal')}"]


# ---- the round-0 dossier --------------------------------------------------------------------------------------------

def record_text(memory, trace_chars: int, events: int) -> str:
    """What a replayed record holds, as a program would read it through the API."""
    mem = memory.mem
    lines = [f"  mem.exec_start() = {mem.exec_start()}; mem.now() = {mem.now()}; frames: demo "
             f"{len(mem.frames('demo'))}, exec {len(mem.frames('exec'))}", "  mem.inventory():"]
    lines += ["    " + json.dumps(o) for o in mem.inventory()]
    evs = mem.events()
    kinds: dict = {}
    for e in evs:
        kinds[(e.phase, e.kind)] = kinds.get((e.phase, e.kind), 0) + 1
    lines.append("  mem.events() counts: " + (", ".join(f"{p}.{k}: {n}" for (p, k), n in sorted(kinds.items())) or "none"))
    shown = [e for e in evs if e.kind not in ("appear", "hand_pause")] or evs
    lines.append(f"  events other than appear / hand_pause (first {events} of {len(shown)}):")
    lines += [f"    t={e.t} {e.phase} {e.kind} obj={e.obj} " + one_line(rounded({k: v for k, v in e.data.items() if k != 'obs'}), 110)
              for e in shown[:events]]
    lifts = mem.lifts()
    lines.append("  mem.lifts(): " + ("; ".join(f"{l.obj} t={l.t0}..{l.t1} dz={l.dz:.3f}" for l in lifts[:12]) or "none"))
    issues: dict = {}
    for r in mem.issues():
        issues.setdefault(r["flag"], []).append(r["t"])
    lines.append("  mem.issues(): " + ("; ".join(f"{f} x{len(ts)} (t={ts[0]}..{ts[-1]})" for f, ts in issues.items()) or "none"))
    for phase in ("demo", "exec"):
        if mem.frames(phase):
            lines.append(cut(rp.trace(memory, "ee", phase, every=8), trace_chars // 2))
    return "\n".join(lines)


def dossier(run_dir: Path, dumps: Path) -> None:
    by_task, parts = rows(run_dir, LEDGER_ARM), []
    for task in TASKS:
        task_rows = by_task[task][:DOSSIER_EPISODES]
        if len(task_rows) < DOSSIER_EPISODES:
            raise SystemExit(f"{task}: {len(task_rows)} {LEDGER_ARM} rows, need {DOSSIER_EPISODES}")
        parts.append(f"===== {task}")
        for row in task_rows:
            memory = rp.make(task, programs="ledger")
            dump = dump_of(dumps, task, int(row["episode"]))
            rp.replay(dump, memory)
            calls = calls_of(row)
            lines = header(row) + [record_text(memory, DOSSIER_TRACE_CHARS, DOSSIER_EVENTS), "  mem.commands():"]
            lines += [f"    #{c.index} {c.label} ({c.action[:80]}) point={c.point} obj={c.obj} -> {c.result}, "
                      f"{c.n_frames} frames" + (f" {sorted(c.flags)}" if c.flags else "") for c in memory.mem.commands()[:30]]
            if calls and calls[0].get("segment"):
                k = min(1, len(calls) - 1)
                lines.append(f"  the controller's observation text at its {('first', 'second')[k]} decision (start):\n    "
                             + one_line(calls[k].get("segment"), 700))
            parts.append("\n".join(lines))
    DIR.mkdir(parents=True, exist_ok=True)
    DOSSIER.write_text("\n\n".join(parts) + "\n")
    print(f"{DOSSIER}: {len(DOSSIER.read_text())} characters")


# ---- feedback from train rows ---------------------------------------------------------------------------------------

def episode_log(row: dict) -> str:
    calls = calls_of(row)
    followed = [c.get("followed") for c in calls]
    lines = header(row)
    lines.append(f"  the controller did what NEXT said in {sum(f is True for f in followed)} of {len(calls)} decisions; "
                 f"against it in {sum(f is False for f in followed)}; no NEXT in {sum(f is None for f in followed)}")
    body = []
    for d, c in zip(row.get("decisions") or [], calls):
        body.append(f"[decision {d.get('index')}] t={d.get('t_from')}..{d.get('t_to')}  MEMORY (end):")
        body.extend("    " + s for s in tail(c.get("memory_before") or "", MEMORY_CHARS).splitlines())
        if c.get("followed") is not True:  # the controller's own words matter where it did not follow
            body.append("  controller saw (end): " + one_line((c.get("segment") or "")[-OBS_CHARS:], OBS_CHARS))
            body.append("  controller answered: " + one_line(c.get("raw"), ANSWER_CHARS))
        body.append(f"  command: {c.get('command')}  followed NEXT: {c.get('followed')}  result: {d.get('result')} "
                    f"{d.get('error') or ''}".rstrip())
    errors = (row.get("policy") or {}).get("memory_errors") or []
    tb = ("\n  program exceptions (first):\n" + errors[0]["traceback"]) if errors else ""
    return "\n".join(lines) + "\n" + cut("\n".join(body), EPISODE_CHARS) + tb


def raw_trace(dumps: Path, task: str, row: dict, k: int) -> str:
    """The data-quality flags of one episode and the hand's raw trace over its last decisions, from its dump."""
    memory = rp.make(task, programs=str(round_dir(k)))
    rp.replay(dump_of(dumps, task, int(row["episode"])), memory)
    issues = [f"t={r['t']} {r['where']} {r['flag']}" for r in memory.mem.issues()]
    parts = ["  DATA-QUALITY FLAGS: " + ("; ".join(issues[:40]) or "none")]
    cmds = memory.mem.commands()
    t0 = cmds[-4].t if len(cmds) >= 4 else None  # the failure window: the last four commands
    if memory.mem.frames("demo"):
        parts.append(cut(rp.trace(memory, "ee", "demo", every=8), TRACE_CHARS // 2))
    parts.append("  the last commands:\n" + cut(rp.trace(memory, "ee", "exec", every=5, t0=t0), TRACE_CHARS // 2))
    return "\n".join(parts)


def feedback(run_dir: Path, k: int, dumps: Path) -> tuple[str, dict]:
    by_task, parts, counts = rows(run_dir, arm(k)), [], {}
    _, warnings = run_smoke(k)
    for task in TASKS:
        task_rows = by_task[task]
        if not task_rows:
            raise SystemExit(f"no {arm(k)} rows for {task}")
        failed = [r for r in task_rows if not r.get("success")]
        counts[task] = [len(task_rows) - len(failed), len(task_rows)]
        n_err = sum(bool((r.get("policy") or {}).get("memory_errors")) for r in task_rows)
        text = (f"===== {task}: {counts[task][0]} of {counts[task][1]} succeeded"
                + (f"; the program raised exceptions in {n_err} episodes" if n_err else "") + "\n"
                + "\n".join(f"  ep{r['episode']} ({'success' if r.get('success') else 'failed'}): {r.get('goal')}"
                            for r in task_rows))
        if warnings.get(task):
            text += "\nSTATE LINES the controller cannot use:\n" + lint_text({task: warnings[task]})
        if failed:
            text += ("\nLOGS OF FAILED EPISODES (each decision: the end of the MEMORY text shown, with its NEXT line; "
                     "the command and whether it did what NEXT said; its result; where the controller did not follow, "
                     f"also the end of what it saw and its answer). For the first {TRACED}, the record's data-quality "
                     "flags and the raw trace of the hand follow the log.\n"
                     + "\n\n".join(episode_log(r) + ("\n" + raw_trace(dumps, task, r, k) if i < TRACED else "")
                                   for i, r in enumerate(failed[:MAX_FAILED])))
        parts.append(text)
    return "\n\n".join(parts), counts


def revise(run_dir: Path, k: int, dumps: Path) -> None:
    text, counts = feedback(run_dir, k, dumps)
    prompt = REVISE.format(n=max(c[1] for c in counts.values()), feedback=text)
    answer, usage = call(history(k) + [{"role": "user", "content": prompt}])
    save(f"r{k + 1}", {"round": k + 1, "from_round": k, "train_counts": counts, "prompt": prompt, "answer": answer,
                       "usage": usage})
    files = files_of(answer)
    _report(usage, files)
    _store(k + 1, files, k)


def select(run_dir: Path, k_max: int) -> None:
    curve, final = {}, PROGRAMS / DESIGN
    for k in range(k_max + 1):
        by_task = rows(run_dir, arm(k))
        curve[arm(k)] = {t: [sum(bool(r.get("success")) for r in by_task[t]), len(by_task[t])] for t in TASKS}
        curve[arm(k)]["total"] = [sum(v[0] for v in curve[arm(k)].values()), sum(v[1] for v in curve[arm(k)].values())]
    best = max(range(k_max + 1), key=lambda k: (curve[arm(k)]["total"][0], -k))
    curve["selected_round"] = best
    curve["best_round_per_task (not used)"] = {
        t: max(range(k_max + 1), key=lambda k: (curve[arm(k)][t][0], -k)) for t in TASKS}
    final.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        shutil.copy(round_dir(best) / f"{task}.py", final / f"{task}.py")
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"train_curve_{DESIGN}.json").write_text(json.dumps(curve, indent=1) + "\n")
    print(json.dumps(curve, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prompt":
        print(prompt_r0())
    elif cmd == "dossier":
        dossier(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "write":
        write()
    elif cmd == "smoke":
        bad, warn = run_smoke(int(sys.argv[2]))
        print("SMOKE PASS" if not bad else "SMOKE FAIL\n" + "\n".join(f"--- {t}\n{tb}" for t, tb in bad.items()))
        if warn:
            print("LINT\n" + lint_text(warn))
    elif cmd == "fix":
        fix(int(sys.argv[2]))
    elif cmd == "revise":
        revise(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "select":
        select(Path(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "spend":
        print(f"{spent():.4f}")
    else:
        raise SystemExit(__doc__)
