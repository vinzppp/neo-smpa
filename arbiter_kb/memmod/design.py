"""Design-time support for the model that writes task programs: the API description (generated from the code, so it
cannot drift from it), and a smoke run of a programs directory on synthetic frames."""
from __future__ import annotations

import dataclasses
import inspect
import re
import traceback

import numpy as np

from ..params import Params
from ..types import EpisodeMeta, FrameObs, ObjObs
from . import api, beliefs, facts, timeline
from .module import MemoryModule, program_path


def _fields(cls) -> str:
    names = {f.name for f in dataclasses.fields(cls)}
    lines = [line.strip() for line in inspect.getsource(cls).splitlines()
             if re.match(r"\s+(\w+)\s*:", line) and re.match(r"\s+(\w+)", line).group(1) in names]
    doc = inspect.getdoc(cls) or ""
    doc = "" if doc.startswith(cls.__name__ + "(") else doc
    props = [f"{n}  # property" + (": " + " ".join(inspect.getdoc(p.fget).split()) if inspect.getdoc(p.fget) else "")
             for n, p in inspect.getmembers(cls, lambda x: isinstance(x, property))]
    methods = [f"def {n}{inspect.signature(fn)}: ...  # {' '.join((inspect.getdoc(fn) or '').split())}"
               for n, fn in inspect.getmembers(cls, inspect.isfunction) if not n.startswith("_")]
    body = ([f'"""{doc}"""'] if doc else []) + lines + props + methods
    return f"class {cls.__name__}:\n" + "\n".join("    " + s for s in body)


def api_doc() -> str:
    """The text a designer model receives about the memory module: what it is, the query API, the result types."""
    mem = [f"    def {n}{inspect.signature(fn)}: ...\n        # {' '.join((inspect.getdoc(fn) or '').split())}"
           for n, fn in inspect.getmembers(api.Memory, inspect.isfunction) if not n.startswith("_")]
    order = {n: k for k, n in enumerate(api.Memory.__dict__)}
    mem.sort(key=lambda s: order.get(re.match(r"\s+def (\w+)", s).group(1), 999))
    parts = [
        "# arbiter_kb.memmod.api\n" + inspect.getdoc(api),
        "class Memory:\n    # " + inspect.getdoc(api.Memory) + "\n    task: str\n    cache: dict  # free for your "
        "program; cleared at the start of every episode\n" + "\n".join(mem),
        _fields(api.TaskView),
        "# result types\n" + "\n\n".join(_fields(c) for c in (
            timeline.FrameRec, timeline.CommandRec, facts.Event, facts.Path, facts.Segment, facts.Lift,
            beliefs.Answer)),
        "# arbiter_kb.types (world frame: +x forward, +y the robot's left, +z up, metres)\n"
        + "\n\n".join(_fields(c) for c in (FrameObs, ObjObs)),
        "# data-quality flags\n" + inspect.getdoc(timeline).split("\n\n", 2)[2],
    ]
    return "\n\n".join(parts)


LINT = [(re.compile(r"-?\d\.\d{3,}"), "a number with three or more decimals (a world coordinate?)"),
        (re.compile(r"\bt\s*=\s*\d"), "a timestep (t=...): the controller cannot use record times")]
LINT_ID = "an object id: the controller sees objects by kind and pixel, not by the record's ids"


def lint_state(lines, ids=()) -> list[str]:
    """What in a view's state lines the action model cannot use: LINT, and any of the record's object ids. [] when
    clean."""
    out = []
    checks = LINT + [(re.compile(r"(?<![\w])(?:" + "|".join(re.escape(i) for i in ids) + r")(?![\w])"), LINT_ID)] * bool(ids)
    for line in lines or []:
        for pattern, what in checks:
            m = pattern.search(str(line))
            if m and not any(w.startswith(what) for w in out):
                out.append(f"{what}; e.g. {m.group(0)!r} in {str(line)[:100]!r}")
    return out


def smoke(programs, tasks: dict, n_decisions: int = 8, warnings: dict | None = None) -> dict:
    """Run every task program of a directory on synthetic frames through every interface method.
    tasks: {task: {"goals": [...], "menu": [...]}}. Returns {task: traceback} for the programs that are missing,
    raise, or return something other than a TaskView; {} when all pass. If `warnings` is a dict it receives
    {task: [lint messages]} about the state lines (lint_state); warnings do not fail the run."""
    failed = {}
    rng = np.random.default_rng(0)
    objs = [("cube_red", "cube", {"color": "red"}), ("cube_blue", "cube", {"color": "blue"}),
            ("bin_0", "container", {}), ("bin_1", "container", {}), ("target_0", "target", {}),
            ("target_1", "target", {}), ("button", "button", {}), ("waypoint_0", "waypoint", {})]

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

    for task, info in tasks.items():
        if not program_path(programs, task).is_file():
            failed[task] = f"no file {program_path(programs, task)}"
            continue
        try:
            m = MemoryModule(Params(), task, programs=programs)
            m.reset(EpisodeMeta("robomme_common", 0, "train", info["goals"][0], objs, None, None))
            m.feed(frames(0, 60, True) + frames(60, 1, False))
            t = 61
            for i in range(n_decisions):
                m.set_menu(info["menu"])
                m.note_segment(f"t={t}")
                m.text()
                if warnings is not None and m.last_view is not None:
                    for w in lint_state(m.last_view.state, [o[0] for o in objs if "_" in o[0]]):
                        if not any(w[:30] == x[:30] for x in warnings.setdefault(task, [])):
                            warnings[task].append(w)
                label = info["menu"][i % len(info["menu"])]["label"]
                m.chose({"choice": label, "point": [int(rng.integers(0, 256)), 120]} if i % 3 else
                        ({"choice": label, "point": None} if i % 5 else None), info["menu"])
                m.executed("executed" if i % 4 else "failed: no object at point", "ongoing")
                m.feed(frames(t, 15, False) if i % 2 else [])
                t += 15
            m.text()
            if m.errors:
                failed[task] = m.errors[0]["traceback"]
        except Exception:
            failed[task] = traceback.format_exc()
    return failed
