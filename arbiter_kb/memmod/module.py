"""The harness adapter: the same interface as the other memory arms (reset / feed / set_menu / note_segment / text /
chose / executed), built from the three layers plus one task program.

programs: a directory with one `<Task>.py` per task, each defining `view(mem) -> TaskView`; a bare name is a
          directory under arbiter_kb/memmod/programs/.
belief:   "bsg" | "simple" | "none" (beliefs.py). This is the BSG ablation switch.

If the task program is missing or raises, text() falls back to a task-agnostic ledger and says so; the error is kept
in `errors`. programs="ledger" is the no-program mode (ledger only, by design). With MEMMOD_DUMP=<dir> every call is
recorded to <dir>/<Task>_ep<episode>.pkl in the bsg2 dump format ({"task", "meta", "record"}), which replay.py reads.
text() is computed once per state (it is cached until the next feed / set_menu / chose / executed) and the dump holds
exactly one ("text", ...) item per decision: the text as it stands when the command is chosen (if frames arrive
between the first text() of a decision and chose(), the item is replaced by the later text).
"""
from __future__ import annotations

import functools
import importlib.util
import os
import pickle
import traceback
from pathlib import Path

from ..params import Params
from ..types import EpisodeMeta, FrameObs
from . import primitives
from .api import Memory, TaskView, render
from .beliefs import PROVIDERS
from .facts import Facts
from .timeline import Timeline

PROGRAMS = Path(__file__).resolve().parent / "programs"
LEDGER = "ledger"  # reserved programs name: no task program, the task-agnostic ledger only
# a mode runs another set's programs as view(mem, commit=...), its other keywords set by primitives.options, on the
# observation bridge it names (stress/common_scene)
MODES = {"prim1": ("prim", {"commit": True}, "memi_slots"),
         "prim1f": ("prim", {"commit": True, "places": "flat"}, "memi_slots"),
         "primc": ("primc", {"commit": True, "places": "flat", "checks": True}, "memi_slots"),
         # primc on simulator rows: they carry no perception slot, so memi_slots would drop every cube, container and
         # target (common_observation.VisualTracks); memi_named gives them the geometric tracks d1 runs on
         "primcn": ("primc", {"commit": True, "places": "flat", "checks": True}, "memi_named"),
         # the Opus step tables (programs/rci, which set places and checks themselves) with the demo-grasp anchor
         # followed by geometry, not by the detector's class, and a pick whose anchor was lost while moving logged
         # (primitives.bind_once, anchors.RepickMachine(geometry=True)); for HODOR perception (test 2)
         "rcig": ("rci", {"follow": "geometry"}, "memi_slots"),
         # the same tables for an executor that is asked again every few steps (primitives.run, `stream`): rcigs on
         # perceived rows (as rcig), rcis on simulator rows (as rci on memi_named; for offline checks only)
         # rcigs also follows swapped containers with the subset tracker (primitives._match_subset)
         "rcigs": ("rci", {"follow": "geometry", "stream": True, "tracker": "subset"}, "memi_slots"),
         "rcis": ("rci", {"stream": True}, "memi_named"),
         # rcigs with the three principles of ai/plans/pi05_exec.md ("方法修改"): a role is decided by several kinds
         # of evidence and never by the detector's class alone, a role that is not known is said so (no point: the
         # executor gets the benchmark's sentence without coordinates) and a wait step ends by measured motion
         "rcigu": ("rci", {"follow": "geometry", "stream": True, "tracker": "subset", "evidence": True},
                   "memi_slots"),
         # rcigu plus the timed steps (rules T1, T2): a wait ends `lead` steps before the event the goal names;
         # lead: the steps pi0.5 takes from a press sentence to the press (median measured, ai/plans/pi05_exec.md)
         "rcigt": ("rci", {"follow": "geometry", "stream": True, "tracker": "subset", "evidence": True, "timed": True,
                   "lead": 30}, "memi_slots")}


def program_path(programs: str | Path, task: str) -> Path:
    root = Path(MODES.get(str(programs), (programs,))[0])
    root = root if root.is_dir() else PROGRAMS / str(root)
    return root / f"{task}.py"


def fingerprint(programs: str | Path, task: str, belief: str) -> str:
    """sha256 over the framework's source files, the task program (a mode: the program it runs, and the mode's name)
    and the belief provider's name (provenance)."""
    import hashlib

    h = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(path.read_bytes())
    path = program_path(programs, task)
    h.update(path.read_bytes() if path.is_file() else b"(no program)")
    h.update(belief.encode())
    if str(programs) in MODES:
        h.update(str(programs).encode())
    return h.hexdigest()


def load_program(programs: str | Path, task: str):
    """The `view` function of <programs>/<task>.py, or None if there is no such file."""
    path = program_path(programs, task)
    root = path.parent
    if str(programs) == LEDGER or not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"memmod_program_{root.name}_{task}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    keywords = MODES.get(str(programs), (None, {}))[1]
    if not keywords:
        return module.view
    own = {k: v for k, v in keywords.items() if k == "commit"}  # the recipe's own argument
    rest = {k: v for k, v in keywords.items() if k != "commit"}  # the mode switches: only through primitives.options
    if not rest:
        return functools.partial(module.view, **own)

    def view(mem):
        with primitives.options(**rest):
            return module.view(mem, **own)
    return view


class MemoryModule:
    def __init__(self, params: Params | None = None, task: str = "", programs: str | Path = "ref",
                 belief: str = "bsg", tau: float = 0.8, stall_n: int = 3):
        self.params, self.task = params or Params(), task
        self.programs, self.belief_name, self.tau, self.stall_n = programs, belief, tau, stall_n
        self.program = load_program(programs, task)
        self.timeline = Timeline()
        self.facts = Facts(self.timeline, self.params)
        self.provider = PROVIDERS[belief](self.params)
        self.mem = Memory(task, self.timeline, self.facts, self.provider)
        self.errors: list[dict] = []
        self.dump_path: str | None = None
        self.record: list[tuple] = []
        self.meta: EpisodeMeta | None = None
        self.last_view: TaskView | None = None
        self._text: str | None = None  # cache of text() for the current state
        self._text_due = False  # a set_menu has come and this decision's text is not in the dump yet
        self._text_at: int | None = None  # index in `record` of this decision's text item

    # ---- harness interface ----------------------------------------------------------------------------------------
    def reset(self, meta: EpisodeMeta) -> None:
        self.meta, self.record, self.errors, self.last_view = meta, [], [], None
        self._text, self._text_due, self._text_at = None, False, None
        root = os.environ.get("MEMMOD_DUMP")
        if root:
            os.makedirs(root, exist_ok=True)
            self.dump_path = os.path.join(root, f"{self.task}_ep{meta.episode}.pkl")
        self.timeline.reset(meta)
        self.facts.reset()
        self.provider.reset(meta)
        self.mem.cache.clear()

    def feed(self, frames: list[FrameObs]) -> None:
        self._rec(("feed", list(frames)))
        for frame in frames:  # one frame at a time through all layers, so no fact can see a later frame
            rec = self.timeline.add_frames([frame])[0]
            self.facts.step(rec)
            self.provider.step(rec.obs)
        self.mem.cache.pop("_view", None)
        self._text = None

    def set_menu(self, menu: list) -> None:
        self._rec(("menu", list(menu or [])))
        self.timeline.set_menu(menu)
        self._text, self._text_due, self._text_at = None, True, None

    def note_segment(self, segment: str) -> None:
        self.timeline.note_segment(segment)

    def chose(self, command: dict | None, menu: list) -> None:
        if self._text_due:  # no text() was asked for at this decision: record it, so the dump stays aligned
            self.text()
        elif self._text_at is not None and self.dump_path:  # frames came after this decision's text: keep the latest
            self.record[self._text_at] = ("text", self.text())
        self._text_at = None
        self._rec(("chose", command, list(menu or [])))
        self.timeline.chose(command, menu)
        self._text = None

    def executed(self, result: str, status: str) -> None:
        self._rec(("executed", result, status))
        self.timeline.executed(result, status)
        self._text = None

    def view(self) -> TaskView | None:
        """The task program's view of the current state (None if there is no program or it raised)."""
        if self.program is None:
            return None
        try:
            view = self.program(self.mem)
            if not isinstance(view, TaskView):
                raise TypeError(f"view() returned {type(view).__name__}, not TaskView")
            return view
        except Exception:
            if len(self.errors) < 20:
                self.errors.append({"t": self.mem.now(), "traceback": traceback.format_exc()[-3000:]})
            return None

    def text(self) -> str:
        if self._text is not None:
            return self._text
        self.last_view = view = self.view()
        if view is None:
            reason = "no task program" if self.program is None else "the task program raised an error"
            view = TaskView([f"({reason}; task-agnostic record only)", *self._ledger()], None)
        self._text = text = render(view, self.mem, self.tau, self.stall_n)
        if self._text_due:
            self._text_due = False
            self._rec(("text", text))
            self._text_at = len(self.record) - 1 if self.dump_path else None
        return text

    # ---- fallback and dump ----------------------------------------------------------------------------------------
    def _ledger(self) -> list[str]:
        counts = self.mem.counts()
        lines = ["Executed commands per option: " + (", ".join(f"{k}: {n}" for k, n in sorted(counts.items())) or "none")]
        held = self.mem.held()
        lines.append(f"In the gripper: {held or 'nothing'}")
        lines += [f"  [{oid}] {self.mem.cls(oid)} at pixel {self.mem.pixel(oid)}"
                  + ("" if self.mem.visible(oid) else " (not visible now; last seen)")
                  for oid in self.mem.objects() if self.mem.pixel(oid) is not None][:8]
        return lines

    def _rec(self, item: tuple) -> None:
        if not self.dump_path:
            return
        self.record.append(item)
        if item[0] in ("text", "chose", "executed"):
            with open(self.dump_path, "wb") as f:
                pickle.dump({"task": self.task, "meta": self.meta, "record": self.record}, f)
