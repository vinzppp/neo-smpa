"""Memory module in three layers (design: "Memory 模组架构设计", 2026-12-09).

L1 timeline.py   append-only record of one episode: frames, commands, meta, with data-quality flags.
L2 facts.py      task-agnostic derived facts: events, holding, paths, arrivals, lifts, command statistics.
   beliefs.py    providers of relation beliefs behind one interface (the BSG is one of them).
L3 api.py        the query API a task program uses, the TaskView it returns, and the renderer with two guards.
   module.py     the harness adapter (reset / feed / set_menu / note_segment / text / chose / executed).
   replay.py     offline replay of recorded episodes and the raw-trace probe.

Everything is deterministic and calls no model. A task program is one file `<Task>.py` with `view(mem) -> TaskView`.
"""
from .api import Answer, Memory, TaskView, render  # noqa: F401
from .module import MemoryModule  # noqa: F401
