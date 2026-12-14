"""The nine arms of the "memory or policy?" study (main NOTES 7327cf1, "Arms").

Arm ids: <memory>_<policy> with memory fh (MEMI's FullHist conversation), ld (preregistered
deterministic ledger), mm (MEMI's fields, carried by the model), kb (frozen ArbiterKB, phase-safe)
and policy g (generic) / m (MEMI's subgoal text after the mechanical split); plus "memi" (stock).

Every factorial arm sends: system = MEMI's FullHist scaffold + MEMORY_NOTES[memory] + POLICY_HEAD +
policy text.  Fresh-call arms (ld, mm, kb) append MEMORY_HEAD + memory text to MEMI's decide turn;
fh keeps MEMI's one-conversation history.  So the policy text depends only on (task, policy) and
the memory note and payload only on the memory and the observations (fairness audit:
scripts/mop_fairness.py).
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

from common_policy import GENERIC_FACTORIAL_POLICY, MEMORY_NOTE

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "results/memory_or_policy/g0/memi_split"
MEMORIES, POLICIES = ("fh", "ld", "mm", "kb"), ("g", "m")
ARMS = tuple(f"{m}_{p}" for m in MEMORIES for p in POLICIES) + ("memi",)
# Exploratory E1 arms (not part of the preregistered study): bsg2 = task-specific belief scene graph view with the
# matched policy; gen = memory policy and action policy generated once per episode by the controller's model.
E1_ARMS = ("bsg2_m", "gen", "opus_code_m")  # opus_code_m: E4, memory module written once by Claude Opus 5.5
# E5 blind_code_m: memory module written and revised by Claude Opus 5.5 from train feedback only
# (scripts/e5_blind_code.py). Round arms bc_r0, bc_r1, ... and the frozen arm blind_code_m each load
# arbiter_kb/blind_code/<arm>.py (class MemoryModule) with the matched policy.
BLIND_DIR = ROOT / "arbiter_kb/blind_code"


def is_blind(arm: str) -> bool:
    import re

    return re.fullmatch(r"blind_code_m(_[bc])?|bc[bc]?_r\d+", arm) is not None


# memmod arms (arbiter_kb/memmod, the three-layer memory module): mem3_m = reference task programs + BSG beliefs;
# mem3s_m / mem3n_m = the same with the simple last-observation provider / no provider (the BSG ablation);
# mem3x<dir>_m, mem3sx<dir>_m, mem3nx<dir>_m = task programs from arbiter_kb/memmod/programs/<dir>/ (lower-case
# letters and digits), e.g. mem3xd1r0_m for a designer's round 0. mem3xledger_m = no task program (the task-agnostic
# ledger only; used to record sample episodes for a designer). A "d" before the x (mem3d_m, mem3dxd1_m) is the
# program-direct diagnostic arm: the NEXT line of the MEMORY text is executed without asking the controller; at a
# decision whose text has no usable NEXT (the program cannot tell, raised, or named a label that is not on the menu)
# the controller is asked as in the normal arm and the call is logged with "fallback": true. Report its success
# both overall and for episodes without any fallback.
# Two more modes in the same place, both with the controller (experiments/memmod_design/PREREG.md):
#   "p" (mem3pxd1_m)  NEXT-priority: the same MEMORY text; in the system note the clause "the latest steps remain
#                     authoritative for what is visible now" is replaced by an instruction to send NEXT's command.
#   "r" (mem3rxd1_m)  clause removed (perceived run, experiments/memmod_d1_perceived_*): the same MEMORY text; in the
#                     system note the clause "the latest steps remain authoritative for what is visible now" is
#                     deleted and nothing is put in its place (MEM3_NOCLAUSE_NOTE).
#   "o" (mem3oxd1_m)  status-only: the system prompt is unchanged; the MEMORY text is shown without its NEXT line,
#                     without the UNCERTAIN line and without the state lines that tell the action (status_only()).
MEM3 = re.compile(r"mem3([sn])?([dpor])?(?:x([a-z0-9]+))?_m")
_AUTHORITATIVE = ("Use the snapshot as the episode history; the latest steps\n"
                  "remain authoritative for what is visible now.")
assert _AUTHORITATIVE in MEMORY_NOTE
MEM3_NEXT_NOTE = MEMORY_NOTE.replace(_AUTHORITATIVE, (
    "Use the snapshot as the episode history. Its last line, NEXT, names the\n"
    "command to send now: answer with exactly that choice and point, unless that choice is not on the menu."))
MEM3_NOCLAUSE_NOTE = MEMORY_NOTE.replace(_AUTHORITATIVE, "Use the snapshot as the episode history.")
# State lines that tell the controller what to do, as the frozen d1 programs write them (the list was written after
# reading d1's texts on train 60-99; it is a filter for that design, not a general rule).
ACTION_LINES = [re.compile(p, re.I) for p in (
    r"^\s*(next|rule)\b", r"\bdo not\b", r"\bkeep (choosing|waiting)\b", r"\b(press|put)\b[^.;]*\bnow\b",
    r"\bpress the button only\b", r"\bonly the button press is left\b")]


def status_only(text: str) -> str:
    """The MEMORY text without the lines that tell the action: the NEXT line, the UNCERTAIN line (it lists
    commands) and the state lines matching ACTION_LINES. The header, the other state lines, "Recent commands" and
    the STALLED line stay. If NEXT carried a point and a kept state line refers to it ("the NEXT point"), one
    line gives that pixel as a place; otherwise the point is dropped with the NEXT line."""
    from arbiter_kb.memmod.replay import next_of

    lines = (text or "").splitlines()
    nxt = next_of(text or "")
    keep = [lines[0]] if lines else []
    for line in lines[1:]:
        s = line.strip()
        if s.startswith(("NEXT", "UNCERTAIN")):
            continue
        if not s.startswith(("Recent commands", "STALLED")) and any(p.search(s) for p in ACTION_LINES):
            continue
        keep.append(line)
    if nxt is not None and nxt[1] is not None and any("NEXT point" in s for s in keep):
        keep.append(f"The place the lines above call 'the NEXT point' is pixel [{nxt[1][0]}, {nxt[1][1]}].")
    return "\n".join(keep)


def is_mem3(arm: str) -> bool:
    return MEM3.fullmatch(arm) is not None


def mem3_config(arm: str) -> tuple[str, str]:
    """(programs directory name, belief provider) of a memmod arm."""
    kind, _, programs = MEM3.fullmatch(arm).groups()
    return programs or "ref", {None: "bsg", "s": "simple", "n": "none"}[kind]


def mem3_mode(arm: str) -> str | None:
    """"d" (direct), "p" (NEXT-priority), "r" (clause removed), "o" (status-only) or None (the normal arm)."""
    return MEM3.fullmatch(arm).group(2)


def mem3_direct(arm: str) -> bool:
    return mem3_mode(arm) == "d"


def direct_fallback() -> bool:
    """Whether a direct arm asks the controller at a decision without a usable NEXT. MEMMOD_FALLBACK (set from the
    manifest's direct_fallback by common_harness_pod): "controller" (default: ask it) or "none" (no model call and no
    command: common_episode ends the episode there with outcome "no_next", a task failure)."""
    import os

    mode = os.environ.get("MEMMOD_FALLBACK") or "controller"
    if mode not in ("controller", "none"):
        raise SystemExit(f"MEMMOD_FALLBACK={mode!r}; known: 'controller', 'none'")
    return mode == "controller"


class GuardedMemory:
    """Runs a blind_code module; an exception in it is recorded (traceback) instead of ending the episode as an
    infrastructure error. text() then returns a fixed error line, so the episode goes on and is scored."""

    def __init__(self, inner):
        self.inner, self.errors = inner, []

    def _call(self, name, *args):
        import traceback

        try:
            return getattr(self.inner, name)(*args)
        except Exception:
            if len(self.errors) < 20:
                self.errors.append({"method": name, "traceback": traceback.format_exc()[-3000:]})
            return None

    def reset(self, meta):
        self._call("reset", meta)

    def feed(self, frames):
        self._call("feed", frames)

    def set_menu(self, menu):
        self._call("set_menu", menu)

    def note_segment(self, segment):
        self._call("note_segment", segment)

    def chose(self, command, menu):
        self._call("chose", command, menu)

    def executed(self, result, status):
        self._call("executed", result, status)

    def text(self):
        out = self._call("text")
        return out[:8000] if isinstance(out, str) else "(the memory module failed to produce text)"
POLICY_HEAD = "\n\nTASK POLICY\n"
# P-generic = factorial P0 with one phrase changed (orchestrator ruling 2026-11-01): FullHist has no snapshot.
assert GENERIC_FACTORIAL_POLICY.count("the memory snapshot") == 1
GENERIC_POLICY = GENERIC_FACTORIAL_POLICY.replace("the memory snapshot", "the memory given to you")
MEMORY_HEAD = "\n\nMEMORY\n"

MM_NOTE = """

MEMORY-ARM OVERRIDE
Each request in this arm is a fresh conversation: earlier user and assistant
turns are not present. Instead, you keep a memory between decisions. Under
MEMORY, POLICY PROMPT FOR MEMORY declares each memory field and how to keep it,
and MEMORY CARRIED IN gives the values you wrote at the previous decision step.
The latest steps remain authoritative for what is visible now. Besides choice
and point, answer `memory_updates`: a list with one {"field", "value"} entry per
declared field whose value changes at this decision step; a field not listed
keeps its value, an empty value clears it, and a step that changes nothing
answers []. Answer with JSON only:
{"choice": "<label>", "point": [y, x] or null, "memory_updates": [{"field": "...", "value": "..."}]}
"""
MEMORY_NOTES = {"fh": "", "ld": MEMORY_NOTE, "kb": MEMORY_NOTE, "mm": MM_NOTE, "bsg2": MEMORY_NOTE, "gen": MM_NOTE,
                "opus": MEMORY_NOTE, "blind": MEMORY_NOTE, "mem3": MEMORY_NOTE, "mem3p": MEM3_NEXT_NOTE,
                "mem3r": MEM3_NOCLAUSE_NOTE}
ANSWER_HEAD = "\n\nAnswer with "
# The last line of a fresh-call turn: MEMI's own for ld / kb; for mm the same with memory_updates, so the
# turn and the system note ask for one format.
ANSWER_LINES = {"ld": 'Answer with {"choice": "<label>", "point": [y, x] or null}.',
                "kb": 'Answer with {"choice": "<label>", "point": [y, x] or null}.',
                "mm": 'Answer with {"choice": "<label>", "point": [y, x] or null, '
                      '"memory_updates": [{"field": "...", "value": "..."}]}.'}
ANSWER_LINES["bsg2"] = ANSWER_LINES["kb"]
ANSWER_LINES["gen"] = ANSWER_LINES["mm"]
ANSWER_LINES["opus"] = ANSWER_LINES["kb"]
ANSWER_LINES["blind"] = ANSWER_LINES["kb"]
ANSWER_LINES["mem3"] = ANSWER_LINES["kb"]


def policy_text(task: str, policy: str) -> str:
    """P-generic (factorial P0, one phrase changed) or P-matched (MEMI's subgoal text, split rules 1-2, G0 output)."""
    if policy == "g":
        return GENERIC_POLICY
    if policy == "m":
        return (SPLIT_DIR / task / "policy_matched.txt").read_text()
    raise ValueError(policy)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def system_text(task: str, memory: str, policy: str) -> str:
    from memi.plan.prompts.fullhist import SYSTEM

    return SYSTEM + MEMORY_NOTES[memory] + POLICY_HEAD + policy_text(task, policy)


class MEMIFieldsMemory:
    """M-MEMI: MEMI's fields (name + description, unchanged) and the values the model carries."""

    def __init__(self, task: str, prompts_file: str):
        import json

        from memi.plan.policy_turn import entry

        self.entry = entry(json.loads(Path(prompts_file).read_text())[task])
        self.values: dict = {}

    def reset(self, meta) -> None:
        self.values = {}

    def feed(self, frames) -> None:
        pass

    def chose(self, command, menu) -> None:
        pass

    def executed(self, result, status) -> None:
        pass

    def update(self, answer_text: str) -> dict:
        from memi.llm.parse import parse_object
        from memi.plan.policy_turn import carry, updates
        from memi.plan.variables import field_names

        changes = updates(parse_object(answer_text) if answer_text else None)
        self.values = carry(field_names(self.entry), self.values, changes)
        return changes

    def text(self) -> str:
        from memi.plan.policy_turn import memory_text
        from memi.text import MEMORY

        line = memory_text(self.entry, self.values)
        return ("POLICY PROMPT FOR MEMORY\n" + self.entry[MEMORY].rstrip()
                + "\nMEMORY CARRIED IN\n" + (f"  {line}" if line else "  (empty)"))


def make_memory(memory: str, task: str, params, prompts_file: str):
    from arbiter_kb.mop_memory import KBMemory, PreregLedger

    if memory == "ld":
        return PreregLedger(params)
    if memory == "kb":
        return KBMemory(params)
    if memory == "mm":
        return MEMIFieldsMemory(task, prompts_file)
    if memory == "bsg2":
        from arbiter_kb.bsg2_memory import BSG2Memory

        return BSG2Memory(params, task)
    if memory == "blind":
        return None  # loaded by MopPolicy from arbiter_kb/blind_code/<arm>.py
    if memory == "opus":
        from arbiter_kb.opus_code_memory import OpusMemory

        return OpusMemory(params, task)
    raise ValueError(memory)


class MopPolicy:
    """One factorial arm. fh keeps a conversation; ld / mm / kb send a fresh request with a memory block."""

    def __init__(self, task: str, episode: int, settings, arm: str, params, prompts_file: str):
        from memi.llm.rollout_client import RolloutClient

        self.memory_kind, self.policy_kind = ("blind", "m") if is_blind(arm) else ("mem3", "m") if is_mem3(arm) else {
            "gen": ("gen", "gen"), "opus_code_m": ("opus", "m")}.get(arm) or arm.split("_")
        self.task, self.episode, self.arm = task, episode, arm
        self.mode = mem3_mode(arm) if self.memory_kind == "mem3" else None
        self.note_kind = {"p": "mem3p", "r": "mem3r"}.get(self.mode, self.memory_kind)
        self.system = system_text(task, self.note_kind, self.policy_kind)
        self.chat = RolloutClient(settings.model, settings.effort, settings.max_tokens, settings.timeout)
        self.model, self.effort = settings.model, settings.effort
        self.memory = None if self.memory_kind in ("fh", "mem3") else make_memory(self.memory_kind, task, params,
                                                                                 prompts_file)
        if self.memory_kind == "mem3":
            from arbiter_kb.memmod.module import MODES, MemoryModule, fingerprint

            programs, belief = mem3_config(arm)
            self.mem3 = MemoryModule(params, task, programs=programs, belief=belief)
            self.direct = mem3_direct(arm)
            self.bridge = MODES[programs][2] if programs in MODES else None  # a mode's own observation bridge
            if self.mem3.program is None and (programs != "ledger" or self.direct):
                raise ValueError(f"{arm}: no task program arbiter_kb/memmod/programs/{programs}/{task}.py")
            self.memory, self.module_sha256 = GuardedMemory(self.mem3), fingerprint(programs, task, belief)
        if self.memory_kind == "blind":
            import importlib.util

            path = BLIND_DIR / f"{arm}.py"
            spec = importlib.util.spec_from_file_location(f"blind_code_{arm}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.memory, self.module_sha256 = GuardedMemory(module.MemoryModule(params, task)), sha(path.read_text())
        if self.memory_kind == "bsg2":
            from arbiter_kb.bsg2_memory import enable_dump

            enable_dump(self.memory, task, episode)
        self.calls, self.n, self.messages = [], 0, []

    def start(self, task, goal, menu, has_demo=False):
        self.task, self.goal, self.n, self.has_demo, self.messages = task, goal, 0, bool(has_demo), []

    def reset_memory(self, meta):
        if self.memory is not None:
            self.memory.reset(meta)

    def observe(self, frames):
        if self.memory is not None:
            self.memory.feed(frames)

    def executed(self, command, result, status):
        if self.memory is not None:
            self.memory.executed(result, status)

    def _shown(self) -> str:
        """The MEMORY text as the controller sees it (status-only arms: without the lines that tell the action)."""
        text = self.memory.text()
        return status_only(text) if self.mode == "o" else text

    def _turn(self, segment, menu) -> list[dict]:
        from memi.plan.prompts.fullhist import decide_turn

        demo = self.has_demo and self.n == 0
        if self.memory_kind == "fh":
            goal = "" if self.messages else self.goal
            self.messages.append({"role": "user", "content": decide_turn(self.n, segment, menu, goal, demo=demo)})
            return list(self.messages)
        turn = decide_turn(self.n, segment, menu, self.goal, demo=demo)
        body = turn[:turn.rindex(ANSWER_HEAD)]
        user = body + MEMORY_HEAD + self._shown() + "\n\n" + ANSWER_LINES[self.memory_kind]
        return [{"role": "user", "content": user}]

    def decide(self, segment, menu):
        from memi.plan.policy_turn import parse_answer

        if hasattr(self.memory, "set_menu"):
            self.memory.set_menu(list(menu or []))
            self.memory.note_segment(segment)
        memory_before = self.memory.text() if self.memory is not None else None
        extra, direct = {}, None
        if self.memory_kind == "mem3":
            from arbiter_kb.memmod.replay import next_of

            nxt = next_of(memory_before or "")
            usable = nxt is not None and any(str(o.get("label")) == nxt[0] for o in menu or [])
            extra = {"segment": segment, "next": None if nxt is None else {"choice": nxt[0], "point": nxt[1]}}
            if self.mode == "o":  # memory_before stays the full text; this is what the controller was shown
                extra["memory_shown"] = status_only(memory_before or "")
            if self.direct and usable:
                direct = {"choice": nxt[0], "point": nxt[1]}
            elif self.direct:
                extra["fallback"] = True
        if direct is not None:
            text, rec, changes, cmd, status = None, {}, None, direct, "direct"
        elif self.memory_kind == "mem3" and self.direct and not direct_fallback():
            text, rec, changes, cmd, status = None, {}, None, None, "no_next"
        else:
            messages = self._turn(segment, list(menu or []))
            text, rec = self.chat.send(self.system, messages, f"oracle.mop_{self.arm}.{self.task}.episode{self.episode}")
            if self.memory_kind == "fh" and text:
                self.messages.append({"role": "assistant", "content": text})
            changes = self.memory.update(text) if self.memory_kind in ("mm", "gen") else None
            cmd, status = parse_answer(text, list(menu or []))
        if extra:
            nxt = extra["next"]
            try:  # did the controller do what NEXT said (same label; a point within 12 px)?
                extra["followed"] = None if nxt is None or cmd is None else bool(
                    str(cmd.get("choice")) == nxt["choice"] and (nxt["point"] is None or (
                        abs(float(cmd["point"][0]) - nxt["point"][0]) <= 12
                        and abs(float(cmd["point"][1]) - nxt["point"][1]) <= 12)))
            except (TypeError, ValueError, IndexError, KeyError):
                extra["followed"] = False
        if self.memory is not None:
            self.memory.chose(cmd, menu)
        self.calls.append({"kind": "decide", "index": self.n, "status": status, "raw": text, "command": cmd,
                           "memory_before": memory_before, "memory_updates": changes, **extra,
                           "policy_sha256": sha(policy_text(self.task, self.policy_kind)),
                           "memory_note_sha256": sha(MEMORY_NOTES[self.note_kind]), **rec})
        self.n += 1
        return cmd

    def summary(self):
        from memi.llm.rollout_client import TOKEN_FIELDS

        usage = {k: sum(int(c.get(k) or 0) for c in self.calls) for k in TOKEN_FIELDS}
        usage["latency"] = round(sum(float(c.get("latency") or 0) for c in self.calls), 3)
        return {"name": self.arm, "memory_kind": self.memory_kind, "policy_kind": self.policy_kind,
                "policy_sha256": sha(policy_text(self.task, self.policy_kind)),
                "system_sha256": sha(self.system), "model": self.model, "effort": self.effort,
                "models_returned": sorted({c.get("model_returned", "") for c in self.calls} - {""}),
                "calls": dict(Counter(c["kind"] for c in self.calls)),
                "statuses": dict(Counter(c["status"] for c in self.calls)), "usage": usage, "log": self.calls,
                **({"memory_module_sha256": self.module_sha256, "memory_errors": self.memory.errors}
                   if self.memory_kind == "blind" else {}),
                **({"memory_module_sha256": self.module_sha256, "memory_config": list(mem3_config(self.arm)),
                    "memory_errors": self.memory.errors + [{"method": "view", **e} for e in self.mem3.errors],
                    "memory_events": list(self.mem3.mem.cache.get("events", []))}
                   if self.memory_kind == "mem3" else {})}


GEN_SYSTEM = "You write the task-specific prompts of a robot controller. Answer with JSON only."
GEN_PROMPT = """You prepare the controller of a robot arm for one episode of a table-top task.

The controller is another model. At each decision step it sees: the task goal; the observation steps recorded
since its previous decision (text from the simulator: each visible object by kind with its position [y, x] in a
256 x 256 front image, the gripper's position, height and finger opening, all with a timestep t); and the menu of
commands. On the first decision step it also sees the demonstration, if the task has one. It does not see earlier
steps again. Instead it keeps a small memory of named fields: at every decision step it reads the values it wrote at
the previous step and writes the changes. The episode allows at most 50 decisions.

Write two things for this episode:
1. The memory policy: the fields the controller should record for this task (1 to 6). For each field give a short
   name and a description that says what the field holds, its value at the start, and exactly when and how to update
   it from the new observations, the execution steps and the commands already chosen.
2. The action policy: short instructions for choosing the menu command (and its point [y, x] when it needs one) from
   the fields and the current observations, up to and including when the task is complete.

TASK GOAL
  {goal}

MENU
{menu}

DEMONSTRATION
{demo}

Answer with JSON only:
{{"fields": [{{"name": "...", "description": "..."}}], "policy_prompt_for_subgoal": "..."}}"""


def demo_text(segment: str) -> str:
    """The demonstration steps of the first decision segment (everything before EXECUTION STEPS), or none."""
    head, sep, _ = (segment or "").partition("EXECUTION STEPS")
    return head.strip() if sep and "DEMONSTRATION" in head else ""


class GenFieldsMemory(MEMIFieldsMemory):
    """MEMI-style carried fields whose declaration comes from the per-episode generator, not from a prompt file."""

    def __init__(self, generated: dict):
        from memi.plan.policy_turn import entry

        self.entry, self.values = entry(generated), {}


class GenPolicy(MopPolicy):
    """E1 "gen" arm: one generator call per episode (goal, menu, demonstration text only) writes the memory policy
    (fields) and the action policy; then fresh decision calls as in the mm arm, with the generated texts in place of
    MEMI's fields and the matched policy. No ledger, KB or BSG text."""

    def __init__(self, task, episode, settings, arm, params, prompts_file):
        from memi.llm.rollout_client import RolloutClient

        self.memory_kind = self.policy_kind = "gen"
        self.task, self.episode, self.arm = task, episode, arm
        self.chat = RolloutClient(settings.model, settings.effort, settings.max_tokens, settings.timeout)
        self.model, self.effort = settings.model, settings.effort
        self.memory, self.generated, self.system = None, None, ""
        self.calls, self.n, self.messages = [], 0, []

    def reset_memory(self, meta):
        pass

    def observe(self, frames):
        pass

    def executed(self, command, result, status):
        pass

    def _generate(self, segment, menu):
        from memi.llm.parse import parse_object
        from memi.plan.policy_turn import menu_lines
        from memi.plan.prompts.fullhist import SYSTEM

        demo = demo_text(segment) if self.has_demo else ""
        prompt = GEN_PROMPT.format(goal=self.goal, menu=menu_lines(menu), demo=demo or "  (this task has none)")
        text, rec = self.chat.send(GEN_SYSTEM, [{"role": "user", "content": prompt}],
                                   f"oracle.e1_gen_init.{self.task}.episode{self.episode}")
        answer = parse_object(text) if text else None
        ok = isinstance(answer, dict) and isinstance(answer.get("fields"), list) \
            and isinstance(answer.get("policy_prompt_for_subgoal"), str)
        self.generated = {"fields": [f for f in answer["fields"] if isinstance(f, dict)] if ok else [],
                          "policy_prompt_for_subgoal": answer["policy_prompt_for_subgoal"] if ok else ""}
        self.memory = GenFieldsMemory(self.generated)
        self.system = SYSTEM + MEMORY_NOTES["gen"] + POLICY_HEAD + (
            self.generated["policy_prompt_for_subgoal"] or "(the generator returned no action policy)")
        self.calls.append({"kind": "generate", "index": -1, "status": "valid" if ok else "unparseable",
                           "raw": text, "prompt": prompt, "generated": self.generated, **rec})

    def decide(self, segment, menu):
        from memi.plan.policy_turn import parse_answer

        if self.generated is None:
            self._generate(segment, list(menu or []))
        messages = self._turn(segment, list(menu or []))
        memory_before = self.memory.text()
        text, rec = self.chat.send(self.system, messages, f"oracle.e1_gen.{self.task}.episode{self.episode}")
        changes = self.memory.update(text)
        cmd, status = parse_answer(text, list(menu or []))
        self.calls.append({"kind": "decide", "index": self.n, "status": status, "raw": text, "command": cmd,
                           "memory_before": memory_before, "memory_updates": changes,
                           "system_sha256": sha(self.system), **rec})
        self.n += 1
        return cmd

    def summary(self):
        from memi.llm.rollout_client import TOKEN_FIELDS

        usage = {k: sum(int(c.get(k) or 0) for c in self.calls) for k in TOKEN_FIELDS}
        usage["latency"] = round(sum(float(c.get("latency") or 0) for c in self.calls), 3)
        return {"name": self.arm, "memory_kind": "gen", "policy_kind": "gen", "policy_sha256": sha(self.system),
                "system_sha256": sha(self.system), "model": self.model, "effort": self.effort,
                "generated": self.generated,
                "models_returned": sorted({c.get("model_returned", "") for c in self.calls} - {""}),
                "calls": dict(Counter(c["kind"] for c in self.calls)),
                "statuses": dict(Counter(c["status"] for c in self.calls)), "usage": usage, "log": self.calls}


# E3' "gen_iter": one memory policy and action policy per task, written by the controller's model and revised on
# train-episode feedback (scripts/e3_gen_iter.py), then frozen. Training rounds are arms gi_r0, gi_r1, ...; the frozen
# arm is gen_iter. Each arm reads experiments/e3_gen_iter/<arm>.json: {task: {"fields": [...],
# "policy_prompt_for_subgoal": "..."}}.
GEN_ITER_DIR = ROOT / "experiments/e3_gen_iter"


def is_gen_iter(arm: str) -> bool:
    return arm == "gen_iter" or (arm.startswith("gi_r") and arm[4:].isdigit())


class GenIterPolicy(GenPolicy):
    """Like gen, but the fields and action policy come from a frozen per-task design file; no generator call."""

    def __init__(self, task, episode, settings, arm, params, prompts_file):
        import json

        super().__init__(task, episode, settings, arm, params, prompts_file)
        from memi.plan.prompts.fullhist import SYSTEM

        design_file = GEN_ITER_DIR / f"{arm}.json"
        self.generated = json.loads(design_file.read_text())[task]
        self.design_sha256 = sha(design_file.read_text())
        self.memory = GenFieldsMemory(self.generated)
        self.system = SYSTEM + MEMORY_NOTES["gen"] + POLICY_HEAD + self.generated["policy_prompt_for_subgoal"]

    def summary(self):
        out = super().summary()
        out["design_sha256"] = self.design_sha256
        return out
