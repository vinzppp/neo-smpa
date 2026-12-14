"""One episode with RoboMME's pi0.5 checkpoint as the executor (manifest key `executor: "pi05"`).

common_episode.py hands each menu command to RoboMME's planner (action space multi_choice), which snaps the point to
the nearest true object and returns when the motion is over. Here the env runs in joint angles and the official
checkpoint `symbolic-grounded-subgoal` moves the arm: it is asked every CHUNK steps, as in the official evaluation
(robomme_policy_learning/examples/robomme/eval.py, whose client steps are repeated here), with the task goal and one
subgoal sentence. The memory, the step tables and the perception are the ones common_episode uses; the memory's rows come from the
obs the env returns (official_inputs.py; `inputs()` below), not from common_episode's capture hook;
the menu is still read from the env (`include_available_multi_choices`), it is the task's fixed vocabulary.

Subgoal source (manifest key `pi05_subgoal`):
- "memory": the checkpoint never stops by itself (it was trained on sentences that change while the arm moves), so
  no command can be waited for. After every chunk the memory is fed the chunk's frames and asked again; the step
  table (primitives.run with `stream`, modes rcigs / rcis) passes a step only when its `done` check holds on the
  chunk's last frame. The command is turned into a sentence by pi05_subgoal.Translator; the sentence is kept for as
  long as the step is the same (Sentences), as the simulator's own sentence is fixed when its subgoal starts.
- "oracle": the simulator's own sentence (info["grounded_subgoal_online"]), read again before every chunk. This uses
  simulator truth; it only checks the plumbing against the official evaluation and is never our method.

An episode ends when the env ends it, at MAX_STEPS env steps ("timeout"), when the memory gives no command and no
step is under way ("no_next", as in common_episode) or when a sentence cannot be built ("no_subgoal").
"""
from __future__ import annotations

import os
import socket
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

import common_episode as ce
import official_inputs
import perceived_capture
from arbiter_kb.common_watchdog import EventSink
from common_scene import SceneStream, degraded
from pi05_subgoal import TASKS, Translator, step_of

CHUNK = 16  # env steps per pi0.5 request: the official evaluation's obs_horizon / exec_horizon
MAX_STEPS = 1300  # env steps per episode: the official evaluation's max_steps


def subgoal_source() -> str:
    source = os.environ.get("PI05_SUBGOAL") or "memory"
    if source not in ("memory", "oracle"):
        raise SystemExit(f"PI05_SUBGOAL={source!r}; known: 'memory', 'oracle'")
    return source


def chunk_motion(rows: list[dict], openings: list[float]) -> dict:
    """The largest range on one axis of the hand position (row["arm"]["xyz"]) and the range of the finger opening,
    over the states after each action of one chunk. `openings` is the sum of the two finger joints the env reports
    as the gripper state, one per step; it is 0 throughout for the stick robot, which has no fingers."""
    arms = [r.get("arm") for r in rows]
    if not arms or any(a is None for a in arms) or len(arms) != len(openings):
        return {"rows": len(rows), "hand_m": None, "fingers_m": None}
    xyz = np.asarray([a["xyz"] for a in arms], float)
    return {"rows": len(rows), "hand_m": round(float(np.ptp(xyz, axis=0).max()), 5),
            "fingers_m": round(float(np.ptp(np.asarray(openings, float))), 5)}


class Sentences:
    """The sentence for each chunk. A new one is built when the step table moves to another step (or asks to pick a
    lost object again); while the step is the same the first sentence is kept, whatever point the memory now gives.
    No command: the sentence under way is kept if the table says all steps are done (the env ends the episode) or
    still names the same step (it cannot tell the point just now); otherwise there is nothing to say (None)."""

    def __init__(self, translator):
        self.translator, self.key, self.text = translator, None, None

    def next(self, command, view, action="", button=None) -> str | None:
        state = list(getattr(view, "state", None) or [])
        step = step_of(state)
        if command is None:
            same = step is not None and self.key is not None and step == self.key[0]
            return self.text if same or getattr(view, "why", "") == "all steps done" else None
        key = (step, "the object seems not held" in state)
        if key != self.key or self.text is None or (getattr(self.translator, "free", False) and "<" not in self.text):
            # a sentence given without coordinates gets them as soon as the memory has a point (the benchmark fills
            # its own sentence the same way: the first frame on which it can place the object)
            text = self.translator.sentence(action, command.get("point"), state, getattr(view, "why", ""), button)
            if text is None and key == self.key and self.text is not None:
                return self.text  # only reachable when a coordinate-free sentence is under way: it is kept
            if text is None:
                return None
            self.key, self.text = key, text
        return self.text


def server_address() -> tuple[str, int]:
    return os.environ.get("PI05_HOST", "127.0.0.1"), int(os.environ.get("PI05_PORT", "8006"))


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _state(obs: dict, k: int) -> np.ndarray:
    """The 8 numbers the checkpoint takes as the robot state: 7 joint angles and the first gripper value."""
    return np.concatenate([_np(obs["joint_state_list"][k]).reshape(-1),
                           _np(obs["gripper_state_list"][k]).reshape(-1)[:1]]).astype(np.float32)


class Pi05:
    """The official client's calls (reset, add_buffer, infer), on the frames and states since the last request."""

    def __init__(self):
        host, port = server_address()
        for path in filter(None, os.environ.get("PI05_CLIENT_PATH", "").split(os.pathsep)):
            if path not in sys.path:
                sys.path.append(path)
        from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy

        self.client = MMEVLAWebsocketClientPolicy(host, port)
        if not self.client.reset().get("reset_finished"):
            raise RuntimeError("the pi0.5 server did not confirm the reset")
        self.images, self.wrists, self.states, self.start = [], [], [], 0
        self.requests, self.seconds = 0, 0.0

    def first(self, obs: dict) -> None:
        """The reset batch: the demonstration's frames (if any) and the first frame of the execution."""
        for k in range(len(obs["front_rgb_list"])):
            self.add(obs, k)
        self.start = len(self.images) - 1

    def add(self, obs: dict, k: int = -1) -> None:
        self.images.append(_np(obs["front_rgb_list"][k]).copy())
        self.wrists.append(_np(obs["wrist_rgb_list"][k]).copy())
        self.states.append(_state(obs, k))

    def actions(self, goal: str, sentence: str | None) -> np.ndarray:
        t0 = time.perf_counter()
        reply = self.client.add_buffer({"images": np.stack(self.images).astype(np.uint8)[:, None],
                                        "state": np.stack(self.states).astype(np.float32),
                                        "add_buffer": True, "exec_start_idx": self.start})
        if not reply.get("add_buffer_finished"):
            raise RuntimeError("the pi0.5 server did not confirm the frame buffer")
        element = {"observation/image": self.images[-1], "observation/wrist_image": self.wrists[-1],
                   "observation/state": self.states[-1], "prompt": goal}
        if sentence is not None:
            element["simple_subgoal"] = element["grounded_subgoal"] = sentence
        chunk = np.asarray(self.client.infer(element)["actions"])[:CHUNK]
        if len(chunk) != CHUNK:
            raise RuntimeError(f"the pi0.5 server gave {len(chunk)} actions, fewer than {CHUNK}")
        self.images, self.wrists, self.states, self.start = [], [], [], 0  # the server keeps what it was sent
        self.requests, self.seconds = self.requests + 1, self.seconds + time.perf_counter() - t0
        return chunk


def inputs() -> str:
    """Where the memory's rows come from. "official": the obs and info that reset()/step() return, nothing else
    (official_inputs.py); it needs the perception. "capture": MEMI's hook into the simulator, kept for true-state
    diagnosis and for comparing the two; it is the default only when the perception is off."""
    default = "official" if perceived_capture.enabled() else "capture"
    kind = os.environ.get("PI05_INPUTS") or default
    if kind not in ("official", "capture") or (kind == "official" and not perceived_capture.enabled()):
        raise SystemExit(f"PI05_INPUTS={kind!r} with MEMMOD_PERCEPTION={os.environ.get('MEMMOD_PERCEPTION', '')!r}; "
                         "known: 'official' (with hodor), 'capture'")
    return kind


def _reset_official(ep, log, env, cap, film, task, episode, split, policy, cfg, events):
    """common_episode._reset without the capture hook: the demonstration is the first n-1 frames reset() returns."""
    events.emit("phase_start", phase="reset")
    obs, info = env.reset()
    info = info or {}
    film.add(obs)
    goal = info.get("task_goal", "") or ""
    log.goal = str(goal[0] if isinstance(goal, (list, tuple)) and goal else goal)
    log.menu = ep._menu(info)
    n_reset = ep._batch(obs)
    n_demo = n_reset - 1 if n_reset > 1 else 0
    cap.start(log.goal, episode)
    rows = degraded(cap.rows(obs, info, demo_frames=n_demo), cfg["mode"], cfg["seed"], cfg["dropout"],
                    cfg["jitter_px"])
    bridge = getattr(policy, "bridge", None)
    if bridge and cfg.get("bridge", bridge) != bridge:
        raise ValueError(f"the arm runs on the {bridge} bridge, the manifest says {cfg['bridge']}")
    stream = SceneStream(task, rows, log.goal, episode, split, bridge or cfg.get("bridge", "core"))
    policy.start(task=task, goal=log.goal, menu=log.menu, has_demo=n_demo > 0)
    if hasattr(policy, "reset_memory"):
        policy.reset_memory(stream.meta)
    if hasattr(policy, "observe"):
        policy.observe(stream.feed(rows))
    log.demo_rows, log.reset_batch = n_demo, n_reset
    events.emit("phase_end", phase="reset", reset_digest=stream.digest, goal=log.goal, menu=log.menu,
                reset_batch=n_reset)
    return obs, info, stream, n_demo


class _NoText:
    """The official inputs make no MEMI text segment (it was stored and never read)."""

    def __init__(self, n):
        self.n = n

    def text(self, a, b):
        return "", b - a

    def extend(self, rows, demo):
        self.n, a = self.n + len(rows), self.n
        return a, self.n


def _start(task, episode, split, video_path):
    import robomme.robomme_env  # noqa: F401
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    ep, no_record, capture_cls, video_cls = ce._episode_imports()
    official = inputs() == "official"
    if perceived_capture.enabled() and not official:
        capture_cls = perceived_capture.capture_class(capture_cls)
    log = ep.EpisodeLog(task=task, episode=episode, split=split)
    env = BenchmarkEnvBuilder(env_id=task, dataset=split, action_space="joint_angle", gui_render=False,
                              max_steps=MAX_STEPS).make_env_for_episode(
        episode, max_steps=MAX_STEPS, include_available_multi_choices=True,
        **(official_inputs.FLAGS if official else {}))
    cap = official_inputs.Inputs(perceived_capture.Hodor) if official else capture_cls(task, env)
    return ep, no_record, log, env, cap, video_cls(video_path)


def _oracle(info) -> str | None:
    text = (info or {}).get("grounded_subgoal_online")
    if isinstance(text, (list, tuple)):
        text = text[-1] if text else None
    return str(text) if text is not None else None


STILL_M = 0.01  # (= anchors.STILL_M) m: still: half of the sightings within this of their median place. Measured on train 60-69 (96 tracks on
# the table that never left their place: 95% of sightings within one object width, 0.04 m): the median distance from
# the median place has its 99th percentile at 0.0082 m; rounded up. The standard deviation over an episode is no
# measure of this (99th percentile 0.021 m: the arm passing in front shifts a few sightings a lot)
BUTTON_Z = 0.05  # m: a button stands on the table; the benchmark's line between on the table and lifted (is_obj_pickup)


def _button(policy):
    """(the pixel [y, x] for the press sentences or None, whether it is credible). Credible: the latest sighting of a
    button whose height is under BUTTON_Z; "buttons" seen in the air are parts of the arm. None on the table: the
    first one with a pixel, not credible."""
    mem = getattr(getattr(policy, "mem3", None), "mem", None)
    if mem is None:
        return None, True
    seen = [(o, p) for o, p in ((o, mem.pixel(o)) for o in mem.objects(cls="button")) if p is not None]
    def height(o):  # None: no position (the memory gives None, or NaN in any shape, for a sighting without one)
        v = mem.xyz(o)
        v = np.asarray(v, dtype=float).reshape(-1) if v is not None else np.zeros(0)
        return float(v[2]) if v.size >= 3 else None

    low = [(mem.last_seen(o) or -1, p) for o, p in seen if height(o) is not None and height(o) < BUTTON_Z
           and (not _evidence(policy) or _still_and_free(mem, o))]
    if low:
        return max(low, key=lambda v: v[0])[1], True
    if _evidence(policy):  # U1: not known is said, not guessed: no point, the sentence goes without coordinates
        return None, not seen
    return (seen[0][1] if seen else None), not seen


def _mode(policy) -> dict:
    from arbiter_kb.memmod.module import MODES
    return MODES.get(str(getattr(getattr(policy, "mem3", None), "programs", "")), (None, {}))[1]


def _evidence(policy) -> bool:
    """The mode decides roles by evidence and says what it does not know (ai/plans/pi05_exec.md, "方法修改")."""
    return bool(_mode(policy).get("evidence"))


def _still_and_free(mem, o) -> bool:
    """R3 and R2 for a button candidate: its sightings are still (at least anchors.TABLE_MIN_N of them, half of them
    within STILL_M of their median position), and it is not the thing some role is already bound to
    (within MERGE_M of a bound place or object)."""
    from arbiter_kb.memmod import anchors
    xy = np.asarray([f.obs.objects[o].xyz[:2] for f in mem.frames()
                     if o in f.obs.objects and f.obs.objects[o].visible and f.obs.objects[o].xyz is not None], float)
    xy = xy[np.isfinite(xy).all(axis=1)] if len(xy) else xy
    if len(xy) < anchors.TABLE_MIN_N:
        return False
    centre = np.median(xy, axis=0)  # the median, not the mean: the arm passing in front shifts some sightings
    if float(np.median(np.linalg.norm(xy - centre, axis=1))) > STILL_M:
        return False
    taken = [np.asarray(p, float).reshape(-1)[:2] for p in (mem.cache.get("places") or {}).values() if p is not None]
    for b in (mem.cache.get("bound") or {}).values():
        at = None if b is None or isinstance(b, dict) or mem.xyz(b) is None else np.asarray(mem.xyz(b), float).reshape(-1)
        if at is not None and at.size >= 3 and at[2] < BUTTON_Z:  # where it stands; a carried object is over things
            taken.append(at[:2])
    return all(np.linalg.norm(centre - p) > anchors.MERGE_M for p in taken if len(p) == 2)


def _sentence(policy, sentences, command, menu):
    action = "" if command is None else next(
        (str(o.get("action", "")) for o in menu or [] if o.get("label") == command.get("choice")), "")
    return sentences.next(command, getattr(getattr(policy, "mem3", None), "last_view", None), action,
                          _button(policy)[0])


def slice_steps(mem, chunk: int | None = None) -> int:
    """How many actions of the next chunk to run: all of them, or fewer when the memory's wait ends before the
    chunk does (mem.cache["wait_until"], a frame time; rule T1), so that the next sentence starts on that step."""
    chunk = CHUNK if chunk is None else chunk
    until = mem.cache.get("wait_until") if mem is not None else None
    frames = mem.frames() if until is not None else []
    if until is None or not frames:
        return chunk
    return min(chunk, max(1, int(np.ceil(float(until) - float(frames[-1].t)))))


def _act(ep, env, cap, film, pi, goal, sentence, state, stop, events, decision, steps=None):
    """Chunks of pi0.5 actions under one sentence until `stop(motion, info)` or the episode ends. `sentence` may be a
    function of the latest info (oracle). Each chunk is one executor phase for the watchdog: a command has no bound
    on its length here, a chunk has. `steps`: run only that many actions of a chunk (slice_steps). Returns (chunks,
    how it ended, last info)."""
    chunks = []
    while True:
        text = sentence(state["info"]) if callable(sentence) else sentence
        truth = _oracle(state["info"])  # recorded only (diagnosis): never given to the memory or to pi0.5
        events.emit("phase_start", phase="executor", decision=decision, chunk=len(chunks))
        before, openings, how = len(cap.exec_rows), [], ""
        try:
            for k, action in enumerate(pi.actions(goal, text)):
                if steps is not None and k >= steps:
                    break
                obs, _, term, trunc, info = env.step(np.asarray(action))
                state["steps"], state["info"] = state["steps"] + 1, info or {}
                later = ep._menu(state["info"])  # diagnosis only: does the env's menu ever differ from the reset's?
                state["menu_changes"] = state.get("menu_changes", 0) + bool(later and later != state.get("menu"))
                if state["info"].get("status") == "error":
                    how = "env_error"
                    break
                film.add(obs)
                pi.add(obs)
                if isinstance(cap, official_inputs.Inputs):  # official inputs: the rows come from this obs, not from a hook
                    cap.step(obs, state["info"])
                openings.append(float(_np(obs["gripper_state_list"][-1]).sum()))
                if bool(ep._last(term)) or bool(ep._last(trunc)):
                    how = "terminated"
                    break
                if state["steps"] >= MAX_STEPS:
                    how = "timeout"
                    break
        finally:
            events.emit("phase_end", phase="executor", decision=decision)
        motion = {**chunk_motion(cap.exec_rows[before:], openings), "subgoal": text, "simulator_subgoal": truth}
        chunks.append(motion)  # also the chunk in which the episode ended (it may hold fewer than CHUNK rows)
        if how or stop(motion, state["info"]):
            return chunks, how or "stop", state["info"]


def _finish_command(ep, d, chunks, how, info, steps0, state):
    d.chunks, d.env_steps, d.ended_by = chunks, state["steps"] - steps0, how
    if how == "env_error":  # no planner here: a step the env could not take is the harness's fault, not a loss
        d.result = "harness_error"
        d.error = f"{info.get('exception_type', '')}: {info.get('error_message', '')}"[:400]
    elif how == "timeout":
        d.result, d.terminated, d.status = "executed", True, "timeout"
    else:
        d.result, d.terminated = "executed", how == "terminated"
        d.status = str(info.get("status", "")) if d.terminated else "ongoing"


def _save_frames(task, episode, policy, log) -> None:
    """With PI05_FRAMES_DIR: the frames the memory was fed, for offline replays (the memory's own dump is written only
    when the memory is asked, which the oracle source never does)."""
    root, mem3 = os.environ.get("PI05_FRAMES_DIR"), getattr(policy, "mem3", None)
    if not root or mem3 is None:
        return
    import pickle

    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, f"{task}_ep{episode}_{getattr(policy, 'arm', 'arm')}.pkl"), "wb") as f:
        pickle.dump({"task": task, "episode": episode, "meta": mem3.meta, "menu": log.menu,
                     "frames": [rec.obs for rec in mem3.timeline.frames],
                     "captured": [d.get("captured", 0) for d in log.decisions]}, f)


def run_episode(task: str, episode: int, split: str, policy, cfg: dict,
                video_path: Path | None = None, event_sink: EventSink | None = None,
                max_decisions: int | None = None, loop_detection: dict | None = None):
    source = subgoal_source()
    if video_path is None and os.environ.get("PI05_VIDEO_DIR"):
        video_path = Path(os.environ["PI05_VIDEO_DIR"]) / f"{task}_ep{episode}_{getattr(policy, 'arm', 'arm')}.mp4"
    ep, no_record, log, env, cap, film = _start(task, episode, split, video_path)
    t0, stream, pi = time.time(), None, None
    events = event_sink or EventSink(None)
    state, ended = {"steps": 0, "info": {}}, Counter()
    events.emit("episode_start", task=task, episode=episode, split=split, arm=getattr(policy, "arm", "unknown"))
    try:
        # a server that is down fails here, not after the demonstration was perceived (the official client would
        # wait for ever); the connection itself is opened after the reset, so that it does not sit idle through it
        socket.create_connection(server_address(), timeout=10).close()
        if isinstance(cap, official_inputs.Inputs):
            obs, info, stream, demo_n = _reset_official(ep, log, env, cap, film, task, episode, split, policy, cfg,
                                                        events)
            timeline, start, end, demo_seg = _NoText(demo_n + 1), demo_n, demo_n + 1, ""
        else:
            obs, info, video, _, rows, stream = ce._reset(ep, no_record, log, env, cap, film, task, episode, split,
                                                           policy, cfg, events)
            timeline, start, end, demo_seg, demo_n = ce._timeline(ep, task, rows, len(video))
        state["info"], state["menu"], official = info or {}, list(log.menu or []), isinstance(cap, official_inputs.Inputs)
        log.demo = {"steps": demo_n, "chars": len(demo_seg)}
        if source == "memory" and task not in TASKS:  # no sentences for this task (StopCube: its wait step has no
            log.outcome = "no_subgoal"                # end signal on this path): nothing is said, the episode is lost
            return log
        pi = Pi05()
        pi.first(obs)
        sentences = Sentences(Translator(task, log.goal, free=_evidence(policy))) if source == "memory" else None
        # the episode is bounded by MAX_STEPS env steps (a decision is at least one), as the official evaluation;
        # `max_decisions` counts the planner's whole commands and has no meaning here
        for i in range(MAX_STEPS):
            seg, n = timeline.text(start, end) if end > start else timeline.text(end - 1, end)
            shown = demo_n if i == 0 else 0
            if shown and demo_seg:
                from memi.plan.rollout import segments
                seg = segments.with_demo(demo_seg, seg)
            d = ep.Decision(index=i, t_from=start, t_to=end - 1, steps=n, segment=seg, demo_steps=shown)
            ts, before, steps0 = time.time(), len(cap.exec_rows), state["steps"]
            if source == "memory":
                events.emit("phase_start", phase="llm", decision=i, memory_before=ce._memory_snapshot(policy))
                d.command = policy.decide(seg, log.menu)
                calls = getattr(policy, "calls", [])
                events.emit("phase_end", phase="llm", decision=i, policy_call=calls[-1] if calls else None,
                            memory_after_decide=ce._memory_snapshot(policy))
                d.subgoal = _sentence(policy, sentences, d.command, log.menu)
                view = getattr(getattr(policy, "mem3", None), "last_view", None)
                d.step = step_of(getattr(view, "state", None))
                if d.subgoal is None:
                    d.result = log.outcome = "no_next" if d.command is None else "no_subgoal"
                    log.decisions.append(d.__dict__)
                    break
                if "button" in d.subgoal and not _button(policy)[1]:  # said, not guessed in silence
                    d.button_credible = False
                    events.emit("button_not_credible", decision=i, subgoal=d.subgoal)
                events.emit("executor_command", decision=i, command=d.command, subgoal=d.subgoal)
                mem = getattr(getattr(policy, "mem3", None), "mem", None)
                chunks, how, info = _act(ep, env, cap, film, pi, log.goal, d.subgoal, state,
                                         lambda *_: True, events, i,  # one chunk, then the memory is asked again
                                         steps=slice_steps(mem) if _mode(policy).get("timed") else None)
            else:
                d.subgoal = current = _oracle(state["info"])
                chunks, how, info = _act(ep, env, cap, film, pi, log.goal, _oracle, state,
                                         lambda _, latest: _oracle(latest) != current, events, i)
            _finish_command(ep, d, chunks, how, info, steps0, state)
            ended[how] += 1
            if source == "memory" and d.command is not None and hasattr(policy, "executed"):
                policy.executed(d.command, d.result, d.status if d.result == "executed" else "")
            raw = cap.exec_rows[before:]
            fed = degraded(raw, cfg["mode"], cfg["seed"] + i + 1, cfg["dropout"], cfg["jitter_px"])
            frames = stream.feed(fed)
            if hasattr(policy, "observe"):
                policy.observe(frames)
            events.emit("memory_transition", decision=i, memory_after_observe=ce._memory_snapshot(policy))
            d.captured = len(raw)
            start, end = timeline.extend(fed, demo=False)
            d.seconds = round(time.time() - ts, 2)
            if not official:  # official inputs: the menu is read once, at the reset (the task's fixed vocabulary)
                log.menu = ep._menu(info) or log.menu
            log.decisions.append(d.__dict__)
            if d.result != "executed":
                log.outcome, log.error = d.result, d.error
                break
            if d.terminated:
                log.outcome = d.status or "terminated"
                break
        else:
            log.outcome = "decision_budget"
    except Exception as exc:
        from memi.llm import CallFailed
        if isinstance(exc, CallFailed):
            raise
        log.error, log.outcome = traceback.format_exc()[-3000:], "harness_error"
    finally:
        log.capture_errors, log.policy = list(cap.errors), policy.summary()
        log.seconds, log.observation = round(time.time() - t0, 1), dict(cfg)
        log.arm, log.reset_digest = getattr(policy, "arm", "unknown"), getattr(stream, "digest", "")
        log.oracle_subgoal = source == "oracle"  # True: simulator-truth subgoals, the arm's policy was never asked
        log.success = log.outcome == "success"
        log.pi05 = {"subgoal_source": source, "env_steps": state["steps"], "commands_ended_by": dict(ended),
                    "requests": getattr(pi, "requests", 0), "request_s": round(getattr(pi, "seconds", 0.0), 1),
                    "chunk": CHUNK, "max_steps": MAX_STEPS,
                    "inputs": "official" if isinstance(cap, official_inputs.Inputs) else "capture",
                    "menu_changes": state.get("menu_changes", 0)}  # steps whose menu differed from the reset's
        try:
            _save_frames(task, episode, policy, log)
        except Exception:
            log.capture_errors.append("frames not saved: " + traceback.format_exc()[-300:])
        if hasattr(cap, "finish"):
            try:
                log.perception = cap.finish(getattr(policy, "arm", "unknown"))
            except Exception:
                log.perception = {"mode": "hodor", "error": traceback.format_exc()[-2000:]}
        film.close()
        try:
            cap.remove()
            env.close()
        except Exception:
            pass
        events.emit("episode_end", outcome=log.outcome, success=log.success,
                    seconds=log.seconds, decisions=len(log.decisions))
    return log
