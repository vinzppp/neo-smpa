"""stress/pi05_subgoal.py and stress/pi05_episode.py (manifest `executor: "pi05"`): the sentences, the rest rule and
the episode loop on fakes (no simulator, no pi0.5 server, no MEMI)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stress"))

import pi05_episode as pe  # noqa: E402
from pi05_subgoal import Translator, ordinal, pixel  # noqa: E402


# ---- sentences: word for word what robomme_env/<Task>.py gives as subgoal_segment, `<>` filled as <y, x> ----------
def test_swing_sentences_and_ordinals():
    t = Translator("SwingXtimes", "pick up the green cube, move it to the top of the right-side target, then move it "
                                  "to the top of the left-side target, repeating this back and forth motion twice")
    assert t.sentence("pick up the cube", [120, 80], ["step 1 of 7"], "pick cube") == "pick up the green cube at <120, 80>"
    right = lambda step: t.sentence("move to the top of the target", [90, 200], [f"step {step} of 7"], "move right")
    left = lambda step: t.sentence("move to the top of the target", [91.4, 40.6], [f"step {step} of 7"], "move left")
    assert right(2) == "move to the top of the right-side target at <90, 200> for the first time"
    assert right(2) == "move to the top of the right-side target at <90, 200> for the first time"  # given again
    assert left(3) == "move to the top of the left-side target at <91, 41> for the first time"
    assert right(4) == "move to the top of the right-side target at <90, 200> for the second time"
    assert left(5) == "move to the top of the left-side target at <91, 41> for the second time"
    assert t.sentence("put the cube on the table", None, ["step 6 of 7"], "put") == "put the green cube on the table"
    assert t.sentence("press the button", None, ["step 7 of 7"], "press", button=[30, 31]) == "press the button at <30, 31>"


def test_missing_parts_give_no_sentence():
    t = Translator("SwingXtimes", "pick up the green cube")
    assert t.sentence("pick up the cube", None, ["step 1 of 7"], "pick cube") is None  # no point
    assert t.sentence("move to the top of the target", [1, 2], ["step 2 of 7"], "move target") is None  # no side
    assert t.sentence("press the button", None, ["step 7 of 7"], "press") is None  # no button seen
    assert t.sentence("dance", [1, 2], ["step 1 of 7"], "") is None  # not a menu option of the task
    assert Translator("SwingXtimes", "pick up the cube").sentence("pick up the cube", [1, 2], ["step 1 of 7"]) is None
    with pytest.raises(ValueError):
        Translator("BinFill", "press the button")


def test_repick_sentences():
    t = Translator("VideoRepick", "watch the video carefully, then repeatedly pick up and put down the same block")
    pick = lambda step, state=(): t.sentence("pick up the cube", [100, 50], [f"step {step} of 5", *state], "pick cube")
    assert pick(1) == "pick up the correct cube at <100, 50> for the first time"
    assert t.sentence("put it down", None, ["step 2 of 5"], "put") == "put it down"
    assert pick(3) == "pick up the correct cube at <100, 50> for the second time"
    # the table picks again an object it lost while at a later step: no new ordinal
    assert pick(4, ("the object seems not held",)) == "pick up the correct cube at <100, 50> for the second time"
    assert t.sentence("press the button to finish", None, ["step 5 of 5"], "press", button=[9, 8]) \
        == "press the button at <9, 8> to finish"


def test_unmask_swap_colours_in_goal_order():
    t = Translator("VideoUnmaskSwap", "watch the video carefully, then pick up the container hiding the green cube, "
                                      "finally pick up another container hiding the blue cube")
    pick = lambda step: t.sentence("pick up the container", [60, 70], [f"step {step} of 3"], "pick first")
    assert pick(1) == "pick up the container at <60, 70> that hides the green cube"
    assert t.sentence("put down the container", None, ["step 2 of 3"], "put") == "put down the container"
    assert pick(3) == "pick up the container at <60, 70> that hides the blue cube"
    assert pick(4) is None  # a third pick: the goal names two colours


def test_route_sentence_is_the_menu_text():
    t = Translator("RouteStick", "watch the video carefully, then use the stick to navigate around the sticks")
    text = "move to the nearest left target by circling around the stick clockwise"
    assert t.sentence(text) == text
    assert t.sentence("pick up the cube", [1, 2]) is None


def test_small_helpers():
    assert ordinal(1) == "first" and ordinal(10) == "tenth" and ordinal(11) == "11th"
    assert pixel([3.6, 7.2]) == "<4, 7>" and pixel(None) is None and pixel([1]) is None


# ---- the rest rule ------------------------------------------------------------------------------------------------
def motion(n, step_m=0.0, opening=(0.04, 0.04), arm=True):
    rows = [{"arm": {"xyz": (0.1 + k * step_m, 0.0, 0.2)} if arm or k < n - 1 else None} for k in range(n)]
    return pe.chunk_motion(rows, list(np.linspace(*opening, n)))


def test_chunk_motion():
    assert motion(16, step_m=0.001)["hand_m"] == pytest.approx(0.015) and motion(16)["fingers_m"] == 0
    assert motion(16, opening=(0.08, 0.04))["fingers_m"] == pytest.approx(0.04)
    assert motion(16, arm=False)["hand_m"] is None  # a row without proprioception
    assert pe.chunk_motion([{"arm": {"xyz": (0, 0, 0)}}] * 16, [0.0] * 15)["hand_m"] is None  # a row was lost


# ---- which sentence each chunk gets ---------------------------------------------------------------------------------
def view(step, *more, why="pick cube"):
    return SimpleNamespace(state=[f"step {step} of 5", *more], why=why)


def test_sentence_is_kept_while_the_step_is_the_same():
    s = pe.Sentences(Translator("VideoRepick", "pick up and put down the same block twice"))
    first = s.next({"choice": "a", "point": [100, 50]}, view(1), "pick up the cube")
    assert first == "pick up the correct cube at <100, 50> for the first time"
    assert s.next({"choice": "a", "point": [90, 70]}, view(1), "pick up the cube") == first  # the point moved: kept
    assert s.next(None, view(1, "check anchor_seen failed", why="blocked by a check")) == first  # same step: kept
    assert s.next({"choice": "b", "point": None}, view(2, why="put"), "put it down") == "put it down"
    assert s.next({"choice": "a", "point": [90, 70]}, view(3), "pick up the cube") \
        == "pick up the correct cube at <90, 70> for the second time"
    assert s.next(None, SimpleNamespace(state=["all steps done"], why="all steps done")).endswith("second time")
    assert s.next(None, view(4, why="role unknown")) is None  # another step and no command: nothing to say
    assert pe.Sentences(Translator("VideoRepick", "x")).next(None, view(1, why="roles not found")) is None
    assert pe.Sentences(Translator("VideoRepick", "x")).next({"choice": "a", "point": None}, view(1),
                                                              "pick up the cube") is None  # no point


def test_repick_of_a_lost_object_gets_its_own_sentence():
    s = pe.Sentences(Translator("SwingXtimes", "pick up the red cube and swing it"))
    move = s.next({"choice": "b", "point": [9, 9]}, view(2, why="move right"), "move to the top of the target")
    again = s.next({"choice": "a", "point": [5, 6]}, view(2, "the object seems not held", why="pick it up again"),
                   "pick up the cube")
    assert move.endswith("first time") and again == "pick up the red cube at <5, 6>"
    back = s.next({"choice": "b", "point": [7, 7]}, view(2, why="move right"), "move to the top of the target")
    assert back == "move to the top of the right-side target at <7, 7> for the first time"  # built again, same ordinal


# ---- the loop on fakes --------------------------------------------------------------------------------------------
MENU = [{"label": "a", "action": "pick up the cube", "need_parameter": True},
        {"label": "b", "action": "put it down", "need_parameter": False}]


class Decision(SimpleNamespace):
    def __init__(self, **kw):
        super().__init__(command=None, result="", status="", terminated=False, error="", captured=0, seconds=0.0, **kw)


class FakeEnv:
    """Ends with success at env step `end`; the arm moves while `moving(step)` is true."""

    def __init__(self, cap, end=10 ** 9, moving=lambda step: False, error_at=None, sentences=()):
        self.cap, self.end, self.moving, self.error_at, self.n, self.x = cap, end, moving, error_at, 0, 0.0
        self.sentences = sentences

    def step(self, action):
        self.n += 1
        self.x += 0.01 if self.moving(self.n) else 0.0
        self.cap.exec_rows.append({"arm": {"xyz": (self.x, 0.0, 0.2)}})
        info = {"status": "success" if self.n >= self.end else "ongoing"}
        if self.sentences:
            info["grounded_subgoal_online"] = [self.sentences[min(self.n // 32, len(self.sentences) - 1)]]
        if self.n == self.error_at:
            info = {"status": "error", "exception_type": "ValueError", "error_message": "bad action"}
        return {"gripper_state_list": [np.array([0.02, 0.02])]}, 0.0, self.n >= self.end, False, info

    def close(self):
        pass


class FakePi:
    def __init__(self):
        self.asked, self.requests, self.seconds = [], 0, 0.0

    def first(self, obs):
        pass

    def add(self, obs, k=-1):
        pass

    def actions(self, goal, sentence):
        self.asked.append(sentence)
        self.requests += 1
        return np.zeros((pe.CHUNK, 8))


class FakePolicy:
    arm = "fake"

    def __init__(self, commands, views):
        self.commands, self.views, self.calls, self.done = list(commands), list(views), [], []
        self.mem3 = SimpleNamespace(last_view=None, mem=SimpleNamespace(objects=lambda cls=None: [], pixel=lambda o: None))

    def decide(self, segment, menu):
        cmd = self.commands.pop(0) if self.commands else None
        self.mem3.last_view = self.views.pop(0) if self.views else SimpleNamespace(state=["step 9 of 9"], why="")
        self.calls.append({"status": "direct" if cmd else "no_next"})
        return cmd

    def executed(self, command, result, status):
        self.done.append((command["choice"], result, status))

    def observe(self, frames):
        pass

    def summary(self):
        return {}


def run(monkeypatch, env_kw, commands, views, source="memory", max_decisions=None, connect=None, task="VideoRepick"):
    cap = SimpleNamespace(exec_rows=[], errors=[], remove=lambda: None)
    env, pi = FakeEnv(cap, **env_kw), FakePi()
    film = SimpleNamespace(add=lambda obs: None, close=lambda: None)
    ep = SimpleNamespace(MAX_DECISIONS=50, Decision=Decision, _last=lambda x: x,
                         _menu=lambda info: list(info.get("available_multi_choices") or []))
    log = SimpleNamespace(goal="watch the video carefully, then pick up the same block", menu=MENU, decisions=[],
                          outcome="", error="")
    stream = SimpleNamespace(digest="d", feed=lambda rows: rows)
    timeline = SimpleNamespace(text=lambda a, b: ("seg", b - a), extend=lambda rows, demo: (0, len(rows) or 1))
    monkeypatch.setenv("PI05_SUBGOAL", source)
    monkeypatch.setattr(pe, "_start", lambda *a: (ep, "NO RECORD", log, env, cap, film))
    monkeypatch.setattr(pe.ce, "_reset", lambda *a: ({}, {"grounded_subgoal_online": "pick up the cube at <1, 2>"},
                                                     [], [], [], stream))
    monkeypatch.setattr(pe.ce, "_timeline", lambda *a: (timeline, 0, 1, "", 0))
    monkeypatch.setattr(pe, "Pi05", lambda: pi)
    monkeypatch.setattr(pe.socket, "create_connection", connect or (lambda *a, **kw: SimpleNamespace(close=lambda: None)))
    monkeypatch.setattr(pe, "degraded", lambda raw, *a: raw)
    policy = FakePolicy(commands, views)
    out = pe.run_episode(task, 0, "train", policy, {"mode": "clean", "seed": 1, "dropout": 0, "jitter_px": 0},
                         max_decisions=max_decisions)
    return out, pi, policy, env


PICK = {"choice": "a", "point": [100, 50]}
VIEW1, VIEW2 = SimpleNamespace(state=["step 1 of 3"], why="pick cube"), SimpleNamespace(state=["step 2 of 3"], why="put")


def test_the_memory_is_asked_after_every_chunk(monkeypatch):
    # the fake table stays at step 1 for three chunks, then gives step 2, then has no command for another step
    put = {"choice": "b", "point": None}
    out, pi, policy, env = run(monkeypatch, {"moving": lambda n: True}, [PICK, PICK, PICK, put],
                               [VIEW1, VIEW1, VIEW1, VIEW2])
    pick = "pick up the correct cube at <100, 50> for the first time"
    assert pi.asked == [pick, pick, pick, "put it down"] and env.n == 4 * pe.CHUNK
    assert [d["env_steps"] for d in out.decisions[:4]] == [pe.CHUNK] * 4
    assert [d["step"] for d in out.decisions[:4]] == [1, 1, 1, 2]
    assert policy.done == [("a", "executed", "ongoing")] * 3 + [("b", "executed", "ongoing")]
    assert out.outcome == "no_next" and out.decisions[4]["result"] == "no_next"


def test_no_command_but_the_step_under_way_keeps_the_sentence(monkeypatch):
    done = SimpleNamespace(state=["all steps done"], why="all steps done")
    out, pi, policy, env = run(monkeypatch, {"end": 60, "moving": lambda n: True}, [PICK, None, PICK, None, None],
                               [VIEW1, VIEW1, VIEW1, done, done])
    assert out.outcome == "success" and len(set(pi.asked)) == 1 and len(pi.asked) == 4
    assert len(policy.done) == 2  # `executed` only for the chunks that had a command


def test_the_simulator_sentence_is_recorded_per_chunk_and_changes_nothing(monkeypatch):
    """Every chunk records the simulator's sentence at its start, for diagnosis; pi0.5 and the memory get the same
    with it or without it."""
    put, runs = {"choice": "b", "point": None}, []
    for sentences in ((), ("pick up the cube at <1, 2>", "put it down")):
        out, pi, policy, env = run(monkeypatch, {"moving": lambda n: True, "sentences": sentences},
                                   [PICK, PICK, PICK, put], [VIEW1, VIEW1, VIEW1, VIEW2])
        runs.append((pi.asked, policy.done, policy.calls, env.n, [d["step"] for d in out.decisions], out.outcome))
        truth = [c["simulator_subgoal"] for d in out.decisions for c in d.get("chunks", [])]
        ours = [c["subgoal"] for d in out.decisions for c in d.get("chunks", [])]
    assert runs[0] == runs[1]
    # the reset's sentence, then the fake simulator's, which changes every 32 steps
    assert truth == ["pick up the cube at <1, 2>"] * 2 + ["put it down"] * 2 and ours == pi.asked


def test_env_success_ends_the_episode(monkeypatch):
    out, pi, policy, env = run(monkeypatch, {"end": 20, "moving": lambda n: True}, [PICK] * 2, [VIEW1] * 2)
    assert out.outcome == "success" and out.success and env.n == 20
    assert out.decisions[1]["ended_by"] == "terminated" and out.pi05["env_steps"] == 20


def test_timeout_at_max_steps(monkeypatch):
    out, pi, policy, env = run(monkeypatch, {"moving": lambda n: True}, [PICK] * 99, [VIEW1] * 99)
    assert out.outcome == "timeout" and env.n == pe.MAX_STEPS and not out.success


def test_no_sentence_and_env_error(monkeypatch):
    out, *_ = run(monkeypatch, {}, [{"choice": "a", "point": None}], [VIEW1])
    assert out.outcome == "no_subgoal" and out.pi05["env_steps"] == 0
    out, *_ = run(monkeypatch, {"error_at": 5, "moving": lambda n: True}, [PICK], [VIEW1])
    assert out.decisions[0]["chunks"][0]["rows"] == 5
    assert out.outcome == "harness_error" and "bad action" in out.error  # infrastructure, not a scored loss


def test_the_harness_budget_of_whole_commands_does_not_cut_the_episode(monkeypatch):
    # common_harness_pod passes max_decisions=50 (whole planner commands); here the bound is MAX_STEPS env steps
    out, pi, policy, env = run(monkeypatch, {"moving": lambda n: True}, [PICK] * 99, [VIEW1] * 99, max_decisions=3)
    assert out.outcome == "timeout" and env.n == pe.MAX_STEPS and len(out.decisions) == pe.MAX_STEPS // pe.CHUNK + 1


def test_oracle_reads_the_simulator_sentence(monkeypatch):
    # the fake simulator changes its sentence every 32 steps: one decision per sentence, read again at every chunk
    out, pi, policy, env = run(monkeypatch, {"end": 80, "moving": lambda n: True, "sentences": ("s0", "s1", "s2")},
                               [], [], source="oracle")
    assert out.outcome == "success" and policy.calls == [] and out.pi05["subgoal_source"] == "oracle"
    assert out.oracle_subgoal is True  # marked as simulator-truth subgoals
    assert pi.asked == ["pick up the cube at <1, 2>", "s0", "s1", "s1", "s2"]
    assert [d["subgoal"] for d in out.decisions] == ["pick up the cube at <1, 2>", "s0", "s1", "s2"]
    assert pe._oracle({"grounded_subgoal_online": []}) is None


def test_executor_phases_are_per_chunk_and_balanced(monkeypatch):
    seen = []
    sink = SimpleNamespace(emit=lambda kind, **kw: seen.append((kind, kw.get("phase"))))
    monkeypatch.setattr(pe, "EventSink", lambda path: sink)
    out, pi, *_ = run(monkeypatch, {"error_at": 20, "moving": lambda n: True}, [PICK, PICK], [VIEW1, VIEW1])
    phases = [e for e in seen if e[1] == "executor"]
    assert phases == [("phase_start", "executor"), ("phase_end", "executor")] * 2  # one pair per chunk, also on error
    assert len(out.decisions) == 2


def test_client_calls_follow_the_official_ones(monkeypatch):
    sent = []

    class Client:
        def __init__(self, host, port):
            pass

        def reset(self):
            return {"reset_finished": True}

        def add_buffer(self, buffer):
            sent.append(buffer)
            return {"add_buffer_finished": True}

        def infer(self, element):
            sent.append(element)
            return {"actions": np.zeros((self.horizon, 8))}

    Client.horizon = 20
    monkeypatch.setitem(sys.modules, "openpi_client", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy",
                        SimpleNamespace(MMEVLAWebsocketClientPolicy=Client))
    frame = lambda v: np.full((4, 4, 3), v, np.uint8)
    obs = lambda vs: {"front_rgb_list": [frame(v) for v in vs], "wrist_rgb_list": [frame(v + 100) for v in vs],
                      "joint_state_list": [np.full(7, v, float) for v in vs],
                      "gripper_state_list": [np.array([v / 100, 9.0]) for v in vs]}
    pi = pe.Pi05()
    pi.first(obs([1, 2, 3]))
    assert pi.actions("goal", "sentence").shape == (16, 8)
    buffer, element = sent
    assert buffer["images"].shape == (3, 1, 4, 4, 3) and buffer["state"].shape == (3, 8)
    assert buffer["exec_start_idx"] == 2 and buffer["add_buffer"] is True
    assert element["observation/image"][0, 0, 0] == 3 and element["observation/wrist_image"][0, 0, 0] == 103
    assert list(element["observation/state"]) == [3.0] * 7 + [np.float32(0.03)]
    assert element["prompt"] == "goal" and element["simple_subgoal"] == element["grounded_subgoal"] == "sentence"
    pi.add(obs([4]))
    pi.add(obs([5]))
    pi.actions("goal", None)
    assert sent[2]["images"].shape[0] == 2 and sent[2]["exec_start_idx"] == 0  # only the frames since the last request
    assert "grounded_subgoal" not in sent[3]
    Client.horizon = 10
    pi.add(obs([6]))
    with pytest.raises(RuntimeError):
        pi.actions("goal", "s")


def test_no_server_is_a_harness_error_before_the_reset(monkeypatch):
    def refuse(*a, **kw):
        raise ConnectionRefusedError("down")
    monkeypatch.setitem(sys.modules, "memi", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "memi.llm", SimpleNamespace(CallFailed=type("CallFailed", (Exception,), {})))
    out, pi, policy, env = run(monkeypatch, {}, [PICK], [VIEW1], connect=refuse)
    assert out.outcome == "harness_error" and "ConnectionRefusedError" in out.error and env.n == 0


def test_swing_repick_keeps_the_ordinals():
    t = Translator("SwingXtimes", "pick up the red cube, move it to the right-side target and back")
    assert t.sentence("move to the top of the target", [9, 9], ["step 2 of 7"], "move right").endswith("first time")
    assert t.sentence("pick up the cube", [5, 6], ["step 3 of 7", "the object seems not held"], "pick cube") \
        == "pick up the red cube at <5, 6>"
    assert t.sentence("move to the top of the target", [9, 9], ["step 4 of 7"], "move right").endswith("second time")


def test_manifests_load_and_name_the_executor():
    import importlib.util
    spec = importlib.util.spec_from_file_location("pi05_harness", ROOT / "stress/common_harness_pod.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    for name, source in (("pi05_memory_smoke_v1.json", "memory"), ("pi05_oracle_check_v1.json", "oracle")):
        manifest = harness.load_manifest(ROOT / "experiments" / name)
        manifest = manifest[0] if isinstance(manifest, tuple) else manifest
        assert manifest["executor"] == "pi05" and manifest["pi05_subgoal"] == source
        assert manifest["research_branch"] == "research/pi05-exec"
        assert "StopCube" not in manifest["stages"]["smoke"]["episodes_by_task"]
        assert manifest["watchdog"]["episode_wall_s"] == 5400 and manifest["watchdog"]["executor_command_wall_s"] == 1200


# ---- the memory's inputs from the official obs only (ai/plans/pi05_exec.md, "修法 0")

class NoSimulator:
    def __getattr__(self, name):
        raise AssertionError(f"env.unwrapped.{name} was read")


class OfficialEnv:
    """reset: 3 frames (2 of demonstration); each step: one frame. `unwrapped` may not be read."""
    unwrapped = NoSimulator()

    def __init__(self):
        self.n = 0

    def _obs(self, ks):
        return {"front_rgb_list": [np.full((4, 4, 3), k, np.uint8) for k in ks],
                "wrist_rgb_list": [np.zeros((4, 4, 3), np.uint8) for _ in ks],
                "front_depth_list": [np.full((4, 4, 1), 1000 + k, np.int16) for k in ks],
                "front_camera_extrinsic_list": [np.eye(4)[:3] + k for k in ks],
                "eef_state_list": [np.array([0.1 * k, 0.2, 0.3, 0, 0, 0]) for k in ks],
                "gripper_state_list": [np.array([0.01 * k, 0.02]) for k in ks],
                "joint_state_list": [np.zeros(7) for _ in ks]}

    def reset(self):
        return self._obs([1, 2, 3]), {"task_goal": ["pick up the red cube"], "front_camera_intrinsic": np.eye(3) * 2,
                                      "available_multi_choices": MENU, "simple_subgoal_online": "NO RECORD"}

    def step(self, action):
        self.n += 1
        info = {"status": "success" if self.n >= 20 else "ongoing",
                "available_multi_choices": MENU if self.n < 10 else MENU[:1]}  # a menu that changes: must not be read
        return self._obs([3 + self.n]), 0.0, self.n >= 20, False, info

    def close(self):
        pass


def test_official_inputs_the_memory_reads_only_what_reset_and_step_return(monkeypatch):
    import official_inputs as oi

    seen, fed = [], []

    class Hodor:
        t, seconds, classes = 0, 0.0, ["cube."]

        def __init__(self, goal, episode):
            assert goal == "pick up the red cube"

        def step(self, frame):
            seen.append(frame)
            return [{"actor_name": "cube_0"}]

    class Stream:
        digest, meta = "d", None

        def __init__(self, task, rows, goal, episode, split, bridge):
            pass

        def feed(self, rows):
            fed.extend(rows)
            return rows

    env, pi = OfficialEnv(), FakePi()
    film = SimpleNamespace(add=lambda obs: None, close=lambda: None)
    ep = SimpleNamespace(MAX_DECISIONS=50, Decision=Decision, _last=lambda x: x, _batch=lambda obs: len(obs["front_rgb_list"]),
                         _menu=lambda info: list(info.get("available_multi_choices") or []))
    log = SimpleNamespace(goal="", menu=None, decisions=[], outcome="", error="")
    monkeypatch.setenv("PI05_SUBGOAL", "memory")
    monkeypatch.setenv("PI05_INPUTS", "official")
    monkeypatch.setattr(pe, "_start", lambda *a: (ep, "NO RECORD", log, env, oi.Inputs(Hodor), film))
    monkeypatch.setattr(pe, "SceneStream", Stream)
    monkeypatch.setattr(pe, "Pi05", lambda: pi)
    monkeypatch.setattr(pe.socket, "create_connection", lambda *a, **kw: SimpleNamespace(close=lambda: None))
    policy = FakePolicy([PICK, PICK], [VIEW1, VIEW1])
    policy.start = lambda **kw: None
    out = pe.run_episode("VideoRepick", 0, "train", policy, {"mode": "clean", "seed": 1, "dropout": 0, "jitter_px": 0})
    assert out.outcome == "success", out.error
    assert out.goal == "pick up the red cube" and out.demo_rows == 2 and out.reset_batch == 3
    assert len(fed) == 3 + 20 and [r["is_video_demo"] for r in fed[:4]] == [True, True, False, False]
    assert [r["arm"]["xyz"] for r in fed[:4]] == [pytest.approx([0.1 * k, 0.2, 0.3]) for k in (1, 2, 3, 4)]
    assert [r["arm"]["opening"] for r in fed[:4]] == [pytest.approx(0.01 * k + 0.02) for k in (1, 2, 3, 4)]
    assert all(r["visible_object_records"] == [{"actor_name": "cube_0"}] for r in fed)
    rgb, depth, K, E = seen[3]
    assert rgb[0, 0, 0] == 4 and depth.shape == (4, 4) and depth[0, 0] == pytest.approx(1.004)
    assert K[0, 0] == 2 and E.shape == (3, 4) and E[0, 0] == 5
    assert [c["rows"] for d in out.decisions for c in d["chunks"]] == [16, 4]
    assert out.menu == MENU and out.pi05["menu_changes"] == 11  # read at the reset only; later changes are counted


def test_official_inputs_need_the_perception_and_the_old_path_must_be_asked_for(monkeypatch):
    monkeypatch.delenv("PI05_INPUTS", raising=False)
    monkeypatch.setenv("MEMMOD_PERCEPTION", "hodor")
    assert pe.inputs() == "official"
    monkeypatch.setenv("MEMMOD_PERCEPTION", "")
    assert pe.inputs() == "capture"  # true-state runs (diagnosis) read the simulator by definition
    monkeypatch.setenv("PI05_INPUTS", "official")
    with pytest.raises(SystemExit):
        pe.inputs()


def test_the_button_is_the_latest_one_seen_on_the_table():
    """A "button" seen above BUTTON_Z is not one (ai/plans/pi05_exec.md, "修法 4"); none on the table: the first one
    with a pixel, flagged as not credible."""
    def policy(buttons):  # name -> (xyz, pixel, last seen)
        mem = SimpleNamespace(objects=lambda cls=None: list(buttons), pixel=lambda o: buttons[o][1],
                              xyz=lambda o: buttons[o][0], last_seen=lambda o: buttons[o][2])
        return SimpleNamespace(mem3=SimpleNamespace(mem=mem))

    arm, old, new = ([0.0, 0.0, 0.29], [6, 128], 90), ([-0.2, 0.0, 0.02], [60, 120], 40), ([-0.2, 0.0, 0.02], [61, 121], 80)
    assert pe._button(policy({"button_0": arm, "button_1": old, "button_2": new})) == ([61, 121], True)
    assert pe._button(policy({"button_0": arm, "button_1": (None, None, None)})) == ([6, 128], False)
    assert pe._button(policy({"button_0": (None, [5, 5], 3)})) == ([5, 5], False)  # no position: not credible
    for z, credible in ((0.09, False), (0.05, False), (0.049, True)):  # the line itself is not on the table
        assert pe._button(policy({"button_0": ([0.0, 0.0, z], [7, 7], 1)})) == ([7, 7], credible)
    import numpy as np
    for nowhere in (np.array(np.nan), np.full(3, np.nan), np.array([0.1, 0.2])):  # what the memory gives for no position
        assert pe._button(policy({"button_0": (nowhere, [5, 5], 3)})) == ([5, 5], False)
        assert pe._button(policy({"button_0": (nowhere, [5, 5], 9), "button_1": old})) == ([60, 120], True)
    assert pe._button(policy({})) == (None, True)  # a task without a button
    assert pe._button(SimpleNamespace()) == (None, True)


def test_a_task_without_sentences_ends_at_once_as_a_loss(monkeypatch):
    out, pi, policy, env = run(monkeypatch, {"moving": lambda n: True}, [PICK], [VIEW1], task="BinFill")
    assert out.outcome == "no_subgoal" and not out.success and env.n == 0 and pi.asked == [] and out.decisions == []


# ---- the mode rcigu: what is not known is said without coordinates (ai/plans/pi05_exec.md, "方法修改") ----------------
SWING = ("pick up the green cube, move it to the top of the right-side target, then move it to the top of the "
         "left-side target, repeating this back and forth motion twice")
UNMASK = ("watch the video carefully, then pick up the container hiding the green cube, finally pick up another "
          "container hiding the blue cube")


def test_free_sentences_are_the_benchmark_names_word_for_word():
    """U1 (Translator(free=True)): a sentence whose point is missing is the subgoal's `name` of the task file, word
    for word, with the same ordinals as the grounded ones. free=False (the default, the old modes): None."""
    t = Translator("SwingXtimes", SWING, free=True)
    move = lambda step, side, point=None: t.sentence("move to the top of the target", point, [f"step {step} of 7"],
                                                     f"move {side}")
    assert t.sentence("pick up the cube", None, ["step 1 of 7"], "pick cube") == "pick up the green cube"
    assert move(2, "right") == "move to the top of the right-side target for the first time"
    assert move(2, "right") == "move to the top of the right-side target for the first time"  # given again
    assert move(3, "left") == "move to the top of the left-side target for the first time"
    assert move(4, "right", [90, 200]) == "move to the top of the right-side target at <90, 200> for the second time"
    assert move(5, "left") == "move to the top of the left-side target for the second time"  # one count for both forms
    assert t.sentence("press the button", None, ["step 7 of 7"], "press") == "press the button"
    t = Translator("VideoRepick", "watch the video carefully, then pick up the same block twice", free=True)
    pick = lambda step, *more: t.sentence("pick up the cube", None, [f"step {step} of 5", *more], "pick block")
    assert pick(1) == "pick up the correct cube for the first time"
    assert pick(3) == "pick up the correct cube for the second time"
    assert pick(4, "the object seems not held") == "pick up the correct cube for the second time"  # no new ordinal
    assert t.sentence("press the button to finish", None, ["step 5 of 5"], "press") == "press the button to finish"
    t = Translator("VideoUnmaskSwap", UNMASK, free=True)
    pick = lambda step: t.sentence("pick up the container", None, [f"step {step} of 3"], "pick")
    assert pick(1) == "pick up the container that hides the green cube"
    assert pick(3) == "pick up the container that hides the blue cube"
    # the old modes: the same calls give None
    assert Translator("SwingXtimes", SWING).free is False
    for free, none in ((False, True), (True, False)):
        t = Translator("SwingXtimes", SWING, free=free)
        assert (t.sentence("pick up the cube", None, ["step 1 of 7"], "pick cube") is None) is none
        assert (t.sentence("move to the top of the target", None, ["step 2 of 7"], "move right") is None) is none
        assert (t.sentence("press the button", None, ["step 7 of 7"], "press") is None) is none
        t = Translator("VideoRepick", "pick up the same block twice", free=free)
        assert (t.sentence("pick up the cube", None, ["step 1 of 5"], "pick block") is None) is none
        assert (t.sentence("press the button to finish", None, ["step 5 of 5"], "press") is None) is none
        t = Translator("VideoUnmaskSwap", UNMASK, free=free)
        assert (t.sentence("pick up the container", None, ["step 1 of 3"], "pick") is None) is none


def test_free_changes_nothing_when_the_point_is_there_or_another_part_is_missing():
    """U1 and U2: with a point (or a button pixel) free=True gives the grounded sentence of free=False, letter for
    letter; a sentence that lacks something else than the point (the colour, the side, a third colour, an action
    that is not on the menu) is None in both: there is nothing to say."""
    calls = [("SwingXtimes", SWING, ("pick up the cube", [120, 80], ["step 1 of 7"], "pick cube")),
             ("SwingXtimes", SWING, ("move to the top of the target", [90, 200], ["step 2 of 7"], "move right")),
             ("SwingXtimes", SWING, ("put the cube on the table", None, ["step 6 of 7"], "put")),
             ("SwingXtimes", SWING, ("press the button", None, ["step 7 of 7"], "press", [30, 31])),
             ("VideoRepick", "x", ("pick up the cube", [100, 50], ["step 1 of 5"], "pick block")),
             ("VideoRepick", "x", ("put it down", None, ["step 2 of 5"], "put")),
             ("VideoRepick", "x", ("press the button to finish", None, ["step 5 of 5"], "press", [9, 8])),
             ("VideoUnmaskSwap", UNMASK, ("pick up the container", [60, 70], ["step 1 of 3"], "pick")),
             ("VideoUnmaskSwap", UNMASK, ("put down the container", None, ["step 2 of 3"], "put")),
             ("RouteStick", "x", ("move to the nearest left target by circling around the stick clockwise",))]
    for task, goal, args in calls:
        plain, free = Translator(task, goal).sentence(*args), Translator(task, goal, free=True).sentence(*args)
        assert plain is not None and free == plain, args
    nothing = [("SwingXtimes", "pick up the cube", ("pick up the cube", None, ["step 1 of 7"], "pick cube")),  # no colour
               ("SwingXtimes", SWING, ("move to the top of the target", None, ["step 2 of 7"], "move target")),  # no side
               ("SwingXtimes", SWING, ("move to the top of the target", [1, 2], ["step 2 of 7"], "move target")),
               ("SwingXtimes", SWING, ("dance", None, ["step 1 of 7"], "")),
               ("VideoRepick", "x", ("press the button", None, ["step 5 of 5"], "press")),  # another task's action
               ("RouteStick", "x", ("pick up the cube", None))]
    for task, goal, args in nothing:
        for free in (False, True):
            assert Translator(task, goal, free=free).sentence(*args) is None, (args, free)
    for free in (False, True):
        t = Translator("VideoUnmaskSwap", UNMASK, free=free)
        for step in (1, 3):
            t.sentence("pick up the container", [60, 70], [f"step {step} of 3"], "pick")
        assert t.sentence("pick up the container", None, ["step 5 of 3"], "pick") is None  # a third colour
        with pytest.raises(ValueError):
            Translator("BinFill", "press the button", free=free)


def test_a_free_sentence_gets_its_point_as_soon_as_there_is_one_and_then_keeps_it():
    """Sentences.next in free mode: the sentence given without coordinates is replaced by the grounded one at the
    first chunk of the same step that has a point (same ordinal); a grounded sentence is kept, whatever the point
    does afterwards (it moves, it is lost). The press sentences get the button's pixel the same way."""
    s = pe.Sentences(Translator("VideoRepick", "pick up and put down the same block twice", free=True))
    free, cmd = "pick up the correct cube for the first time", lambda point: {"choice": "a", "point": point}
    assert s.next(cmd(None), view(1), "pick up the cube") == free
    assert s.next(cmd(None), view(1), "pick up the cube") == free
    assert s.next(None, view(1, "role block not bound", why="role unknown")) == free  # no command, same step: kept
    grounded = "pick up the correct cube at <100, 50> for the first time"
    assert s.next(cmd([100, 50]), view(1), "pick up the cube") == grounded
    assert s.next(cmd([90, 70]), view(1), "pick up the cube") == grounded  # the point moved: kept
    assert s.next(cmd(None), view(1), "pick up the cube") == grounded  # the point is lost: kept
    assert s.next({"choice": "b", "point": None}, view(2, why="put"), "put it down") == "put it down"
    assert s.next({"choice": "b", "point": None}, view(2, why="put"), "put it down") == "put it down"
    assert s.next(cmd(None), view(3), "pick up the cube") == "pick up the correct cube for the second time"
    assert s.next(cmd([7, 8]), view(3), "pick up the cube") == "pick up the correct cube at <7, 8> for the second time"
    press = lambda button: s.next({"choice": "c", "point": None}, view(5, why="press"), "press the button to finish",
                                  button)
    assert press(None) == "press the button to finish"
    assert press([9, 8]) == "press the button at <9, 8> to finish"
    assert press([40, 40]) == "press the button at <9, 8> to finish" and press(None).endswith("<9, 8> to finish")


def test_without_free_a_step_without_a_point_still_has_no_sentence():
    """The old modes (Translator free=False): no point, no sentence (the episode ends there); the first sentence of
    a step is kept as before."""
    s = pe.Sentences(Translator("VideoRepick", "pick up and put down the same block twice"))
    cmd = lambda point: {"choice": "a", "point": point}
    assert s.next(cmd(None), view(1), "pick up the cube") is None and s.text is None and s.key is None
    first = s.next(cmd([100, 50]), view(1), "pick up the cube")
    assert first == "pick up the correct cube at <100, 50> for the first time"
    assert s.next(cmd([90, 70]), view(1), "pick up the cube") == first
    assert s.next(cmd(None), view(1), "pick up the cube") == first
    assert s.next({"choice": "c", "point": None}, view(5, why="press"), "press the button to finish", None) is None


def test_evidence_is_read_from_the_mode_of_the_policy_and_only_rcigu_has_it():
    """pe._evidence(policy): the option "evidence" of the policy's memory mode (module.MODES); off for every other
    mode, for a programs directory, and for a policy without a memory."""
    from arbiter_kb.memmod.module import MODES

    named = lambda programs: SimpleNamespace(mem3=SimpleNamespace(programs=programs))
    assert [m for m in MODES if pe._evidence(named(m))] == ["rcigu", "rcigt"]
    assert pe._evidence(named("rcigu")) is True and pe._evidence(named("rcigs")) is False
    for policy in (named("rci"), named("ref"), named(ROOT / "arbiter_kb/memmod/programs/rci"), named(None),
                   SimpleNamespace(mem3=SimpleNamespace()), SimpleNamespace(mem3=None), SimpleNamespace()):
        assert pe._evidence(policy) is False


STILL = [[-0.2, 0.0, 0.02]] * 3  # a button on the table, seen three times at one position


def button_policy(programs, things, places=None, bound=None):
    """A policy in the mode `programs` whose memory saw `things`: name -> (xyz per frame (None: not seen in that
    frame), pixel, last seen). Names that start with "button" are of the class button."""
    n = max([len(v[0]) for v in things.values()] or [0])
    frames = [SimpleNamespace(obs=SimpleNamespace(objects={
        o: SimpleNamespace(xyz=np.asarray(v[0][k], float), visible=True)
        for o, v in things.items() if k < len(v[0]) and v[0][k] is not None})) for k in range(n)]
    last = lambda o: next((np.asarray(p, float) for p in reversed(things[o][0]) if p is not None), None)
    mem = SimpleNamespace(objects=lambda cls=None: [o for o in things if o.startswith(cls or "")],
                          pixel=lambda o: things[o][1], xyz=last, last_seen=lambda o: things[o][2],
                          frames=lambda phase=None: frames, cache={"places": places or {}, "bound": bound or {}})
    return SimpleNamespace(mem3=SimpleNamespace(mem=mem, programs=programs))


def test_rcigu_r3_a_button_must_be_on_the_table_and_still():
    """R3 (pe._button under evidence): a button candidate has the class, is lower than BUTTON_Z and is still (seen
    at least anchors.TABLE_MIN_N times, not moving). U1: no such candidate gives no pixel (not the first "button"
    seen), flagged as not credible. rcigs on the same memory: the latest low one, or else the first one seen."""
    from arbiter_kb.memmod import anchors

    assert anchors.TABLE_MIN_N == 3 and pe.BUTTON_Z == 0.05
    both = lambda things, **kw: [pe._button(button_policy(p, things, **kw)) for p in ("rcigu", "rcigs")]
    assert both({"button_0": (STILL, [60, 120], 40)}) == [([60, 120], True)] * 2
    assert both({"button_0": (STILL[:2], [60, 120], 40)}) == [(None, False), ([60, 120], True)]  # seen twice only
    assert both({"button_0": (STILL[:2] + [None, None], [60, 120], 40)}) == [(None, False), ([60, 120], True)]
    nan = [STILL[0], STILL[0], [np.nan, np.nan, np.nan], STILL[0]]  # a sighting without a position is not counted
    assert both({"button_0": (nan, [60, 120], 40)}) == [([60, 120], True)] * 2
    assert both({"button_0": (nan[1:], [60, 120], 40)}) == [(None, False), ([60, 120], True)]  # two with a position
    moving = [[-0.2, 0.05 * k, 0.02] for k in range(4)]  # 5 cm a frame: the arm's "button", passing low
    assert both({"button_0": (moving, [60, 120], 40)}) == [(None, False), ([60, 120], True)]
    high = [[0.0, 0.0, 0.29]] * 3  # still, in the air
    assert both({"button_0": (high, [6, 128], 90)}) == [(None, False), ([6, 128], False)]
    assert both({"button_0": ([[0.0, 0.0, pe.BUTTON_Z]] * 3, [7, 7], 1)}) == [(None, False), ([7, 7], False)]
    assert both({"button_0": ([[0.0, 0.0, 0.049]] * 3, [7, 7], 1)}) == [([7, 7], True)] * 2
    # the latest of the credible ones; a later one that is not credible does not replace it
    two = {"button_1": (STILL, [60, 120], 40), "button_2": ([[0.1, 0.1, 0.02]] * 3, [61, 121], 80)}
    assert both(two) == [([61, 121], True)] * 2
    assert both({**two, "button_3": (moving, [5, 5], 99)}) == [([61, 121], True), ([5, 5], True)]
    assert both({**two, "button_3": (high, [5, 5], 99)}) == [([61, 121], True)] * 2
    # other classes are never candidates; no button at all is credible (a task without one)
    assert both({"cube_0": (STILL, [60, 120], 40)}) == [(None, True)] * 2
    assert both({}) == [(None, True)] * 2


def test_rcigu_r2_the_thing_bound_to_a_role_is_not_the_button():
    """R2 (pe._button under evidence): a button candidate within anchors.MERGE_M of a bound place
    (mem.cache["places"]) or of a bound object (mem.cache["bound"], an object id) is that thing, not the button;
    further away than MERGE_M it is the button. rcigs does not look at the roles."""
    from arbiter_kb.memmod import anchors

    assert anchors.MERGE_M == 0.05
    things = {"button_0": (STILL, [60, 120], 40), "cube_0": ([[-0.2, 0.03, 0.02]] * 3, [1, 1], 40),
              "cube_1": ([[-0.2, 0.06, 0.02]] * 3, [2, 2], 40)}
    b = lambda programs="rcigu", **kw: pe._button(button_policy(programs, things, **kw))
    at = lambda d: np.array([-0.2, d])
    assert b() == ([60, 120], True)
    assert b(places={"right": at(0.03)}) == (None, False)  # the "button" is the right target
    assert b(places={"right": at(-0.049)}) == (None, False) and b(places={"right": at(0.051)}) == ([60, 120], True)
    assert b(places={"right": at(0.2), "left": at(0.0)}) == (None, False)  # any role
    assert b(places={"right": at(0.2), "block": None}) == ([60, 120], True)  # a role without a place takes nothing
    assert b(bound={"cube": "cube_0"}) == (None, False)  # the "button" is the cube to pick
    assert b(bound={"cube": "cube_1"}) == ([60, 120], True)
    assert b(bound={"cube": None, "right": {"cls": "target", "xy": at(0.0), "px": [1, 2]}}) == ([60, 120], True)
    # (a profile is a place: it takes the button through mem.cache["places"], as primitives._bind_places stores it)
    two = {**things, "button_1": ([[0.1, 0.1, 0.02]] * 3, [61, 121], 20)}
    assert pe._button(button_policy("rcigu", two, places={"right": at(0.0)})) == ([61, 121], True)  # the free one
    for kw in ({"places": {"right": at(0.03)}}, {"bound": {"cube": "cube_0"}}, {"places": {"right": at(0.0)}}):
        assert b("rcigs", **kw) == ([60, 120], True)


def test_rcigu_a_still_button_tolerates_a_few_sightings_that_are_off():
    """R3, "still" as ai/plans/pi05_exec.md ("方法修改的实现记录") measures it: half of the sightings within
    pe.STILL_M of their median position, not the standard deviation (the arm passing in front shifts a few
    sightings a lot and must not disqualify a button). R2 compares that median position with the roles."""
    r = pe.STILL_M
    assert r == 0.01
    jitter = lambda d, n=5: [[-0.2, 0.0, 0.02]] * n + [[-0.2, d, 0.02]] * n
    ok = lambda sightings, **kw: pe._button(button_policy("rcigu", {"button_0": (sightings, [60, 120], 40)}, **kw))
    assert ok(jitter(1.8 * r)) == ([60, 120], True) and ok(jitter(2.2 * r)) == (None, False)
    shifted = [[-0.2, 0.0, 0.02]] * 5 + [[-0.2, 0.2, 0.02]] * 2  # two sightings 20 cm off
    assert ok(shifted) == ([60, 120], True)
    assert ok(shifted, places={"right": np.array([-0.2, 0.2])}) == ([60, 120], True)  # the median is not there
    assert ok(shifted, places={"right": np.array([-0.2, 0.0])}) == (None, False)


@pytest.mark.parametrize("programs", ["rcigs", "rcig", "rcis", "primc", "ref", None])
def test_the_button_of_the_old_modes_is_as_before(programs):
    """The assertions of test_the_button_is_the_latest_one_seen_on_the_table for a policy that names an old mode;
    its memory has no frames and no cache, so the evidence rules (R2, R3) are not even read."""
    def policy(buttons):  # name -> (xyz, pixel, last seen)
        mem = SimpleNamespace(objects=lambda cls=None: list(buttons), pixel=lambda o: buttons[o][1],
                              xyz=lambda o: buttons[o][0], last_seen=lambda o: buttons[o][2])
        return SimpleNamespace(mem3=SimpleNamespace(mem=mem, programs=programs))

    arm, old, new = ([0.0, 0.0, 0.29], [6, 128], 90), ([-0.2, 0.0, 0.02], [60, 120], 40), ([-0.2, 0.0, 0.02], [61, 121], 80)
    assert pe._button(policy({"button_0": arm, "button_1": old, "button_2": new})) == ([61, 121], True)
    assert pe._button(policy({"button_0": arm, "button_1": (None, None, None)})) == ([6, 128], False)
    assert pe._button(policy({"button_0": (None, [5, 5], 3)})) == ([5, 5], False)
    for z, credible in ((0.09, False), (0.05, False), (0.049, True)):
        assert pe._button(policy({"button_0": ([0.0, 0.0, z], [7, 7], 1)})) == ([7, 7], credible)
    for nowhere in (np.array(np.nan), np.full(3, np.nan), np.array([0.1, 0.2])):
        assert pe._button(policy({"button_0": (nowhere, [5, 5], 3)})) == ([5, 5], False)
        assert pe._button(policy({"button_0": (nowhere, [5, 5], 9), "button_1": old})) == ([60, 120], True)
    assert pe._button(policy({})) == (None, True)
    # and rcigu on a button without a usable position: nothing is guessed, nothing raises
    for nowhere in (None, np.array(np.nan), np.full(3, np.nan), np.array([0.1, 0.2])):
        mem = SimpleNamespace(objects=lambda cls=None: ["button_0"], pixel=lambda o: [5, 5], xyz=lambda o: nowhere,
                              last_seen=lambda o: 3)
        assert pe._button(SimpleNamespace(mem3=SimpleNamespace(mem=mem, programs="rcigu"))) == (None, False)


def test_the_episode_gives_the_free_sentence_in_rcigu_and_ends_in_the_old_modes(monkeypatch):
    """run_episode builds Translator(..., free=_evidence(policy)). U1: a step without a point is executed under the
    coordinate-free sentence and gets its coordinates at the first chunk that has a point. rcigs and a policy that
    names no mode: the episode ends at once with "no_subgoal", as test_no_sentence_and_env_error says."""
    class Moded(FakePolicy):
        programs = None

        def __init__(self, commands, views):
            super().__init__(commands, views)
            if self.programs is not None:
                self.mem3.programs = self.programs

    monkeypatch.setattr(sys.modules[__name__], "FakePolicy", Moded)
    nowhere, put = {"choice": "a", "point": None}, {"choice": "b", "point": None}
    monkeypatch.setattr(Moded, "programs", "rcigu")
    out, pi, policy, env = run(monkeypatch, {"moving": lambda n: True}, [nowhere, nowhere, PICK, PICK, put],
                               [VIEW1, VIEW1, VIEW1, VIEW1, VIEW2])
    free, grounded = "pick up the correct cube for the first time", "pick up the correct cube at <100, 50> for the first time"
    assert pi.asked == [free, free, grounded, grounded, "put it down"] and env.n == 5 * pe.CHUNK
    assert [c["subgoal"] for d in out.decisions for c in d.get("chunks", [])] == pi.asked
    assert policy.done == [("a", "executed", "ongoing")] * 4 + [("b", "executed", "ongoing")]
    for programs in ("rcigs", None):
        monkeypatch.setattr(Moded, "programs", programs)
        out, pi, policy, env = run(monkeypatch, {"moving": lambda n: True}, [nowhere, PICK], [VIEW1, VIEW1])
        assert out.outcome == "no_subgoal" and out.pi05["env_steps"] == 0 and pi.asked == [] and env.n == 0


# ---- timed steps: rules T1 and T2 (ai/plans/pi05_exec.md, "原则三的细则"); written from the rules, before the wiring ---
STOP_GOAL = "press the button to stop the cube on the target for the second time"
STOP_ACTIONS = ("move to the top of the button to prepare", "remain static", "press button to stop the cube")


def test_stop_cube_has_sentences():
    import pi05_subgoal

    assert "StopCube" in pi05_subgoal.TASKS
    assert set(pi05_subgoal.TASKS) >= {"SwingXtimes", "VideoRepick", "VideoUnmaskSwap", "RouteStick"}
    Translator("StopCube", STOP_GOAL)  # does not raise


@pytest.mark.parametrize("free", [False, True])
def test_stop_cube_sentences_with_their_pixels(free):
    """Word for word the task file's sentences: the prepare names the button's pixel, the press the place's."""
    prepare, static, press = STOP_ACTIONS
    t = Translator("StopCube", STOP_GOAL, free=free)
    assert t.sentence(prepare, point=None, button=[60, 120]) == "move to the top of the button at <60, 120> to prepare"
    assert t.sentence(prepare, point=[90, 30], button=[60, 120]) == "move to the top of the button at <60, 120> to prepare"
    assert t.sentence(static, point=None, button=None) == "remain static"
    assert t.sentence(static, point=[90, 30], button=[60, 120]) == "remain static"
    assert t.sentence(press, point=[90.4, 29.6], button=None) == "press the button to stop the cube on the target at <90, 30>"
    assert t.sentence(press, point=[90, 30], button=[60, 120]) \
        == "press the button to stop the cube on the target at <90, 30>"
    assert t.sentence("press the button", point=[90, 30], button=[60, 120]) is None  # not a menu option of the task


def test_stop_cube_sentences_without_a_pixel():
    """U1: a pixel that is not known: free=True gives the benchmark's sentence without coordinates, free=False None.
    Each sentence looks at its own pixel only (the prepare at the button's, the press at the place's)."""
    prepare, static, press = STOP_ACTIONS
    t = Translator("StopCube", STOP_GOAL, free=True)
    assert t.sentence(prepare, point=None, button=None) == "move to the top of the button to prepare"
    assert t.sentence(prepare, point=[90, 30], button=None) == "move to the top of the button to prepare"
    assert t.sentence(press, point=None, button=None) == "press the button to stop the cube on the target"
    assert t.sentence(press, point=None, button=[60, 120]) == "press the button to stop the cube on the target"
    assert t.sentence(static) == "remain static"
    t = Translator("StopCube", STOP_GOAL)
    assert t.free is False
    assert t.sentence(prepare, point=None, button=None) is None and t.sentence(prepare, point=[90, 30]) is None
    assert t.sentence(press, point=None, button=None) is None and t.sentence(press, button=[60, 120]) is None
    assert t.sentence(static) == "remain static"


def _memory_at(t_latest):
    """A real memory (arbiter_kb.memmod) whose latest frame has the time t_latest."""
    from arbiter_kb.memmod import MemoryModule
    from arbiter_kb.params import Params
    from arbiter_kb.types import EpisodeMeta, FrameObs, ObjObs

    m = MemoryModule(Params(), "StopCube")
    m.reset(EpisodeMeta("robomme_common", 0, "val", STOP_GOAL, [("cube_0", "cube", {})], None, None))
    cube = ObjObs("cube_0", "cube", True, np.array([0.1, 0.0, 0.02]), np.array([128.0, 88.0]), 1.0)
    m.feed([FrameObs(t, {"cube_0": cube}, np.array([0.0, 0.0, 0.2]), 0.08, False) for t in range(t_latest + 1)])
    return m.mem


def test_slice_steps_is_a_whole_chunk_unless_a_wait_ends_inside_it():
    """T1: the last slice of a wait runs only up to mem.cache["wait_until"]: min(chunk, max(1, ceil(wait_until -
    the latest frame time))); without a wait_until the whole chunk."""
    assert pe.CHUNK == 16
    mem = _memory_at(40)
    assert pe.slice_steps(mem) == 16  # no "wait_until" in the cache
    mem.cache["wait_until"] = None
    assert pe.slice_steps(mem) == 16
    for until, want in ((100, 16), (57, 16), (56, 16), (55.2, 16), (55, 15), (45, 5), (44.2, 5), (44.0, 4), (41, 1),
                        (40.3, 1), (40, 1), (12, 1)):
        mem.cache["wait_until"] = until
        assert pe.slice_steps(mem) == want and isinstance(pe.slice_steps(mem), int), until
    mem.cache["wait_until"] = 45
    assert pe.slice_steps(mem, chunk=8) == 5 and pe.slice_steps(mem, chunk=4) == 4 and pe.slice_steps(mem, 8) == 5
    assert pe.slice_steps(_memory_at(44)) == 16 and pe.slice_steps(mem, chunk=pe.CHUNK) == 5
    later = _memory_at(44)
    later.cache["wait_until"] = 45
    assert pe.slice_steps(later) == 1  # counted from the latest frame, not from a fixed time


def _act_once(steps, chunks=1, **kw):
    cap = SimpleNamespace(exec_rows=[], errors=[])
    env, pi = FakeEnv(cap, **kw), FakePi()
    ep = SimpleNamespace(_last=lambda x: x, _menu=lambda info: [])
    film, events = SimpleNamespace(add=lambda obs: None), SimpleNamespace(emit=lambda *a, **k: None)
    state, left = {"steps": 0, "info": {}, "menu": MENU}, [chunks]

    def stop(motion, info):
        left[0] -= 1
        return left[0] <= 0
    args = (ep, env, cap, film, pi, "goal", "remain static", state, stop, events, 0)
    out = pe._act(*args) if steps == "default" else pe._act(*args, steps=steps)
    return out, env, pi, state


def test_act_runs_only_the_first_steps_of_each_chunk():
    """_act(steps=k): of every chunk pi0.5 gives, only the first k actions are executed; None (the default): all."""
    for steps, n in (("default", 16), (None, 16), (16, 16), (5, 5), (1, 1)):
        (chunks, how, _), env, pi, state = _act_once(steps)
        assert (env.n, state["steps"], pi.requests, how) == (n, n, 1, "stop"), steps
        assert [c["rows"] for c in chunks] == [n] and chunks[0]["subgoal"] == "remain static"
    (chunks, how, _), env, pi, state = _act_once(5, chunks=3)
    assert (env.n, pi.requests, how) == (15, 3, "stop") and [c["rows"] for c in chunks] == [5, 5, 5]
    (chunks, how, _), env, pi, state = _act_once(5, end=3)  # the episode ends inside the short slice
    assert (env.n, how) == (3, "terminated")
