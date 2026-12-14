"""The memory's rows from what the benchmark returns, and from nothing else (ai/plans/pi05_exec.md, "修法 0").

Every frame of the obs lists of env.reset() / env.step(): front RGB, depth and extrinsic go to HODOR with the
intrinsic from info; the hand position is eef_state_list[:3], the finger opening the sum of gripper_state_list.
No capture hook, nothing of env.unwrapped. The frame loop is the one of stress/plus_episode.py (IO.ingest, _view,
_intrinsics) on the branch claude/robomme-plus-8d27f8, copied because that file needs the Plus executor; when the
branches meet, keep one.
"""
from __future__ import annotations

import numpy as np

from arbiter_kb.executor import geometric as geo

FLAGS = dict(include_front_depth=True, include_front_camera_extrinsic=True, include_front_camera_intrinsic=True)


def _np(x):
    x = x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
    return x[0] if x.ndim and x.shape[0] == 1 and x.ndim > 1 else x


def _get(d: dict, *names):
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return None


class Inputs:
    """hodor_factory(goal, episode) -> an object with step((rgb, depth m, K, E)) -> records."""

    def __init__(self, hodor_factory):
        self.factory, self.hodor, self.t, self.K = hodor_factory, None, 0, None
        self.exec_rows, self.errors = [], []

    def start(self, goal: str, episode: int) -> None:
        self.hodor = self.factory(goal, episode)

    def rows(self, obs: dict, info: dict, demo_frames: int = 0) -> list[dict]:
        k = _get(info or {}, "front_camera_intrinsic")
        if k is not None:
            self.K = np.asarray(_np(k), float).reshape(3, 3)
        rgbs, out = _get(obs, "front_rgb_list") or [], []
        for i in range(len(rgbs)):
            one = {k: v[i] for k, v in obs.items() if isinstance(v, (list, tuple)) and len(v) == len(rgbs)}
            d, E, recs = _get(one, "front_depth_list"), _get(one, "front_camera_extrinsic_list"), []
            if d is None or E is None or self.K is None:
                self.errors.append({"t": self.t, "error": "no front depth or calibration"})
            else:
                recs = self.hodor.step((np.ascontiguousarray(_np(one["front_rgb_list"]).astype(np.uint8)),
                                        geo.depth_m(_np(d)).astype(np.float32), self.K.astype(np.float32),
                                        np.asarray(_np(E), float).reshape(3, 4).astype(np.float32)))
            if _get(one, "eef_state_list") is None or _get(one, "gripper_state_list") is None:
                raise RuntimeError(f"frame {self.t}: no eef_state_list or gripper_state_list entry in the obs")
            eef = np.asarray(_np(_get(one, "eef_state_list")), float).reshape(-1)
            grip = np.asarray(_np(_get(one, "gripper_state_list")), float).reshape(-1)
            out.append({"visible_object_records": recs, "is_video_demo": i < demo_frames, "t": self.t,
                        "arm": {"xyz": eef[:3].tolist(), "opening": float(grip[:2].sum())}})
            self.t += 1
        return out

    def step(self, obs: dict, info: dict) -> None:
        self.exec_rows += self.rows(obs, info)

    def finish(self, arm: str) -> dict:
        h = self.hodor
        return {"mode": "hodor", "inputs": "official", "frames": getattr(h, "t", None),
                "classes": getattr(h, "classes", None), "perception_s": round(getattr(h, "seconds", 0.0), 1)}

    def remove(self) -> None:
        pass
