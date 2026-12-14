"""Perceived object rows for the memmod harness (MEMMOD_PERCEPTION=hodor; common_episode.py).

MEMI's Capture records every simulator step with the simulator's object records (segmentation ids, poses). Here
those records are replaced by what the HODOR pipeline (GroundingDINO -> SAM -> Cutie, sg_pilot's perception worker;
stress/perceive.slot_row) finds in the same front frame. Both the memory (SceneStream) and the text the controller
reads (MEMI's timeline) are built from `visible_object_records`, so neither sees the simulator's objects. The
simulator records stay in the row as `gt_object_records`, for scoring only (SceneStream.score_beliefs and the
perception log); no program and no prompt reads them. The arm's proprioception (`row["arm"]`) stays from the
simulator: a real robot knows its own joints.

Vocabulary (no scene counts): stress/perceive.open_config (generic container / cube slots and the instruction's
coloured phrases), plus one "button." slot when the instruction names a button (EXTRA_NOUNS). The instruction's other
generic nouns get no slot: MEMI's text has no name for a stick, and RoboMME names RouteStick's sticks as cubes.

The detector needs the goal, which is known only after reset() has generated the demonstration, so the reset rows
keep their frames until set_goal() and are perceived then, in order; the tracker runs on without a break into the
execution steps, which are perceived as they are recorded.

Demo cache (MEMMOD_PERCEPTION_DIR/demo_cache/<task>_ep<episode>.json.gz): the first arm to run an episode stores the
perceived records of the reset rows. A later arm checks that the simulator gave the same reset rows (hash of their
simulator records) and then uses the stored records, so both arms read the same perceived demonstration; it still
runs the tracker over the demo frames (the tracker's state at the end of the demo is needed for the execution) and
logs how often its own records agree with the stored ones.

Per-episode log (MEMMOD_PERCEPTION_DIR/log/<task>_ep<episode>_<arm>.json.gz): for every row the simulator records
and the perceived records, both as [label, [y, x], [x, y, z]].
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SG_PILOT = Path(os.environ.get("SG_PILOT_DIR", "/workspace/sg/notebooks/pilot"))
EXTRA_NOUNS = ("button",)  # instruction-named generic nouns that get one slot each (added for this run)
# Detector phrase per noun (MEMMOD_VOCAB, set from the manifest's perception_vocab). v1: the plain noun ("target.",
# "button."); on RoboMME "target." boxes no target and no button slot was ever filled (direct arm, train 60-79).
# v2: fixed descriptive phrases per noun, chosen on the first front frame of train 80-84 of SwingXtimes, StopCube and
# VideoRepick (never on 60-79) by GroundingDINO recall against the simulator's boxes (ai/notes/perceived_vocab.md):
# "round target." 14/15 targets, 3 extra boxes ("target." 0/15); "button on a white base." 15/15, 10 extra
# ("button." 14/15, 36 extra). The phrase depends only on the noun the instruction names, never on the scene.
PHRASES = {"v1": {}, "v2": {"target.": "round target.", "button.": "button on a white base."}}
NOUN_OF = {"round target.": "target", "button on a white base.": "button"}


def vocab_version() -> str:
    v = os.environ.get("MEMMOD_VOCAB", "v1") or "v1"
    if v not in PHRASES:
        raise SystemExit(f"MEMMOD_VOCAB={v!r}; known: {sorted(PHRASES)}")
    return v


def enabled() -> bool:
    mode = os.environ.get("MEMMOD_PERCEPTION", "")
    if mode not in ("", "hodor"):
        raise SystemExit(f"MEMMOD_PERCEPTION={mode!r}; only 'hodor' is wired")
    return mode == "hodor"


def out_dir() -> Path:
    return Path(os.environ.get("MEMMOD_PERCEPTION_DIR", "/root/mm/results_perceived/perception"))


def vocabulary(goal: str) -> tuple[list[str], list[dict]]:
    """(detector phrases in slot order, task items): open_vocabulary plus EXTRA_NOUNS the goal names, last."""
    from arbiter_kb.task_items import open_vocabulary, parse_task_items

    items = parse_task_items(goal)
    nouns = {it["noun"] for it in items}
    base, extra = open_vocabulary(items), [f"{n}." for n in EXTRA_NOUNS if n in nouns]
    if vocab_version() == "v1":
        words = base + extra
    else:  # v2: the extra slots come before the generic "cube." slots, which otherwise seed on the button and its
        k = base.index("cube.") if "cube." in base else len(base)  # base first (train 80, ai/notes/perceived_vocab.md)
        words = base[:k] + extra + base[k:]
    return [PHRASES[vocab_version()].get(w, w) for w in words], items


def config(sg, goal: str) -> tuple[dict, list[dict]]:
    """stress/perceive.open_config with the extra slots appended (they keep no area range)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from perceive import open_config

    cfg, items = open_config(sg, goal)
    classes, _ = vocabulary(goal)
    cfg["task"].update(classes=classes, num_objects=len(classes),
                       slot_by_class={i: i + 1 for i in range(len(classes))})
    cfg["perception"]["num_processors"] = len(classes)
    cfg["perception"]["late_detection_every"] = late_every()
    return cfg, items


def late_every() -> int:
    """MEMMOD_LATE_DETECT_EVERY=N: a slot not yet seeded retries GroundingDINO+SAM only every N frames (1 = every frame,
    HODOR's behaviour). Needs the late_detection_every hook in the pod's sg_pilot (stress/hodor_late_detection.patch);
    without it the key is ignored. An unseeded slot costs a detector + SAM-H pass per frame (preflight: 2.8 s/frame)."""
    return max(1, int(os.environ.get("MEMMOD_LATE_DETECT_EVERY", "1")))


def slot_names(classes: list[str]) -> list[tuple[str, str]]:
    """(record actor name, MEMI label) per slot. The names are chosen so that MEMI's classify_object_type gives the
    slot's own word: container_<s> -> container, target_<s> -> target, cube_<colour>_<s> -> "<colour> cube",
    cube_<s> -> cube, s<s>_button_cap -> button (MEMI's "pressed down" clause needs the _cap ending)."""
    out = []
    for s, c in enumerate(classes):
        words = c.rstrip(".").split()
        noun = NOUN_OF.get(c, words[-1])
        if noun == "container":
            out.append((f"container_{s}", "container"))
        elif noun == "target":
            out.append((f"target_{s}", "target"))
        elif noun == "cube":
            colour = words[0] if len(words) > 1 else None
            out.append((f"cube_{colour}_{s}", f"{colour} cube") if colour else (f"cube_{s}", "cube"))
        elif noun == "button":
            out.append((f"s{s}_button_cap", "button"))
        else:
            raise ValueError(f"no record name for detector phrase {c!r}")
    return out


def records(row: np.ndarray, box: np.ndarray, visible: np.ndarray, names: list[tuple[str, str]]) -> list[dict]:
    """Perceived slot rows -> MEMI-style visible_object_records (only the fields MEMI's text and SceneStream read).
    The centroid is the projection of the slot's 3D centroid (the mean of its mask's depth points); a slot without
    depth points is not placed and left out."""
    from arbiter_kb.sg_compat import F_U, F_V, F_X, F_Z

    out = []
    for s, (name, label) in enumerate(names):
        if not visible[s]:
            continue
        xyz, uv = row[s, F_X:F_Z + 1], row[s, F_U:F_V + 1]
        if not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(uv))):
            continue
        y, x = int(np.clip(round(float(uv[1])), 0, 255)), int(np.clip(round(float(uv[0])), 0, 255))
        out.append({"actor_name": name, "visible_centroid_yx": [y, x], "object_type": label,
                    "actor_pose": {"xyz": [float(v) for v in xyz]}, "perceived": True,
                    "bbox_norm": [float(v) for v in box[s]]})
    return out


def _frame(obs: dict) -> tuple | None:
    """(rgb uint8 [H, W, 3], depth m [H, W], K [3, 3], E world->cam [3, 4]) of the front (base) camera."""
    def arr(v):
        v = v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
        return v[0] if v.ndim and v.shape[0] == 1 else v
    try:
        cam, par = obs["sensor_data"]["base_camera"], obs["sensor_param"]["base_camera"]
        rgb = np.ascontiguousarray(arr(cam["rgb"]).astype(np.uint8))
        depth = arr(cam["depth"]).astype(np.float32).squeeze() / 1000.0  # mm -> m
        K = arr(par["intrinsic_cv"]).astype(np.float32).reshape(3, 3)
        E = arr(par["extrinsic_cv"]).astype(np.float32).reshape(3, 4)
    except Exception:
        return None
    return rgb, depth, K, E


def compact(recs: list[dict]) -> list:
    return [[r.get("object_type") or r.get("actor_name"), r.get("actor_name"), list(r.get("visible_centroid_yx") or []),
             [round(float(v), 4) for v in (r.get("actor_pose") or {}).get("xyz", [])]] for r in recs or []]


def gt_hash(rows: list[dict]) -> str:
    blob = [[(str(r.get("actor_name")), list(r.get("visible_centroid_yx") or [])) for r in row.get("gt_object_records")
             or []] for row in rows]
    return hashlib.sha256(json.dumps(blob).encode()).hexdigest()[:16]


def _write_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with gzip.open(tmp, "wt") as f:
        json.dump(obj, f)
    tmp.replace(path)


class Hodor:
    """The perception state of one episode: worker handle, robot-base filter, container re-linking, cube occlusion
    (the closed loop's arbiter_kb/sources/online.OnlineObs steps, without its FrameObs)."""

    def __init__(self, goal: str, episode: int):
        sys.path[:0] = [str(SG_PILOT), str(Path(__file__).parent)]
        import sg_pilot as sg
        from arbiter_kb.relink import Relinker
        from arbiter_kb.sources.online import Occluder

        cfg, self.items = config(sg, goal)
        self.handle = sg.make_robomme_processor(cfg)
        self.classes = list(self.handle.classes)
        self.names = slot_names(self.classes)
        self.n_bins = sum(c.startswith("container") for c in self.classes)
        self.relinker, self.occ = Relinker(self.n_bins), Occluder(self.n_bins, len(self.classes), 0.08, 0.01)
        self.episode, self.t, self.seconds, self.seeds = episode, 0, 0.0, 0

    def step(self, frame: tuple) -> list[dict]:
        from arbiter_kb.sg_compat import F_HIDDEN, F_U, F_Z
        from arbiter_kb.sources.online import not_objects
        from perceive import slot_row

        t0 = time.perf_counter()
        rgb, depth, K, E = frame
        row, box, seeds = slot_row(self.handle, rgb, depth, K, E, self.t, self.episode)
        row = not_objects(row)
        row, _ = self.relinker.step(row)
        occ = self.occ.step(row)
        seen = (row[:, F_HIDDEN] == 0) & np.isfinite(row[:, F_U:F_Z + 1]).all(1)
        visible = [bool(seen[s]) and not (occ[s] and lab.endswith("cube")) for s, (_, lab) in enumerate(self.names)]
        self.t, self.seeds, self.seconds = self.t + 1, self.seeds + seeds, self.seconds + time.perf_counter() - t0
        return records(row, box, np.asarray(visible), self.names)


def capture_class(base):
    """MEMI's Capture with perceived visible_object_records (see the module docstring)."""

    class PerceivedCapture(base):
        def __init__(self, task, env):
            super().__init__(task, env)
            self.hodor, self.pending, self.log_rows, self.cache_info = None, [], [], {}
            self.episode = None

        def record(self, obs, info, timestep, demo):
            row = super().record(obs, info, timestep, demo)
            row["gt_object_records"] = row.get("visible_object_records") or []
            frame = _frame(obs if isinstance(obs, dict) else {})
            if frame is None:
                self._note("perception: no front frame in obs")
            if self.hodor is None:  # before set_goal: keep the frame
                row["visible_object_records"] = []
                self.pending.append((row, frame))
            else:
                row["visible_object_records"] = self.hodor.step(frame) if frame is not None else []
                self._log(row)
            return row

        def _log(self, row):
            self.log_rows.append({"t": len(self.log_rows), "demo": bool(row.get("is_video_demo")),
                                  "gt": compact(row["gt_object_records"]),
                                  "per": compact(row["visible_object_records"])})

        def set_goal(self, goal: str, episode: int) -> None:
            """Build the detector from the goal, then perceive the reset rows kept so far (with the demo cache)."""
            self.episode = episode
            self.hodor = Hodor(goal, episode)
            rows = [r for r, _ in self.pending]
            key, h = out_dir() / "demo_cache" / f"{self.task}_ep{episode}.json.gz", gt_hash(rows)
            cached = None
            if key.exists():
                with gzip.open(key, "rt") as f:
                    c = json.load(f)
                if c.get("gt_hash") == h and c.get("classes") == self.hodor.classes and len(c["records"]) == len(rows) \
                        and c.get("late_detection_every", 1) == late_every():
                    cached = c["records"]
                self.cache_info = {"hit": cached is not None, "gt_hash": h, "cache_gt_hash": c.get("gt_hash")}
            agree = 0
            for i, (row, frame) in enumerate(self.pending):
                live = self.hodor.step(frame) if frame is not None else []
                if cached is not None:
                    agree += compact(live) == compact(cached[i])
                row["visible_object_records"] = cached[i] if cached is not None else live
                self._log(row)
            if cached is None:
                _write_gz(key, {"task": self.task, "episode": episode, "gt_hash": h, "classes": self.hodor.classes,
                                "late_detection_every": late_every(),
                                "records": [r["visible_object_records"] for r in rows]})
                self.cache_info = {**self.cache_info, "hit": False, "gt_hash": h, "written": True}
            else:
                self.cache_info["live_agree_rows"] = f"{agree}/{len(rows)}"
            self.pending = []

        def finish(self, arm: str) -> dict:
            if self.hodor is None:
                return {"mode": "hodor", "error": "set_goal never ran"}
            h = self.hodor
            summary = {"mode": "hodor", "classes": h.classes, "names": h.names, "task_items": h.items,
                       "extra_nouns": [n for n in EXTRA_NOUNS if f"{n}." in h.classes], "frames": h.t,
                       "perception_s": round(h.seconds, 1), "s_per_frame": round(h.seconds / max(h.t, 1), 3),
                       "seed_events": h.seeds, "late_detection_every": late_every(), "vocab": vocab_version(), "demo_cache": self.cache_info, "sg_pilot": str(SG_PILOT)}
            _write_gz(out_dir() / "log" / f"{self.task}_ep{self.episode}_{arm}.json.gz",
                      {**summary, "rows": self.log_rows})
            return summary

    return PerceivedCapture
