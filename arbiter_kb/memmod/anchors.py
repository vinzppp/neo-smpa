"""Identity anchored on the robot's own exact actions and on 3D position, not on track ids.

Shared by the offline state machines (scripts/sm_offline.py, scripts/sm_offline_vr.py) and the commit-once mode of
the primitive library (primitives.run(..., commit=True)). Frames are FrameObs (.t, .objects, .ee_xyz,
.gripper_width, .is_video). Design and correspondence: ai/notes/prim_commit_once.md.
"""
from __future__ import annotations

import numpy as np

GRIP_CLOSED = (0.01, 0.07)  # width band that means "closed on something"
GRIP_OPEN = 0.07
HOLD_FRAMES = 3
MERGE_M = 0.05  # sightings within this distance are one place
TABLE_DZ, TABLE_MIN_N = 0.05, 3  # a place on the table: mean z at most support + TABLE_DZ, seen at least TABLE_MIN_N
FOLLOW_M, PICK_NEAR_M = 0.03, 0.05
HAND_R, HAND_DZ = 0.10, 0.02  # the hand's column: half the Franka hand's ~0.20 m width; half a cube above the fingertips
NEAR_M = 0.05  # "at the anchor": the same scale as MERGE_M (a cube's edge and about 1 cm)
MOVE_M = 0.004  # a detection moved: above the 99th percentile of perceived jitter of truth-static cubes (VR dev, 3.9 mm)
STILL_M = 0.01  # m: still: half of the sightings within this of their median place (measured, stress/pi05_episode.py)


def eligible(xyz, ee, z_table) -> bool:
    """Candidate-object rule for a single detection (the VideoRepick follow): it is not the robot itself (inside the
    hand's column: within HAND_R of the fingertip point in xy and more than HAND_DZ above it) and, once the table
    height is known, it is on the support plane (z at most z_table + TABLE_DZ). Target places (table_clusters) keep
    the support test on each track's mean z and no hand test: see ai/notes/prim_commit_once.md sections 8 and 14."""
    xyz, ee = np.asarray(xyz, float), np.asarray(ee, float)
    if np.linalg.norm(xyz[:2] - ee[:2]) <= HAND_R and xyz[2] > ee[2] + HAND_DZ:
        return False
    return z_table is None or xyz[2] <= z_table + TABLE_DZ


def label(menu, *words):
    return next((o["label"] for o in menu if all(w in o["action"].lower() for w in words)), None)


def support_z(frames) -> float | None:
    """Card 9: table height from the robot's first grasp (ee z at the first closing on something, minus 0.02 m)."""
    f = next((f for f in frames if GRIP_CLOSED[0] < f.gripper_width < GRIP_CLOSED[1]), None)
    return None if f is None else float(f.ee_xyz[2]) - 0.02


def table_clusters(frames, cls: str | None, z_max: float | None, min_n: int = TABLE_MIN_N, merge_m: float = MERGE_M,
                   keep=None) -> list:
    """3D places of class `cls`: each track's sightings, dropped if seen fewer than `min_n` times or if its mean z is
    above `z_max`, merged with any earlier place within `merge_m` (track ids are not identity). [(mean xy, mean uv
    (col, row) or None)], in order of first creation. cls None: tracks of every semantics (a track is an id and a
    semantics); keep(xyz array of a track) -> bool: replaces the z test (flat_places)."""
    seen: dict[tuple, list] = {}
    for f in frames:
        for oid, o in f.objects.items():
            if (cls is None or o.cls == cls) and o.visible and o.xyz is not None:
                seen.setdefault((oid, o.cls), []).append((np.asarray(o.xyz, float), o.uv))
    clusters = []  # [xy_sum, n, uv_list]
    for v in seen.values():
        xyz = np.array([s[0] for s in v])
        if len(v) < min_n or (not keep(xyz) if keep is not None else float(xyz[:, 2].mean()) > z_max):
            continue
        mean = xyz[:, :2].mean(axis=0)
        uvs = [s[1] for s in v if s[1] is not None]
        for c in clusters:
            if np.linalg.norm(c[0] / c[1] - mean) <= merge_m:
                c[0] += xyz[:, :2].sum(axis=0); c[1] += len(v); c[2] += uvs
                break
        else:
            clusters.append([xyz[:, :2].sum(axis=0), len(v), uvs])
    return [(c[0] / c[1], np.mean(c[2], axis=0) if c[2] else None) for c in clusters]


# The semantics rule ("flat" places, modes prim1f / primc; ai/plans/stage_monitor.md section 4.1): a track of any
# semantics that is static and flat on the support plane is a target place, whatever the detector called it.
FLAT_SD_M = 0.01  # static: xy standard deviation (the larger axis) at most this; about 2.5 x the 99th percentile of
#                   the perceived jitter of truth-static cubes (3.9 mm, VR dev) [judgement]
FLAT_DZ = 0.016  # flat: mean z at most this above the support plane. No physical derivation: on the dev set static
#                  targets sit 0.0085-0.0133 m above it, buttons 0.0194-0.0239 m, cubes 0.028-0.034 m


def flat_places(frames, z_table: float, cls: str = "target") -> list:
    """K4 places: table_clusters of `cls` (rule a) plus, for cls "target", the table_clusters of the tracks of every
    semantics seen at least TABLE_MIN_N times with xy standard deviation at most FLAT_SD_M and mean z at most
    z_table + FLAT_DZ (rule b), each unless within MERGE_M of a rule-a place. Same format as table_clusters, rule b
    after rule a. Checks only that a place is flat and still; anything flat and still passes (a lying object, a
    button perceived low)."""
    out = table_clusters(frames, cls, z_table + TABLE_DZ)
    if cls != "target":
        return out
    flat = table_clusters(frames, None, None, keep=lambda xyz: float(xyz[:, :2].std(axis=0).max()) <= FLAT_SD_M
                          and float(xyz[:, 2].mean()) - z_table <= FLAT_DZ)
    return out + [p for p in flat if all(np.linalg.norm(p[0] - q[0]) > MERGE_M for q in out)]


def px(uv):
    """uv (col, row) -> pixel [y, x] in whole numbers, or None."""
    return None if uv is None else [int(round(float(uv[1]))), int(round(float(uv[0])))]


def extremes(clusters) -> dict | None:
    """{'right': (xy, pixel) of the place with the smallest y, 'left': the largest}, over table_clusters; None if
    fewer than 2 places."""
    if len(clusters) < 2:
        return None
    pts = sorted(clusters, key=lambda p: p[0][1])
    return {"right": (pts[0][0], px(pts[0][1])), "left": (pts[-1][0], px(pts[-1][1]))}


def fit_camera(pairs) -> np.ndarray:
    """DLT: 3x4 matrix P with uv ~ P [xyz, 1], least squares over perceived pairs (no truth)."""
    a = []
    for X, (u, v) in pairs:
        Xh = [*X, 1.0]
        a.append([*Xh, 0, 0, 0, 0, *(-u * np.array(Xh))])
        a.append([0, 0, 0, 0, *Xh, *(-v * np.array(Xh))])
    # full_matrices=False: the same last row, without the (2n x 2n) left matrix (2 GB and 7 s at 8000 pairs)
    return np.linalg.svd(np.asarray(a, float), full_matrices=False)[2][-1].reshape(3, 4)


def project(P: np.ndarray, X) -> np.ndarray:
    h = P @ np.array([*X, 1.0])
    return h[:2] / h[2]


class RepickMachine:
    """pick -> put -> (pick | press) on exact gripper state; identity anchored at releases, followed by detections."""

    def __init__(self, n: int, follow: bool = True, project: bool = False, support: bool = False,
                 eligible: bool = False, geometry: bool = False):
        self.n, self.follow, self.project, self.support, self.z_table = n, follow, project, support, None
        self.eligible = eligible  # follow only detections that pass `eligible` (prim1)
        # geometry (mode rcig): (a) follow detections of any class: the anchored cube is recognised by where it is
        # (eligible, FOLLOW_M from the estimate, frame to frame), not by the detector's name for it; (b) keep `stale`
        self.geometry = geometry
        # moving: whether the anchor's latest sighting moved from the one before (None: no sighting since the release,
        # so the release point vs the detection's centre is not counted as a move); stale: frame of the anchor's last
        # sighting if it was moving then and the anchor has not been seen since
        self.moving, self.stale = None, None
        self.pairs = []  # card 3: perceived (xyz, uv) pairs for the camera fit
        self.state, self.cycles, self.run, self.log = "watch", 0, 0, []
        self.closed, self.est, self.last_det = False, None, None  # est: xy of the cube we must pick
        self.last_seen, self.lost, self.prev = None, None, []  # lost: frame from which the anchor's identity is unsure

    def step(self, f) -> None:
        w, ee = float(f.gripper_width), np.asarray(f.ee_xyz, float)[:2]
        closed = GRIP_CLOSED[0] < w < GRIP_CLOSED[1]
        if closed and self.z_table is None:
            self.z_table = float(f.ee_xyz[2]) - 0.02  # card 9: support plane from the first grasp (demo or exec)
        cubes = [o for o in f.objects.values() if (self.geometry or o.cls == "cube") and o.visible
                 and o.xyz is not None and o.uv is not None]
        if self.eligible:
            cubes = [o for o in cubes if eligible(o.xyz, f.ee_xyz, self.z_table)]
        dets = [(np.asarray(o.xyz, float)[:2], o.uv) for o in cubes]
        if self.support and self.z_table is not None:
            dets = [d for d, o in zip(dets, cubes)
                    if float(o.xyz[2]) <= self.z_table + TABLE_DZ or (closed and np.linalg.norm(d[0] - ee) <= 0.05)]
        if self.project:
            self.pairs += [(np.asarray(o.xyz, float), np.asarray(o.uv, float)) for o in f.objects.values()
                           if o.visible and o.xyz is not None and o.uv is not None]
        if self.closed and w > GRIP_OPEN:  # a release: the held cube is where the hand is (exact)
            self.est, self.lost, self.moving = ee.copy(), None, None
        self.closed = closed if (closed or w > GRIP_OPEN) else self.closed
        if self.est is not None and not self.closed and dets:
            d = min(dets, key=lambda x: np.linalg.norm(x[0] - self.est))
            if np.linalg.norm(d[0] - self.est) <= FOLLOW_M:
                self.moving = self.moving is not None and bool(np.linalg.norm(d[0] - self.est) > MOVE_M)
                if self.follow:
                    self.est = d[0].copy()
            if np.linalg.norm(d[0] - self.est) <= PICK_NEAR_M:
                self.last_det = (int(f.t), d[1], True)
            elif self.last_det is None or not self.last_det[2]:
                self.last_det = (int(f.t), d[1], False)
        if self.est is not None and not self.closed:  # lost track: another detection moves at the anchor, unseen itself
            if any(np.linalg.norm(d[0] - self.est) <= FOLLOW_M for d in dets):
                self.last_seen = int(f.t)
            moved = any(np.linalg.norm(d[0] - self.est) <= NEAR_M and self.prev
                        and min(np.linalg.norm(d[0] - p) for p in self.prev) > MOVE_M for d in dets)
            if moved and self.last_seen != int(f.t) and self.lost is None:
                self.lost = int(f.t)
            # stale (geometry): the anchor was moving at its last sighting and has not been seen since, so where it
            # is now is not known; a cube last seen still is still there (it cannot move on its own)
            self.stale = self.last_seen if (self.geometry and self.moving and self.last_seen is not None
                                            and self.last_seen != int(f.t)) else None
        self.prev = [d[0] for d in dets]
        if f.is_video:
            return
        if self.state == "watch":
            self.state = "pick"
        ok = (self.state == "pick" and closed) or (self.state == "put" and w > GRIP_OPEN)
        self.run = self.run + 1 if ok else 0
        if self.run < HOLD_FRAMES:
            return
        prev = self.state
        if prev == "pick":
            self.state = "put"
        else:
            self.cycles += 1
            self.state = "press" if self.cycles >= self.n else "pick"
        self.log.append((int(f.t), prev, self.state, self.cycles))
        self.run = 0

    def pick_point(self):
        """(pixel [y, x] to pick the anchored cube at, unsure): the estimate projected through the fitted camera
        (card 3), else the most recent detection near it; unsure if no detection near the estimate was seen."""
        if self.project and self.est is not None and len(self.pairs) >= 6:
            z = float(np.mean([p[0][2] for p in self.pairs[-200:]]))
            uv = project(fit_camera(self.pairs), np.array([*self.est, z]))
            return px(uv), False
        if self.last_det is None:
            return None, True
        return px(self.last_det[1]), not self.last_det[2]

    def choice(self, menu):
        st = "pick" if self.state == "watch" else self.state
        if st == "pick":
            return (label(menu, "pick"), *self.pick_point())
        return label(menu, "put" if st == "put" else "press"), None, False
