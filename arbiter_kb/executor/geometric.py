"""Object geometry from one depth image (numpy only; no simulator state).

The memory names an object by a pixel [y, x] on the front image (the projection of its 3D estimate). Here that
pixel only selects WHICH object: its points are cut out of the live depth image and a box is fitted to them, and
the grasp is computed from the box, never from the estimate itself.

Conventions (original RoboMME doc/env_format.md, the same in RoboMME-Plus's README): world frame, +z up, the table
top is z = 0; extrinsic E is world -> camera [R | t] (3 x 4, OpenCV); intrinsic K is 3 x 3; RPY are extrinsic XYZ
Euler angles. Numbers and their reasons are in ai/plans/robomme_plus.md section 3 (G1-G8).
"""
from __future__ import annotations

from collections import deque

import numpy as np

Z_LO = 0.004     # G1: a point lower than this is table (depth noise of a flat table is about 1 mm)
Z_HI = 0.12      # G2: a point higher than this is not a tabletop object (the gripper hovers at 0.15 between steps)
STEP_M = 0.01    # G3: neighbouring pixels belong to one surface if their 3D points are closer than this
R_XY = 0.06      # G4: no object point is farther than this from the seed (a 4 cm cube's corner is 2.8 cm away)
WIN_PX = 10      # G5: the seed is the nearest in-band pixel within this many pixels of the given pixel
FINGER = 0.025   # G6: Panda finger pad length (RoboMME's own FINGER_LENGTH): grasp this far below the top...
MAX_OPEN = 0.075  # G7: ... across a side narrower than this (the Panda opens to 0.08 m)
MIN_POINTS = 8   # G8: fewer points than this is not an object


def depth_m(depth) -> np.ndarray:
    """Depth as float metres, shape (H, W). Integer arrays are millimetres (RoboMME's int16 depth); a float array
    with values above 20 is millimetres too (no tabletop camera sees 20 m)."""
    d = np.asarray(depth)
    d = d.reshape(d.shape[0], d.shape[1]) if d.ndim == 3 else d
    if np.issubdtype(d.dtype, np.integer):
        return d.astype(np.float64) / 1000.0
    d = d.astype(np.float64)
    finite = d[np.isfinite(d)]
    return d / 1000.0 if finite.size and float(finite.max()) > 20.0 else d


def to_world(depth: np.ndarray, K: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points (H, W, 3) in the world frame, valid (H, W)) from a metric depth image."""
    h, w = depth.shape
    K, E = np.asarray(K, float).reshape(3, 3), np.asarray(E, float).reshape(3, 4)
    v, u = np.mgrid[0:h, 0:w]
    z = depth
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    cam = np.stack([x, y, z], -1)
    R, t = E[:, :3], E[:, 3]
    world = (cam - t) @ R  # R^T (p - t), row-wise
    valid = np.isfinite(z) & (z > 0)
    return world, valid


def project(xyz, K, E) -> list[float]:
    """[y, x] pixel of a world point."""
    K, E = np.asarray(K, float).reshape(3, 3), np.asarray(E, float).reshape(3, 4)
    p = E[:, :3] @ np.asarray(xyz, float) + E[:, 3]
    uv = K @ p
    return [float(uv[1] / uv[2]), float(uv[0] / uv[2])]


def _band(P, valid, z_lo, z_hi):
    return valid & (P[..., 2] > z_lo) & (P[..., 2] < z_hi)


def seed(P, valid, yx, z_lo=Z_LO, z_hi=Z_HI, win=WIN_PX) -> tuple[int, int] | None:
    """The in-band pixel nearest to yx (within win pixels), or None. In-band: above the table, below the hovering
    gripper, so an arm in front of the object does not become the object."""
    h, w = valid.shape
    y0, x0 = int(round(float(yx[0]))), int(round(float(yx[1])))
    lo_y, hi_y, lo_x, hi_x = max(0, y0 - win), min(h, y0 + win + 1), max(0, x0 - win), min(w, x0 + win + 1)
    if lo_y >= hi_y or lo_x >= hi_x:  # the window lies wholly outside the image
        return None
    ys, xs = slice(lo_y, hi_y), slice(lo_x, hi_x)
    band = _band(P[ys, xs], valid[ys, xs], z_lo, z_hi)
    if not band.any():
        return None
    vv, uu = np.nonzero(band)
    vv, uu = vv + ys.start, uu + xs.start
    k = int(np.argmin((vv - y0) ** 2 + (uu - x0) ** 2))
    return int(vv[k]), int(uu[k])


def segment(P, valid, px, z_lo=Z_LO, z_hi=Z_HI, step=STEP_M, r_xy=R_XY) -> np.ndarray:
    """Pixels connected to px through in-band neighbours whose 3D points are closer than `step`, and within r_xy (in
    x-y) of px's point. Two objects that touch with a depth step larger than `step` stay apart."""
    h, w = valid.shape
    band = _band(P, valid, z_lo, z_hi)
    mask = np.zeros((h, w), bool)
    if not band[px]:
        return mask
    origin = P[px][:2]
    mask[px] = True
    q = deque([px])
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (y + dy, x + dx)
            if not (0 <= n[0] < h and 0 <= n[1] < w) or mask[n] or not band[n]:
                continue
            if np.linalg.norm(P[n] - P[y, x]) >= step or np.linalg.norm(P[n][:2] - origin) > r_xy:
                continue
            mask[n] = True
            q.append(n)
    return mask


def fit_box(pts: np.ndarray) -> dict | None:
    """Smallest-area x-y rectangle (1 degree steps over 90 degrees) and the top height of a point set.
    center: rectangle centre (x, y); axes: its two unit side directions; widths: side lengths along them;
    top: 95th percentile height (robust to a few stray points)."""
    pts = np.asarray(pts, float)
    if len(pts) < MIN_POINTS:
        return None
    xy = pts[:, :2]
    best = None
    for deg in range(90):
        a = np.deg2rad(deg)
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        pu, pv = xy @ u, xy @ v
        area = (pu.max() - pu.min()) * (pv.max() - pv.min())
        if best is None or area < best[0]:
            best = (area, u, v, pu, pv)
    _, u, v, pu, pv = best
    cu, cv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
    return {"center": cu * u + cv * v, "axes": (u, v), "widths": (float(pu.max() - pu.min()), float(pv.max() - pv.min())),
            "top": float(np.percentile(pts[:, 2], 95)), "n": int(len(pts))}


def rpy_matrix(rpy) -> np.ndarray:
    """Rotation of extrinsic XYZ Euler angles: Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (float(a) for a in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def down_rpy(yaw: float) -> list[float]:
    """A gripper pointing straight down whose closing axis (the TCP's y axis) is (sin yaw, -cos yaw, 0)."""
    return [float(np.pi), 0.0, float(yaw)]


def grasp(box: dict, closing_now) -> dict:
    """Top-down grasp across the box side that fits the gripper, choosing (among the sides that fit) the one closest
    to the gripper's current closing direction, so the wrist turns as little as possible (RoboMME's own pickup does
    the same with the current TCP closing axis). Returns yaw, width, fits, z (G6: FINGER below the top, not below
    the middle of the object, never into the table)."""
    c = np.asarray(closing_now, float)[:2]
    c = c / (np.linalg.norm(c) or 1.0)
    sides = list(zip(box["axes"], box["widths"]))
    fitting = [s for s in sides if s[1] <= MAX_OPEN]
    pool = fitting or [min(sides, key=lambda s: s[1])]
    axis, width = max(pool, key=lambda s: abs(float(s[0] @ c)))
    axis = axis if float(axis @ c) >= 0 else -axis
    yaw = float(np.arctan2(axis[0], -axis[1]))
    top = box["top"]
    return {"yaw": yaw, "width": float(width), "fits": bool(fitting), "z": float(max(top - FINGER, 0.5 * top, 0.005))}


def locate(P, valid, yx, **band) -> dict | None:
    """The object at pixel yx: {"box", "seed_px", "pixels"} or None (no in-band pixel near yx, or too few points)."""
    px = seed(P, valid, yx, **{k: v for k, v in band.items() if k in ("z_lo", "z_hi")})
    if px is None:
        return None
    mask = segment(P, valid, px, **band)
    box = fit_box(P[mask])
    if box is None:
        return None
    return {"box": box, "seed_px": list(px), "pixels": int(mask.sum())}
