"""Memory module for a RoboMME controller.

Tasks covered: RouteStick, SwingXtimes, VideoUnmaskSwap, StopCube and VideoRepick.

The controller never sees earlier steps again, so this module keeps:
  * every frame, in compact form (demonstration frames and execution frames separately);
  * the last pixel and world position of every tracked object;
  * a record of every command (label, kind, point, result, and the frames recorded while it ran).

text() turns this into a short, task-specific summary that ends with a recommended next command
and, when the command needs one, its point as [row, col].

Conventions used here:
  * The controller's point is [row, col]; uv from the tracker is (col, row).
  * World +y is the robot's left. The front camera faces the robot, so image right is world +y.
  * Rotation sense is judged from above (z up); counterclockwise is positive.
"""
import re
import math
import copy
import dataclasses

import numpy as np

try:
    from arbiter_kb.common_observation import CORE_CLASSES as _CORE
    _CORE = set(_CORE)
except Exception:  # pragma: no cover
    _CORE = {"container", "cube", "target"}
try:
    from arbiter_kb.systems.arbiter_kb import ArbiterKBSystem as _KBSys
except Exception:  # pragma: no cover
    _KBSys = None


_WORDNUM = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
        "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_BAD = ("error", "fail", "invalid", "exception", "not executed", "unknown choice", "unparse")
_COLORS = ("red", "green", "blue", "yellow", "purple", "orange", "pink", "white", "black",
           "cyan", "brown", "gray", "grey", "magenta")


def _arr(x, n):
    """Return x as a finite float vector of length >= n, or None."""
    if x is None:
        return None
    try:
        a = np.asarray(x, dtype=float).reshape(-1)
        if a.size < n or not np.all(np.isfinite(a[:n])):
            return None
        return a.copy()
    except Exception:
        return None


def _pt(uv):
    """Convert a tracker uv (col, row) to the controller's [row, col]."""
    try:
        r = int(round(float(uv[1])))
        c = int(round(float(uv[0])))
        return [min(255, max(0, r)), min(255, max(0, c))]
    except Exception:
        return None


class _F:
    """Compact copy of one frame."""
    __slots__ = ("t", "ee", "gw", "video", "objs")


class OpusMemory:
    def __init__(self, params, task: str):
        self.params = params
        self.task = str(task or "")
        try:
            self._reset_state(None)
        except Exception:
            pass

    # ------------------------------------------------------------------ state
    def _reset_state(self, meta):
        self.meta = meta
        self.goal = str(getattr(meta, "task_goal", "") or "") if meta is not None else ""
        self.demo = []
        self.exec = []
        self.last = {}       # oid -> {"cls", "xyz", "uv", "t"}: last time the object was visible
        self.vis_now = {}    # oid -> visible in the most recent frame
        self.cls_of = {}
        self.attrs = {}
        self.menu = []
        self.recs = []
        self.segment = ""
        self.t_now = None
        self.ee_now = None
        self.gw_now = None
        self.kb_sys = None
        self.kb_err = 0
        self._cache = {}
        if meta is not None:
            try:
                for item in (getattr(meta, "objects", None) or []):
                    try:
                        oid, cls, at = item[0], item[1], (item[2] if len(item) > 2 else {})
                        self.cls_of[str(oid)] = str(cls)
                        self.attrs[str(oid)] = dict(at or {})
                    except Exception:
                        continue
            except Exception:
                pass

    def reset(self, meta) -> None:
        try:
            self._reset_state(meta)
        except Exception:
            try:
                self._reset_state(None)
            except Exception:
                pass
        # The belief scene graph is only used where hidden objects matter.
        if self.task in ("VideoUnmaskSwap", "VideoRepick") and _KBSys is not None and meta is not None:
            try:
                sysm = _KBSys(self.params)
                try:
                    m2 = dataclasses.replace(
                        meta, objects=[o for o in (meta.objects or []) if o[1] in _CORE])
                except Exception:
                    m2 = copy.copy(meta)
                    m2.objects = [o for o in (meta.objects or []) if o[1] in _CORE]
                sysm.reset(m2, counter=None)
                self.kb_sys = sysm
            except Exception:
                self.kb_sys = None

    def _conv(self, fr):
        f = _F()
        f.t = int(getattr(fr, "t", 0) or 0)
        f.ee = _arr(getattr(fr, "ee_xyz", None), 3)
        try:
            gw = float(getattr(fr, "gripper_width", None))
            f.gw = gw if math.isfinite(gw) else None
        except Exception:
            f.gw = None
        f.video = bool(getattr(fr, "is_video", False))
        objs = {}
        try:
            items = (getattr(fr, "objects", None) or {}).items()
        except Exception:
            items = []
        for oid, o in items:
            try:
                cls = str(getattr(o, "cls", "") or "")
                xyz = _arr(getattr(o, "xyz", None), 3)
                uv = _arr(getattr(o, "uv", None), 2)
                vis = bool(getattr(o, "visible", False)) and (xyz is not None or uv is not None)
                objs[str(oid)] = (cls, vis, xyz, uv)
            except Exception:
                continue
        f.objs = objs
        return f

    def feed(self, frames) -> None:
        try:
            frames = list(frames or [])
        except Exception:
            return
        for fr in frames:
            try:
                f = self._conv(fr)
            except Exception:
                continue
            try:
                if f.video:
                    self.demo.append(f)
                else:
                    self.exec.append(f)
                    if self.recs and self.recs[-1].get("open"):
                        self.recs[-1]["frames"].append(f)
                    self.t_now = f.t
                    if f.ee is not None:
                        self.ee_now = f.ee
                    self.gw_now = f.gw
                for oid in list(self.vis_now.keys()):
                    if oid not in f.objs:
                        self.vis_now[oid] = False
                for oid, (cls, vis, xyz, uv) in f.objs.items():
                    if cls and oid not in self.cls_of:
                        self.cls_of[oid] = cls
                    self.vis_now[oid] = vis
                    if vis:
                        d = self.last.get(oid)
                        if d is None:
                            d = {"cls": cls, "xyz": None, "uv": None, "t": f.t}
                            self.last[oid] = d
                        if xyz is not None:
                            d["xyz"] = xyz
                        if uv is not None:
                            d["uv"] = uv
                        d["t"] = f.t
                        d["cls"] = cls or d["cls"]
            except Exception:
                pass
            if self.kb_sys is not None:
                try:
                    filt = {k: v for k, v in (fr.objects or {}).items()
                            if getattr(v, "cls", None) in _CORE}
                    try:
                        fr2 = dataclasses.replace(fr, objects=filt)
                    except Exception:
                        fr2 = copy.copy(fr)
                        fr2.objects = filt
                    self.kb_sys.step(fr2)
                except Exception:
                    self.kb_err += 1
                    if self.kb_err > 20:
                        self.kb_sys = None
        self._cache = {}

    def set_menu(self, menu) -> None:
        try:
            self.menu = [dict(m) for m in (menu or []) if isinstance(m, dict)]
        except Exception:
            self.menu = []

    def note_segment(self, segment: str) -> None:
        try:
            self.segment = str(segment or "")
        except Exception:
            self.segment = ""

    @staticmethod
    def _norm_label(s):
        try:
            return re.sub(r"[^a-z0-9]", "", str(s).lower())
        except Exception:
            return ""

    def chose(self, command, menu) -> None:
        try:
            for r in self.recs:
                r["open"] = False
            menu = menu or self.menu or []
            rec = {"label": None, "action": "", "kind": None, "point": None, "ok": False,
                   "result": "", "frames": [], "open": True, "t_before": self.t_now,
                   "ee_before": self.ee_now}
            if isinstance(command, dict):
                lab = self._norm_label(command.get("choice", ""))
                rec["label"] = lab
                for it in menu:
                    if self._norm_label(it.get("label", "")) == lab:
                        rec["action"] = str(it.get("action", ""))
                        break
                rec["kind"] = self._kind(rec["action"])
                p = command.get("point")
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    try:
                        rec["point"] = [float(p[0]), float(p[1])]
                    except Exception:
                        rec["point"] = None
                rec["ok"] = rec["kind"] is not None
            self.recs.append(rec)
        except Exception:
            pass

    def executed(self, result: str, status: str) -> None:
        try:
            if not self.recs:
                return
            r = self.recs[-1]
            r["result"] = str(result or "")
            r["status"] = str(status or "")
            txt = (r["result"] + " " + r["status"]).lower()
            if any(b in txt for b in _BAD):
                r["ok"] = False
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers
    def _kind(self, action):
        a = (action or "").lower()
        if self.task == "RouteStick":
            if "left" in a or "right" in a:
                d = 1 if "left" in a else -1
                r = 1 if ("counter" in a or "anti" in a) else -1
                return ("route", d, r)
            return None
        if "prepare" in a:
            return "prepare"
        if "static" in a or "remain" in a or "wait" in a:
            return "wait"
        if "press" in a or "finish" in a:
            return "press"
        if "pick" in a:
            return "pick"
        if "put" in a or "place" in a:
            return "put"
        if "move" in a and ("target" in a or "top" in a):
            return "move"
        return None

    def _label(self, kind, default):
        for it in self.menu:
            try:
                if self._kind(it.get("action", "")) == kind:
                    return str(it.get("label", default))
            except Exception:
                continue
        return default

    def _ids(self, pred):
        out = []
        for oid, c in self.cls_of.items():
            try:
                if pred(c or ""):
                    out.append(oid)
            except Exception:
                continue
        return sorted(out)

    def _color_of(self, oid):
        c = str(self.attrs.get(oid, {}).get("color", "") or "").lower()
        if c:
            return c
        for col in _COLORS:
            if col in oid.lower():
                return col
        return ""

    def _find_cube(self, color):
        cubes = self._ids(lambda c: c == "cube")
        if color:
            for oid in cubes:
                if self._color_of(oid) == color:
                    return oid
            for oid in cubes:
                if color in oid.lower():
                    return oid
        return None

    def _num(self, default=1):
        g = self.goal.lower()
        m = re.search(r"(\d+)\s*times", g)
        if m:
            return max(1, int(m.group(1)))
        m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+times?\b", g)
        if m:
            return _WORDNUM[m.group(1)]
        if "twice" in g:
            return 2
        if "thrice" in g:
            return 3
        if "once" in g or "again" in g:
            return 1
        return default

    def _ordinal(self, default=1):
        g = self.goal.lower()
        m = re.search(r"for the (\w+) time", g)
        if m:
            w = m.group(1)
            if w in _ORD:
                return _ORD[w]
            m2 = re.match(r"(\d+)", w)
            if m2:
                return max(1, int(m2.group(1)))
        m = re.search(r"(\d+)(?:st|nd|rd|th)\s+time", g)
        if m:
            return max(1, int(m.group(1)))
        return default

    def _okrecs(self):
        return [r for r in self.recs if r.get("ok")]

    def _history(self, n=6):
        lines = []
        recs = self.recs[-n:]
        k0 = len(self.recs) - len(recs)
        for i, r in enumerate(recs):
            p = r.get("point")
            ps = (" @[%d,%d]" % (int(p[0]), int(p[1]))) if p else ""
            res = (r.get("result") or "?")[:40]
            lines.append("  #%d %s (%s)%s -> %s" % (k0 + i + 1, r.get("label"),
                                                   (r.get("action") or "?")[:45], ps, res))
        return lines

    def _cur(self, oid):
        d = self.last.get(oid)
        if d is None:
            return None, None, False
        return d.get("xyz"), d.get("uv"), bool(self.vis_now.get(oid, False))

    def _fmt_obj(self, oid):
        xyz, uv, vis = self._cur(oid)
        p = _pt(uv) if uv is not None else None
        s = "%s: point %s" % (oid, p if p else "unknown")
        if not vis:
            s += " (not visible now; last seen)"
        return s

    # ------------------------------------------------------------------ text
    def text(self) -> str:
        try:
            if self.task == "RouteStick":
                body = self._route_text()
            elif self.task == "SwingXtimes":
                body = self._swing_text()
            elif self.task == "VideoUnmaskSwap":
                body = self._unmask_text()
            elif self.task == "StopCube":
                body = self._stop_text()
            elif self.task == "VideoRepick":
                body = self._repick_text()
            else:
                body = ["Task: %s" % self.task]
        except Exception as e:  # never raise
            body = ["Task %s (memory analysis error: %s)" % (self.task, type(e).__name__)]
        try:
            lines = ["MEMORY [%s] decisions so far: %d" % (self.task, len(self.recs))]
            lines += body
            if self.recs:
                lines.append("Recent commands:")
                lines += self._history(6)
            return "\n".join(lines[:60])
        except Exception:
            return "MEMORY unavailable"

    # ------------------------------------------------------------------ RouteStick
    @staticmethod
    def _path_dir_rot(pts, A=None, B=None):
        """Return (direction, rotation, signed sweep) of an xy path.

        direction: +1 if the path ends at larger y (robot's left), -1 otherwise.
        rotation:  +1 counterclockwise seen from above, -1 clockwise, 0 if unclear.
        """
        pts = np.asarray(pts, dtype=float)
        if pts.shape[0] < 2:
            return None
        A = pts[0] if A is None else np.asarray(A, dtype=float)
        B = pts[-1] if B is None else np.asarray(B, dtype=float)
        dy = B[1] - A[1]
        d = 1 if dy > 0 else -1
        if abs(dy) < 0.01:
            d = 0
        M = (A + B) / 2.0
        r = pts[:-1] - M
        dp = np.diff(pts, axis=0)
        s = float(np.sum(r[:, 0] * dp[:, 1] - r[:, 1] * dp[:, 0]))
        rot = 1 if s > 0 else -1
        if abs(s) < 1e-6:
            rot = 0
        return d, rot, s

    def _route_plan(self):
        if "route" in self._cache:
            return self._cache["route"]
        moves = []
        try:
            fr = [f for f in self.demo if f.ee is not None]
            pts = np.array([f.ee[:2] for f in fr]) if fr else np.zeros((0, 2))
            if pts.shape[0] >= 3:
                # Mean xy of every target-like object seen in the demonstration.
                acc = {}
                for f in self.demo:
                    for oid, (cls, vis, xyz, uv) in f.objs.items():
                        if vis and xyz is not None and ("target" in cls.lower() or "waypoint" in cls.lower()):
                            acc.setdefault(oid, []).append(xyz[:2])
                T = np.array([np.mean(v, axis=0) for v in acc.values()]) if acc else np.zeros((0, 2))
                if T.shape[0] >= 2:
                    # Segment the demonstration by visits to targets.
                    dd = np.linalg.norm(T[:, None, :] - T[None, :, :], axis=2)
                    dd[dd == 0] = 1e9
                    thr = max(0.015, min(0.05, 0.3 * float(np.min(dd))))
                    runs = []
                    for k in range(pts.shape[0]):
                        dist = np.linalg.norm(T - pts[k], axis=1)
                        i = int(np.argmin(dist))
                        if dist[i] >= thr:
                            continue
                        if runs and runs[-1][0] == i:
                            runs[-1][2] = k
                        else:
                            runs.append([i, k, k])
                    if runs and runs[0][1] > 0:
                        seg = pts[:runs[0][1] + 1]
                        res = self._path_dir_rot(seg, pts[0], T[runs[0][0]])
                        if res and abs(T[runs[0][0]][1] - pts[0][1]) > 0.03 and res[0] != 0:
                            moves.append((res[0], res[1]))
                    for a, b in zip(runs, runs[1:]):
                        seg = pts[a[2]:b[1] + 1]
                        res = self._path_dir_rot(seg, T[a[0]], T[b[0]])
                        if res and res[0] != 0:
                            moves.append((res[0], res[1]))
                if not moves:
                    # Fallback: segment the demonstration by pauses of the gripper.
                    sp = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                    if sp.size:
                        vthr = max(1e-4, 0.15 * float(np.percentile(sp, 95)))
                        mov = sp > vthr
                        segs = []
                        k = 0
                        n = len(mov)
                        while k < n:
                            if mov[k]:
                                j = k
                                while j < n and mov[j]:
                                    j += 1
                                if segs and k - segs[-1][1] <= 3:
                                    segs[-1][1] = j
                                else:
                                    segs.append([k, j])
                                k = j
                            else:
                                k += 1
                        for a, b in segs:
                            seg = pts[a:b + 1]
                            if seg.shape[0] >= 2 and abs(seg[-1][1] - seg[0][1]) > 0.02:
                                res = self._path_dir_rot(seg)
                                if res and res[0] != 0:
                                    moves.append((res[0], res[1]))
        except Exception:
            moves = moves or []
        self._cache["route"] = moves
        return moves

    def _route_text(self):
        L = []
        plan = self._route_plan()
        # Calibrate the sign conventions against what executed commands actually did.
        same_d = flip_d = same_r = flip_r = 0
        done = []
        for r in self._okrecs():
            k = r.get("kind")
            if not (isinstance(k, tuple) and k[0] == "route"):
                continue
            obs = None
            try:
                pts = [f.ee[:2] for f in r["frames"] if f.ee is not None]
                if r.get("ee_before") is not None:
                    pts = [r["ee_before"][:2]] + pts
                if len(pts) >= 3:
                    obs = self._path_dir_rot(np.array(pts))
            except Exception:
                obs = None
            if obs:
                if obs[0] != 0:
                    if obs[0] == k[1]:
                        same_d += 1
                    else:
                        flip_d += 1
                if obs[1] != 0:
                    if obs[1] == k[2]:
                        same_r += 1
                    else:
                        flip_r += 1
            done.append((r.get("label"), k, obs))
        fd = -1 if flip_d > same_d else 1
        fr = -1 if flip_r > same_r else 1
        items = []
        for it in self.menu:
            k = self._kind(it.get("action", ""))
            if isinstance(k, tuple):
                items.append((str(it.get("label")), k))
        if not items:
            items = [("a", ("route", 1, -1)), ("b", ("route", -1, -1)),
                     ("c", ("route", 1, 1)), ("d", ("route", -1, 1))]

        def lab_for(d, rot):
            nd, nr = d * fd, rot * fr
            for lab, k in items:
                if k[1] == nd and k[2] == nr:
                    return lab
            for lab, k in items:
                if k[1] == nd:
                    return lab
            return "?"

        def name(d, rot):
            return "%s, %s" % ("LEFT" if d > 0 else "RIGHT",
                               "counterclockwise" if rot > 0 else ("clockwise" if rot < 0 else "rotation?"))

        if not plan:
            L.append("Demo route: could not be extracted from the video; follow the video description.")
        else:
            L.append("Demo route (%d moves, left = robot's left):" % len(plan))
            for i, (d, rot) in enumerate(plan):
                mark = "done" if i < len(done) else ("NEXT" if i == len(done) else "")
                L.append("  %d. %s -> option %s %s" % (i + 1, name(d, rot), lab_for(d, rot), mark))
        if fd < 0 or fr < 0:
            L.append("(option meaning calibrated from executed moves: dir flip=%s rot flip=%s)" % (fd < 0, fr < 0))
        for i, (lab, k, obs) in enumerate(done):
            if i < len(plan) and obs and (obs[0] * fd, obs[1] * fr) != (plan[i][0] * fd, plan[i][1] * fr):
                if obs[0] != plan[i][0] or (obs[1] != 0 and obs[1] != plan[i][1]):
                    L.append("  warning: executed move %d looked like %s (planned %s)" %
                             (i + 1, name(obs[0], obs[1]), name(*plan[i])))
        n = len(done)
        if plan:
            if n < len(plan):
                d, rot = plan[n]
                L.append("NEXT: move %d of %d = %s -> choose '%s', point null" %
                         (n + 1, len(plan), name(d, rot), lab_for(d, rot)))
            else:
                L.append("All %d demo moves done; the route is complete." % len(plan))
        return L

    # ------------------------------------------------------------------ SwingXtimes
    def _targets_lr(self):
        """Return (right, left) target ids; right = robot's right = world -y."""
        tg = self._ids(lambda c: c.lower() == "target")
        if len(tg) < 2:
            tg = self._ids(lambda c: "target" in c.lower())
        side = {}
        for oid in tg:
            s = str(self.attrs.get(oid, {}).get("side", "") or "").lower() + oid.lower()
            if "right" in s:
                side["R"] = oid
            elif "left" in s:
                side["L"] = oid
        if "R" in side and "L" in side:
            return side["R"], side["L"], tg
        info = []
        for oid in tg:
            xyz, uv, _ = self._cur(oid)
            if xyz is not None:
                info.append((float(xyz[1]), oid))
            elif uv is not None:
                info.append((float(uv[0]) / 1000.0, oid))  # image right = world +y
        info.sort()
        if len(info) >= 2:
            return info[0][1], info[-1][1], tg
        return None, None, tg

    def _held_after(self, rec, obj=None):
        fr = rec.get("frames") or []
        if not fr:
            return True
        if obj is not None:
            zs = [f.objs[obj][2][2] for f in fr if obj in f.objs and f.objs[obj][2] is not None]
            if len(zs) >= 2 and zs[-1] - min(zs) > 0.02:
                return True
        gw = fr[-1].gw
        if gw is None:
            return True
        return 0.004 < gw < 0.075

    def _swing_text(self):
        L = []
        N = self._num(1)
        m = re.search(r"pick up the (\w+) cube", self.goal.lower())
        color = m.group(1) if m else ""
        cube = self._find_cube(color) or (self._ids(lambda c: c == "cube") or [None])[0]
        R, Lt, tg = self._targets_lr()
        L.append("Goal: %s cube, swings right->left x%d, then put down + press button." % (color or "?", N))
        if cube:
            L.append("Cube " + self._fmt_obj(cube))
        if R and Lt:
            L.append("RIGHT-side target (robot's right) " + self._fmt_obj(R))
            L.append("LEFT-side target (robot's left)  " + self._fmt_obj(Lt))
        else:
            for oid in tg:
                L.append("target " + self._fmt_obj(oid))
        holding = False
        picked = False
        put_after = False
        pressed = False
        visits = []
        for r in self._okrecs():
            k = r.get("kind")
            if k == "pick":
                if self._held_after(r, cube):
                    holding = True
                    picked = True
                else:
                    L.append("  note: a pick seemed to fail (gripper not holding).")
            elif k == "move" and R and Lt:
                side = None
                fr = r.get("frames") or []
                ee = None
                for f in reversed(fr):
                    if f.ee is not None:
                        ee = f.ee
                        break
                pr, pl = self._cur(R)[0], self._cur(Lt)[0]
                if ee is not None and pr is not None and pl is not None:
                    side = "R" if np.linalg.norm(ee[:2] - pr[:2]) < np.linalg.norm(ee[:2] - pl[:2]) else "L"
                elif r.get("point"):
                    ur, ul = self._cur(R)[1], self._cur(Lt)[1]
                    if ur is not None and ul is not None:
                        p = np.array([r["point"][1], r["point"][0]])
                        side = "R" if np.linalg.norm(p - ur[:2]) < np.linalg.norm(p - ul[:2]) else "L"
                if side:
                    visits.append(side)
            elif k == "put":
                holding = False
                if picked:
                    put_after = True
            elif k == "press":
                pressed = True
        pairs = 0
        expect = "R"
        for v in visits:
            if v == expect:
                if v == "L":
                    pairs += 1
                expect = "L" if v == "R" else "R"
        L.append("Visits so far: %s; completed right->left swings: %d of %d" %
                 ("".join(visits) or "none", pairs, N))
        lab_pick = self._label("pick", "a")
        lab_move = self._label("move", "b")
        lab_put = self._label("put", "c")
        lab_press = self._label("press", "d")
        if pressed:
            L.append("Button already pressed: task should be finished.")
        elif not picked or (not holding and not put_after):
            p = _pt(self._cur(cube)[1]) if cube else None
            L.append("NEXT: pick up the cube -> choose '%s', point %s" % (lab_pick, p))
        elif holding and pairs < N:
            tid = R if expect == "R" else Lt
            p = _pt(self._cur(tid)[1]) if tid else None
            L.append("NEXT: swing %d/%d, move to %s target -> choose '%s', point %s" %
                     (pairs + 1, N, "RIGHT" if expect == "R" else "LEFT", lab_move, p))
        elif holding:
            L.append("NEXT: all swings done -> put the cube on the table: choose '%s', point null" % lab_put)
        else:
            L.append("NEXT: press the button -> choose '%s', point null" % lab_press)
        return L

    # ------------------------------------------------------------------ VideoUnmaskSwap
    def _own_inside(self):
        """Own tracking: when a cube disappears, it is under the nearest container."""
        if "own_inside" in self._cache:
            return self._cache["own_inside"]
        assign = {}
        lastpos = {}
        prev = {}
        conpos = {}
        for f in self.demo:
            for oid, (cls, vis, xyz, uv) in f.objs.items():
                if cls == "container" and vis and xyz is not None:
                    conpos[oid] = xyz
            for oid, (cls, vis, xyz, uv) in f.objs.items():
                if cls != "cube":
                    continue
                if vis and xyz is not None:
                    lastpos[oid] = xyz
                    prev[oid] = True
                    assign.pop(oid, None)
            for oid in list(prev.keys()):
                o = f.objs.get(oid)
                vis = bool(o and o[1])
                if prev.get(oid) and not vis:
                    best, bd = None, 1e9
                    for cid, cp in conpos.items():
                        d = float(np.linalg.norm(cp[:2] - lastpos[oid][:2]))
                        if d < bd:
                            best, bd = cid, d
                    if best is not None and bd < 0.12:
                        assign[oid] = best
                    prev[oid] = False
        self._cache["own_inside"] = assign
        return assign

    def _kb_inside(self, cube):
        if self.kb_sys is None or cube is None:
            return None, 0.0, {}
        try:
            dist = self.kb_sys.believe_inside(cube)
            if dist is None:
                return None, 0.0, {}
            c, p = dist.argmax()
            return c, float(p), dict(getattr(dist, "probs", {}) or {})
        except Exception:
            return None, 0.0, {}

    def _unmask_text(self):
        L = []
        cols = re.findall(r"hiding the (\w+) cube", self.goal.lower())
        cubes = [(c, self._find_cube(c)) for c in cols]
        cons = self._ids(lambda c: c == "container")
        own = self._own_inside()
        L.append("Containers now:")
        for cid in cons:
            L.append("  " + self._fmt_obj(cid))
        # Progress from executed picks.
        picked_cons = []
        holding = False
        j = 0
        excluded = {}
        for r in self._okrecs():
            k = r.get("kind")
            if k == "pick":
                fr = r.get("frames") or []
                pc = None
                best = 0.03
                for cid in cons:
                    zs = [f.objs[cid][2][2] for f in fr if cid in f.objs and f.objs[cid][2] is not None]
                    if len(zs) >= 2 and max(zs) - zs[0] > best:
                        pc, best = cid, max(zs) - zs[0]
                if pc is None and r.get("point"):
                    p = np.array([r["point"][1], r["point"][0]])
                    bd = 1e9
                    for cid in cons:
                        uv = self._cur(cid)[1]
                        if uv is not None and np.linalg.norm(uv[:2] - p) < bd:
                            pc, bd = cid, float(np.linalg.norm(uv[:2] - p))
                picked_cons.append(pc)
                holding = True
                if j < len(cubes):
                    want = cubes[j][1]
                    vis_c = set()
                    if fr:
                        vis_c = {o for o, v in fr[-1].objs.items() if v[0] == "cube" and v[1]}
                    if want and want in vis_c:
                        L.append("  pick %d (%s): %s cube revealed - correct" % (j + 1, pc, cubes[j][0]))
                        j += 1
                    elif vis_c and want not in vis_c:
                        L.append("  pick of %s: did NOT reveal %s cube (saw %s)" %
                                 (pc, cubes[j][0], ",".join(sorted(vis_c))))
                        excluded.setdefault(j, set()).add(pc)
                    else:
                        j += 1
            elif k == "put":
                holding = False
        answers = []
        used = set(picked_cons)
        for i, (col, cid) in enumerate(cubes):
            kc, kp, probs = self._kb_inside(cid)
            oc = own.get(cid) if cid else None
            if kc is not None and kp >= 0.5:
                ans = kc
            elif oc is not None:
                ans = oc
            else:
                ans = kc
            bad = excluded.get(i, set()) | (used if i >= j else set())
            if ans in bad or ans is None:
                alt = [c for c, p in sorted(probs.items(), key=lambda x: -x[1])
                       if c is not None and c not in bad]
                if oc is not None and oc not in bad:
                    alt = [oc] + alt
                alt += [c for c in cons if c not in bad]
                ans = alt[0] if alt else ans
            answers.append(ans)
            src = "KB %s p=%.2f, video-track %s" % (kc, kp, oc)
            L.append("%s cube (%s) is under container %s  [%s]" % (col, cid, ans, src))
        if not cubes:
            L.append("Goal cube colours not recognised.")
        lab_pick = self._label("pick", "a")
        lab_put = self._label("put", "b")
        if j >= len(cubes) and cubes:
            if holding and len(cubes) > 1 and j < len(cubes):
                L.append("NEXT: put down the container -> choose '%s'" % lab_put)
            else:
                L.append("All goal containers picked; task should be complete.")
        elif holding:
            L.append("NEXT: put down the held container -> choose '%s', point null" % lab_put)
        else:
            tgt = answers[j] if j < len(answers) else None
            p = _pt(self._cur(tgt)[1]) if tgt else None
            L.append("NEXT: pick up container %s (hides the %s cube) -> choose '%s', point %s" %
                     (tgt, cubes[j][0], lab_pick, p))
        return L

    # ------------------------------------------------------------------ StopCube
    def _stop_text(self):
        L = []
        N = self._ordinal(1)
        cubes = self._ids(lambda c: c == "cube")
        tgs = self._ids(lambda c: "target" in c.lower())
        cube = cubes[0] if cubes else None
        # Target position: mean of visible observations; with several targets, the one the cube passes closest.
        tpos = {}
        for f in self.exec + self.demo:
            for oid in tgs:
                o = f.objs.get(oid)
                if o and o[1] and o[2] is not None:
                    tpos.setdefault(oid, []).append(o[2][:2])
        tmean = {k: np.mean(v, axis=0) for k, v in tpos.items() if v}
        series = []  # (t, distance cube-target in xy)
        tgt = None
        if cube and tmean:
            cpts = [(f.t, f.objs[cube][2][:2]) for f in self.exec
                    if cube in f.objs and f.objs[cube][1] and f.objs[cube][2] is not None]
            if cpts:
                best = 1e9
                for oid, tp in tmean.items():
                    dm = min(float(np.linalg.norm(c - tp)) for _, c in cpts)
                    if dm < best:
                        best, tgt = dm, oid
                tp = tmean[tgt]
                series = [(t, float(np.linalg.norm(c - tp))) for t, c in cpts]
        r_in, r_out = 0.03, 0.045
        arrivals = []
        near = False
        for t, d in series:
            if not near and d < r_in:
                near = True
                arrivals.append(t)
            elif near and d > r_out:
                near = False
        now = self.t_now if self.t_now is not None else (series[-1][0] if series else 0)
        count = len(arrivals)
        # Duration of one "remain static" command, measured from executed waits.
        durs = []
        for r in self._okrecs():
            if r.get("kind") == "wait" and r.get("frames"):
                tb = r.get("t_before")
                te = r["frames"][-1].t
                durs.append(te - tb if tb is not None else te - r["frames"][0].t + 1)
        Ds = float(np.median(durs)) if durs else None
        Lp = min(0.5 * Ds, 15.0) if Ds else 10.0  # assumed latency of the press itself
        # Estimate of the next arrival time.
        t_next = None
        mean_int = None
        if len(arrivals) >= 3:
            t_next = arrivals[-2] + (arrivals[-1] - arrivals[-3])
            mean_int = (arrivals[-1] - arrivals[-3]) / 2.0
        elif len(arrivals) == 2:
            mean_int = arrivals[-1] - arrivals[-2]
            t_next = arrivals[-1] + mean_int
        if len(series) >= 3:
            (t1, d1), (t2, d2) = series[-3], series[-1]
            if t2 > t1:
                v = (d1 - d2) / (t2 - t1)
                if v > 1e-5 and d2 > r_in and not near:
                    tk = now + (d2 - r_in) / v
                    t_next = tk if t_next is None else 0.5 * (t_next + tk)
        while t_next is not None and t_next < now and mean_int and mean_int > 0:
            t_next += mean_int
        L.append("Goal: press when the cube reaches the target for the %d. time." % N)
        L.append("Cube %s / target %s; current distance %s; cube at target now: %s" %
                 (cube, tgt, ("%.3f m" % series[-1][1]) if series else "?", near))
        L.append("Arrivals at target so far: %d (at t=%s); now t=%s" %
                 (count, ",".join(str(a) for a in arrivals[-6:]) or "-", now))
        if mean_int:
            L.append("Mean interval between arrivals: %.1f steps" % mean_int)
        L.append("One 'remain static' lasts ~%s steps; assumed press latency ~%.0f steps" %
                 (("%.0f" % Ds) if Ds else "?", Lp))
        prepared = any(r.get("kind") == "prepare" for r in self._okrecs())
        pressed = any(r.get("kind") == "press" for r in self._okrecs())
        lab_prep = self._label("prepare", "a")
        lab_wait = self._label("wait", "b")
        lab_press = self._label("press", "c")
        remaining = N - count
        if pressed:
            L.append("Button already pressed.")
        elif not prepared:
            L.append("NEXT: move above the button first -> choose '%s'" % lab_prep)
        elif remaining <= 0:
            L.append("Arrival %d already happened%s -> press NOW: choose '%s'" %
                     (N, " (cube still at target)" if near else " (late!)", lab_press))
        else:
            tN = None
            if t_next is not None:
                tN = t_next + (remaining - 1) * (mean_int or 0.0) if remaining > 1 else t_next
                if remaining > 1 and not mean_int:
                    tN = None
            if tN is None:
                L.append("Arrival %d of %d not yet predictable -> wait: choose '%s'" %
                         (count + 1, N, lab_wait))
            else:
                r = tN - now
                D = Ds if Ds else 20.0
                err_now = abs(r - Lp)
                err_wait = abs(r - D - Lp)
                L.append("Predicted arrival %d in ~%.0f steps" % (N, r))
                if err_now <= err_wait:
                    L.append("NEXT: press NOW -> choose '%s'" % lab_press)
                else:
                    L.append("NEXT: not yet, wait -> choose '%s'" % lab_wait)
        return L

    # ------------------------------------------------------------------ VideoRepick
    def _demo_picked(self):
        if "picked" in self._cache:
            return self._cache["picked"]
        cubes = self._ids(lambda c: c == "cube")
        best, bl = None, 0.03
        for oid in cubes:
            zs = [f.objs[oid][2][2] for f in self.demo
                  if oid in f.objs and f.objs[oid][1] and f.objs[oid][2] is not None]
            if len(zs) >= 2:
                base = float(np.median(zs[:5]))
                lift = max(zs) - base
                if lift > bl:
                    best, bl = oid, lift
        if best is None and self.kb_sys is not None:
            try:
                cnt = {}
                for ev in self.kb_sys.kb.events:
                    if getattr(ev, "type", "") == "grasp" and float(getattr(ev, "conf", 1.0)) >= 0.5:
                        for a in (getattr(ev, "args", None) or []):
                            if a in cubes:
                                cnt[a] = cnt.get(a, 0) + 1
                if cnt:
                    best = sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[0][0]
            except Exception:
                pass
        if best is None:
            prev = None
            for f in self.demo:
                if f.gw is not None and prev is not None and f.gw < prev - 0.005 \
                        and f.ee is not None and f.ee[2] < 0.08:
                    bd = 0.05
                    for oid in cubes:
                        o = f.objs.get(oid)
                        if o and o[2] is not None:
                            d = float(np.linalg.norm(o[2][:2] - f.ee[:2]))
                            if d < bd:
                                best, bd = oid, d
                    if best is not None:
                        break
                prev = f.gw
        self._cache["picked"] = best
        return best

    def _repick_text(self):
        L = []
        N = self._num(1)
        tgt = self._demo_picked()
        cubes = self._ids(lambda c: c == "cube")
        L.append("Goal: pick up and put down the demo block %d time(s), then press the button." % N)
        L.append("Block picked in the video: %s" % (tgt or "UNKNOWN"))
        if tgt:
            L.append("  its position now: " + self._fmt_obj(tgt))
        others = [c for c in cubes if c != tgt][:6]
        for c in others:
            L.append("  other block (do NOT pick) " + self._fmt_obj(c))
        good = 0
        holding = False
        pressed = False
        for r in self._okrecs():
            k = r.get("kind")
            if k == "pick":
                fr = r.get("frames") or []
                lifted = None
                bl = 0.02
                for c in cubes:
                    zs = [f.objs[c][2][2] for f in fr if c in f.objs and f.objs[c][2] is not None]
                    if len(zs) >= 2 and max(zs) - zs[0] > bl:
                        lifted, bl = c, max(zs) - zs[0]
                if lifted is not None and tgt is not None and lifted != tgt:
                    L.append("  warning: a pick lifted %s, not the demo block" % lifted)
                    holding = True
                elif self._held_after(r, tgt):
                    holding = True
                    good += 1
                else:
                    L.append("  note: a pick seemed to fail")
            elif k == "put":
                holding = False
            elif k == "press":
                pressed = True
        L.append("Correct pick-ups done: %d of %d; holding now: %s" % (good, N, holding))
        lab_pick = self._label("pick", "a")
        lab_put = self._label("put", "b")
        lab_press = self._label("press", "c")
        if pressed:
            L.append("Button already pressed: task should be finished.")
        elif holding:
            L.append("NEXT: put it down -> choose '%s', point null" % lab_put)
        elif good < N:
            p = _pt(self._cur(tgt)[1]) if tgt else None
            L.append("NEXT: pick up the demo block %s -> choose '%s', point %s" % (tgt, lab_pick, p))
        else:
            L.append("NEXT: press the button to finish -> choose '%s', point null" % lab_press)
        return L
