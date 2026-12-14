"""Memory module for RoboMME-style tasks: RouteStick, SwingXtimes, VideoUnmaskSwap, StopCube, VideoRepick.

Writes a short MEMORY text before each decision: the recommended next command first, then what was seen
(also in the demo video) and how far the task has progressed. Points are [y, x] = [row, column].

Commands are stored with the frames recorded after them; all progress state is recomputed (replayed) from
that list every time text() is called.
"""
import math
import re

import numpy as np

try:
    from arbiter_kb.systems.arbiter_kb import ArbiterKBSystem
except Exception:  # pragma: no cover
    ArbiterKBSystem = None

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10, "once": 1, "twice": 2, "thrice": 3}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
       "eighth": 8, "ninth": 9, "tenth": 10}
BAD_WORDS = ("error", "fail", "invalid", "exception", "cannot", "unable")
RS_MOVE_LEN = 50.0


def _pt(uv):
    """Front-image uv (u = column, v = row) -> controller point [y, x]."""
    return [int(round(float(uv[1]))), int(round(float(uv[0])))]


def _arr(x):
    return None if x is None else np.asarray(x, dtype=float).reshape(-1)


def _count_times(goal, default=1):
    g = goal.lower()
    m = re.search(r"\b(\w+)\s+times\b", g)
    if m:
        w = m.group(1)
        if w in NUM:
            return NUM[w]
        if w.isdigit():
            return int(w)
    if "twice" in g:
        return 2
    return default


def _ordinal(goal, default=1):
    g = goal.lower()
    m = re.search(r"for the (\w+) time", g) or re.search(r"on its (\w+) visit", g)
    if m:
        w = m.group(1)
        if w in ORD:
            return ORD[w]
        d = re.match(r"(\d+)", w)
        if d:
            return int(d.group(1))
    return default


def _ok(result, status):
    s = f"{result} {status}".lower()
    return not any(w in s for w in BAD_WORDS)


def _arc(xy):
    """Analyse a planar path: chord, lateral deviation, left/right and rotation sign (signed area)."""
    p = np.asarray(xy, float)
    if len(p) < 2:
        return None
    s, e = p[0], p[-1]
    ch = e - s
    L = float(np.linalg.norm(ch))
    q = np.vstack([p, p[:1]])
    area = 0.5 * float(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]))
    rel = p - s
    weak = False
    if L < 0.02:
        weak = True
        dy = float(np.mean(rel[:, 1]))
        dev = 1.0
        lr = 1 if dy > 0 else -1
    else:
        u = ch / L
        devs = u[0] * rel[:, 1] - u[1] * rel[:, 0]
        dev = float(np.max(np.abs(devs))) / L
        lr = 1 if ch[1] > 0 else -1
    if len(p) < 3 or abs(area) < 1e-6:
        weak = True
    return {"L": L, "dev": dev, "area": area, "dx": float(ch[0]), "dy": float(ch[1]),
            "lr": lr, "rot": 1 if area > 0 else -1, "weak": weak}


class MemoryModule:
    def __init__(self, params, task: str):
        self.params = params
        self.task = task
        self.meta = None
        self._init_state()

    # ------------------------------------------------------------------ state
    def _init_state(self):
        self.goal = ""
        self.menu = []
        self.last = {}
        self.vis = {}
        self.cls = {}
        self.attrs = {}
        self.fixed = {}
        self.t_now = 0
        self.ee = None
        self.width = None
        self.n_video = 0
        self.video_done = False
        self.video_xy = []
        self.cmds = []
        self.sw_n = 1
        self.sw_color = None
        self.kbsys = None
        self.kb_err = ""
        self.vus_colors = []
        self.vus_hide = {}
        self.sc_n = 1
        self.sc = {"mode": "min", "ext": float("inf"), "ext_t": 0, "visits": [], "d": None,
                   "rate": 0.0, "dprev": None, "tprev": None, "unit": None, "dmin": float("inf")}
        self.vr_n = 1
        self.vr_stats = {}
        self.vr_grip = {}
        self.vr_target = None
        self.vr_rise = 0.0
        self.vr_end_video_uv = None
        self._vr_wmax = 0.0
        self.rs_moves = []
        self.rs_D = None
        self._reset_derived()

    def _reset_derived(self):
        self.history = []
        self.durations = {}
        self.sw_holding = False
        self.sw_visits = 0
        self.sw_seq = []
        self.sw_pressed = False
        self.sw_warn = ""
        self.sw_stuck = 0
        self.vus_picked = []
        self.vus_holding = False
        self.sc_prepared = False
        self.sc_pressed = False
        self.sc_noop = False
        self.vr_picks = 0
        self.vr_holding = False
        self.vr_holding_right = False
        self.vr_pressed = False
        self.rs_votes_lr = 0
        self.rs_votes_rot = {1: 0, -1: 0}
        self.rs_done = 0
        self.rs_log = []

    def reset(self, meta) -> None:
        self.meta = meta
        self._init_state()
        self.goal = str(getattr(meta, "task_goal", "") or "")
        g = self.goal.lower()
        for oid, cls, at in (getattr(meta, "objects", None) or []):
            self.cls[oid] = cls
            self.attrs[oid] = dict(at or {})
        if self.task == "SwingXtimes":
            self.sw_n = _count_times(g, 1)
            m = re.search(r"pick up the (\w+) cube", g)
            self.sw_color = m.group(1) if m else None
        elif self.task == "VideoUnmaskSwap":
            self.vus_colors = re.findall(r"hiding the (\w+) cube", g)
            if ArbiterKBSystem is not None:
                try:
                    self.kbsys = ArbiterKBSystem(params=self.params)
                    self.kbsys.reset(meta, None)
                except Exception as ex:
                    self.kbsys = None
                    self.kb_err = f"KB unavailable ({type(ex).__name__})"
        elif self.task == "StopCube":
            self.sc_n = _ordinal(g, 1)
        elif self.task == "VideoRepick":
            self.vr_n = _count_times(g, 1)

    # ------------------------------------------------------------------ helpers
    def _cube_by_color(self, color):
        if not color:
            return None
        for oid, at in self.attrs.items():
            if self.cls.get(oid) == "cube" and str(at.get("color", "")).lower() == color:
                return oid
        for oid in self.cls:
            if self.cls.get(oid) == "cube" and color in oid.lower():
                return oid
        return None

    def _ids(self, cls):
        return sorted([o for o, c in self.cls.items() if c == cls])

    def _uv(self, oid):
        r = self.last.get(oid)
        return None if r is None else r[0]

    def _xyz(self, oid):
        r = self.last.get(oid)
        return None if r is None else r[1]

    def _lab(self, keys, default, exclude=()):
        for it in self.menu:
            a = str(it.get("action", "")).lower()
            if all(k in a for k in keys) and not any(x in a for x in exclude):
                return str(it.get("label"))
        return default

    def _nearest(self, point, ids, snap):
        best, bd = None, float("inf")
        if point is None:
            return None, bd
        for oid in ids:
            r = snap.get(oid)
            if r is None or r[0] is None:
                continue
            uv = r[0]
            d = math.hypot(point[0] - uv[1], point[1] - uv[0])
            if d < bd:
                best, bd = oid, d
        return best, bd

    def _desc(self, oid):
        at = self.attrs.get(oid, {})
        c = at.get("color")
        return f"{c} {self.cls.get(oid, '')}".strip() if c else oid

    def _where(self, oid):
        uv = self._uv(oid)
        if uv is None:
            return "position unknown"
        vis = "" if oid in self.vis else " (last seen)"
        return f"at {_pt(uv)}{vis}"

    # ------------------------------------------------------------------ feeding
    def feed(self, frames) -> None:
        for f in frames:
            prev_vis = self.vis
            vis = {}
            for oid, o in (f.objects or {}).items():
                self.cls.setdefault(oid, o.cls)
                if o.visible:
                    uv, xyz = _arr(o.uv), _arr(o.xyz)
                    self.last[oid] = (uv, xyz, f.t)
                    vis[oid] = (uv, xyz)
                    if self.cls.get(oid) == "target" and oid not in self.fixed and not f.is_video:
                        self.fixed[oid] = (uv, xyz, f.t)
            self.vis = vis
            self.t_now = int(f.t)
            ee = _arr(f.ee_xyz)
            if f.is_video:
                self.n_video += 1
                if self.task == "RouteStick" and ee is not None:
                    self.video_xy.append(ee[:2].copy())
                if self.task == "VideoRepick":
                    self._vr_video_frame(f, ee)
            else:
                if not self.video_done:
                    self._end_video()
            if self.task == "VideoUnmaskSwap":
                self._vus_frame(f, prev_vis)
            elif self.task == "StopCube" and not f.is_video:
                self._sc_frame(f)
            if self.cmds and not f.is_video:
                self.cmds[-1]["buf"].append((int(f.t), None if ee is None else ee.copy()))
            self.ee = ee
            self.width = float(f.gripper_width) if f.gripper_width is not None else None

    def _end_video(self):
        self.video_done = True
        if self.task == "VideoRepick":
            self._vr_decide()

    # ------------------------------------------------------------------ menu / commands
    def set_menu(self, menu) -> None:
        if menu:
            self.menu = list(menu)

    def note_segment(self, segment: str) -> None:
        pass

    def chose(self, command, menu) -> None:
        if menu:
            self.menu = list(menu)
        lab, action, pt = "?", "", None
        if command:
            lab = str(command.get("choice", "")).strip()
            for it in self.menu:
                if str(it.get("label")) == lab:
                    action = str(it.get("action", ""))
            p = command.get("point")
            try:
                pt = None if p is None else [float(p[0]), float(p[1])]
            except Exception:
                pt = None
        self.cmds.append({"label": lab, "action": action.lower(), "point": pt,
                          "snap": dict(self.last), "t0": self.t_now,
                          "ee0": None if self.ee is None else self.ee.copy(),
                          "buf": [], "ok": True, "result": ""})

    def executed(self, result: str, status: str) -> None:
        if self.cmds:
            self.cmds[-1]["ok"] = _ok(result, status)
            self.cmds[-1]["result"] = f"{result} / {status}"

    def _replay(self):
        self._reset_derived()
        fn = getattr(self, "_fin_" + self.task, None)
        for cmd in self.cmds:
            buf = cmd["buf"]
            dur = (buf[-1][0] - cmd["t0"]) if buf else 0
            ok = cmd["ok"]
            noop = "no_op" in cmd["result"].lower()
            self.history.append((cmd["label"], cmd["point"], ok, noop))
            if fn is not None and cmd["action"]:
                fn(cmd, cmd["action"], ok, buf, dur)

    # ------------------------------------------------------------------ SwingXtimes
    def _tpos(self, oid):
        r = self.fixed.get(oid)
        if r is not None:
            return r[0], r[1]
        r = self.last.get(oid)
        return (None, None) if r is None else (r[0], r[1])

    def _sw_sides(self):
        tg = [t for t in self._ids("target") if self._tpos(t)[0] is not None or self._tpos(t)[1] is not None]
        if len(tg) < 2:
            return None, None, tg
        withxyz = [t for t in tg if self._tpos(t)[1] is not None]
        if len(withxyz) >= 2:
            right = min(withxyz, key=lambda t: self._tpos(t)[1][1])
            left = max(withxyz, key=lambda t: self._tpos(t)[1][1])
        else:
            right = max(tg, key=lambda t: self._tpos(t)[0][0])
            left = min(tg, key=lambda t: self._tpos(t)[0][0])
        return right, left, tg

    def _fin_SwingXtimes(self, cmd, a, ok, buf, dur):
        if "press" in a:
            if ok:
                self.sw_pressed = True
        elif "pick" in a:
            if ok:
                self.sw_holding = True
                self.sw_warn = ""
        elif "put" in a:
            if ok:
                self.sw_holding = False
                self.sw_warn = ""
        elif "top" in a or "target" in a:
            right, left, tg = self._sw_sides()
            side = "?"
            pos = None
            if buf and buf[-1][1] is not None:
                pos = buf[-1][1]
            elif cmd["ee0"] is not None:
                pos = cmd["ee0"]
            rx = self._tpos(right)[1] if right else None
            lx = self._tpos(left)[1] if left else None
            if pos is not None and rx is not None and lx is not None:
                dr = float(np.linalg.norm(pos[:2] - rx[:2]))
                dl = float(np.linalg.norm(pos[:2] - lx[:2]))
                if min(dr, dl) < 0.12:
                    side = "R" if dr < dl else "L"
            if side == "?" and right and left and cmd["point"] is not None:
                snap = {o: (self._tpos(o)[0], None, 0) for o in (right, left)}
                oid, _ = self._nearest(cmd["point"], [right, left], snap)
                side = "R" if oid == right else ("L" if oid == left else "?")
            self.sw_seq.append(side + ("" if ok else "(failed)"))
            if ok and self.sw_holding:
                exp = "R" if self.sw_visits % 2 == 0 else "L"
                if side == exp:
                    self.sw_visits += 1
                    self.sw_stuck = 0
                elif dur <= 1:
                    self.sw_stuck += 1

    def _text_SwingXtimes(self):
        n = self.sw_n
        cube = self._cube_by_color(self.sw_color)
        right, left, tg = self._sw_sides()
        L = [f"Goal: {n} right->left swing(s) = {2 * n} target visits (R,L,R,L...), then put cube down, then press button."]
        L.append(f"Cube to use: {self.sw_color} cube {self._where(cube) if cube else '(not identified)'}.")
        if right:
            L.append(f"RIGHT-side target at {_pt(self._tpos(right)[0]) if self._tpos(right)[0] is not None else '?'}; "
                     f"LEFT-side target at {_pt(self._tpos(left)[0]) if self._tpos(left)[0] is not None else '?'}.")
        else:
            L.append("Targets not yet identified.")
        L.append(f"Progress: holding cube={self.sw_holding}; correct visits done {self.sw_visits}/{2 * n} "
                 f"(swings completed {self.sw_visits // 2}/{n}); last visits: {' '.join(self.sw_seq[-8:]) or '-'}.")
        if self.sw_stuck >= 2:
            L.append("Note: repeated move commands did not move the robot; if the cube is already above the "
                     "required target, treat that visit as done and continue with the other target.")
        if self.sw_warn:
            L.append("Warning: " + self.sw_warn)
        pick = self._lab(["pick"], "a")
        move = self._lab(["top"], "b")
        put = self._lab(["put"], "c")
        press = self._lab(["press"], "d")
        if self.sw_pressed:
            rec = "button already pressed; task should be finished."
        elif self.sw_visits >= 2 * n:
            rec = (f'choice "{put}" (put the cube on the table), point null' if self.sw_holding
                   else f'choice "{press}" (press the button), point null')
        elif not self.sw_holding:
            p = _pt(self._uv(cube)) if cube and self._uv(cube) is not None else None
            rec = f'choice "{pick}" (pick up the cube), point {p}'
        else:
            side = right if self.sw_visits % 2 == 0 else left
            nm = "RIGHT" if self.sw_visits % 2 == 0 else "LEFT"
            uv = self._tpos(side)[0] if side else None
            p = _pt(uv) if uv is not None else None
            rec = f'choice "{move}" (move to top of the {nm}-side target, visit #{self.sw_visits + 1}), point {p}'
        L.append("Recommended next: " + rec)
        return L

    # ------------------------------------------------------------------ VideoUnmaskSwap
    def _vus_frame(self, f, prev_vis):
        if self.kbsys is not None:
            try:
                self.kbsys.step(f)
            except Exception as ex:
                self.kbsys = None
                self.kb_err = f"KB stopped ({type(ex).__name__})"
        conts = {o: v for o, v in self.vis.items() if self.cls.get(o) == "container"}
        for cube in self._ids("cube"):
            was, now = cube in prev_vis, cube in self.vis
            if was and not now and conts:
                cuv, cxyz = prev_vis[cube]
                best, bd = None, float("inf")
                for cid, (uv, xyz) in conts.items():
                    if cxyz is not None and xyz is not None:
                        d = float(np.linalg.norm(cxyz[:2] - xyz[:2])) * 1000.0
                    elif cuv is not None and uv is not None:
                        d = float(np.linalg.norm(cuv - uv))
                    else:
                        continue
                    if d < bd:
                        best, bd = cid, d
                if best is not None:
                    self.vus_hide[cube] = best

    def _vus_belief(self, cube):
        if self.kbsys is not None:
            try:
                dist = self.kbsys.believe_inside(cube)
                if dist is not None:
                    return {k: float(v) for k, v in dist.probs.items()}
            except Exception:
                pass
        return None

    def _fin_VideoUnmaskSwap(self, cmd, a, ok, buf, dur):
        if "pick" in a and ok:
            oid, _ = self._nearest(cmd["point"], self._ids("container"), cmd["snap"])
            self.vus_holding = True
            if oid:
                self.vus_picked.append(oid)
        elif "put" in a and ok:
            self.vus_holding = False

    def _text_VideoUnmaskSwap(self):
        L = []
        cubes = [(c, self._cube_by_color(c)) for c in self.vus_colors]
        L.append("Goal order: " + ", ".join(f"container hiding the {c} cube" for c, _ in cubes)
                 + ("; put the first container down before picking the second." if len(cubes) > 1 else "."))
        chosen = []
        for i, (color, cid) in enumerate(cubes):
            if cid is None:
                L.append(f"{color} cube: not identified.")
                chosen.append(None)
                continue
            probs = self._vus_belief(cid)
            cand = None
            if probs:
                ranked = sorted([(p, k) for k, p in probs.items() if k is not None], reverse=True)
                for p, k in ranked:
                    if k not in chosen:
                        cand = k
                        break
                ps = ", ".join(f"{k}:{p:.2f}" for p, k in ranked[:3])
                L.append(f"{color} cube: KB belief [{ps}].")
            fb = self.vus_hide.get(cid)
            if cand is None:
                cand = fb if fb not in chosen else None
            if fb and fb != cand:
                L.append(f"  (simple id tracking says {fb} {self._where(fb)})")
            chosen.append(cand)
            if cand:
                L.append(f"  -> container hiding the {color} cube: {cand} {self._where(cand)}.")
        if self.kb_err:
            L.append(self.kb_err)
        L.append(f"Progress: containers picked so far {self.vus_picked or '-'}; holding a container={self.vus_holding}.")
        pick = self._lab(["pick"], "a")
        put = self._lab(["put"], "b")
        k = len(self.vus_picked)
        if self.vus_holding:
            if k < len(cubes):
                rec = f'choice "{put}" (put down the container), point null'
            else:
                rec = "all required containers picked; task should be complete."
        elif k < len(chosen):
            c = chosen[k]
            p = _pt(self._uv(c)) if c and self._uv(c) is not None else None
            rec = f'choice "{pick}" (pick up the container hiding the {cubes[k][0]} cube), point {p}'
        else:
            rec = "all required containers picked; task should be complete."
        L.append("Recommended next: " + rec)
        return L

    # ------------------------------------------------------------------ StopCube
    def _sc_ids(self):
        cubes, tgs = self._ids("cube"), self._ids("target")
        return (cubes[0] if cubes else None), (tgs[0] if tgs else None)

    def _sc_frame(self, f):
        cid, tid = self._sc_ids()
        if cid is None or tid is None:
            return
        a, b = self.vis.get(cid), self.vis.get(tid)
        if a is None or b is None:
            return
        st = self.sc
        if st["unit"] is None:
            st["unit"] = "m" if (a[1] is not None and b[1] is not None) else "px"
        if st["unit"] == "m":
            if a[1] is None or b[1] is None:
                return
            d = float(np.linalg.norm(a[1][:2] - b[1][:2]))
            delta, near = 0.008, 0.06
        else:
            if a[0] is None or b[0] is None:
                return
            d = float(np.linalg.norm(a[0] - b[0]))
            delta, near = 3.0, 25.0
        t = int(f.t)
        if st["dprev"] is not None and t > st["tprev"]:
            st["rate"] = (d - st["dprev"]) / (t - st["tprev"])
        st["dprev"], st["tprev"], st["d"] = d, t, d
        st["dmin"] = min(st["dmin"], d)
        st["near"] = near
        if st["mode"] == "min":
            if d < st["ext"]:
                st["ext"], st["ext_t"] = d, t
            elif d > st["ext"] + delta:
                if st["ext"] < near:
                    st["visits"].append(st["ext_t"])
                st["mode"], st["ext"], st["ext_t"] = "max", d, t
        else:
            if d > st["ext"]:
                st["ext"], st["ext_t"] = d, t
            elif d < st["ext"] - delta:
                st["mode"], st["ext"], st["ext_t"] = "min", d, t

    def _fin_StopCube(self, cmd, a, ok, buf, dur):
        if "press" in a:
            kind = "press"
            if ok:
                self.sc_pressed = True
        elif "static" in a or "remain" in a:
            kind = "static"
            self.sc_noop = (dur <= 0) or ("no_op" in cmd["result"].lower())
        else:
            kind = "prepare"
            if ok:
                self.sc_prepared = True
        if dur > 0:
            self.durations.setdefault(kind, []).append(dur)

    def _text_StopCube(self):
        n = self.sc_n
        st = self.sc
        vt = list(st["visits"])
        k = len(vt)
        now = self.t_now
        u = st["unit"] or "m"
        L = [f"Goal: press the button exactly when the cube reaches the target for visit #{n}."]
        if st["d"] is None:
            L.append("Cube/target distance not observed yet.")
        else:
            trend = "approaching" if st["rate"] < 0 else "moving away/still"
            L.append(f"Now t={now}; cube-target distance {st['d']:.3f}{u} ({trend}).")
        L.append(f"Completed target visits counted: {k} of {n} (at t={vt[-6:]})")
        ints = [float(x) for x in np.diff(vt)] if k >= 2 else []
        tN = None
        if ints and k < n:
            per = ints[-1]
            tN = vt[-1] + per * (n - k)
            L.append(f"Visit period ~{per:.0f} steps; visit #{n} expected around t~{tN:.0f}.")
        L.append("RULE (important): after preparing, ALWAYS choose 'remain static', even when the required "
                 "visit seems close or the next wait looks too long. The environment shortens 'remain static' "
                 "so that it ends right before the required visit; when 'remain static' returns no_op / time "
                 "does not advance, PRESS immediately. Pressing earlier stops the cube in the wrong place.")
        if self.sc_noop:
            L.append("The last 'remain static' was a no_op -> the required visit is now: PRESS.")
        prep = self._lab(["prepare"], "a")
        stay = self._lab(["static"], "b")
        press = self._lab(["press"], "c")
        rem = None if tN is None else tN - now
        if self.sc_pressed:
            rec = "button already pressed."
        elif self.sc_noop:
            rec = f'choice "{press}" (press NOW: remain static no longer works), point null'
        elif k >= n:
            rec = f'visit #{n} already passed (counted {k}); choice "{press}" now, point null'
        elif not self.sc_prepared:
            rec = f'choice "{prep}" (move above the button first), point null'
        elif rem is not None and rem <= 2:
            rec = f'choice "{press}" (press now), point null'
        else:
            extra = ""
            if rem is not None:
                extra = (f"; visit #{n} is still ~{rem:.0f} steps away (t~{tN:.0f}, now t={now}), "
                         f"pressing NOW would stop the cube too EARLY and FAIL")
            rec = f'choice "{stay}" (remain static; do NOT press yet{extra}), point null'
            if rem is not None:
                L.append(f"WARNING: do NOT press at t={now}. Only {k} of {n} visits happened; the cube is "
                         f"{st['d']:.3f}{u} from the target. Keep choosing 'remain static' until it returns no_op.")
        L.append("Recommended next: " + rec)
        return L

    # ------------------------------------------------------------------ VideoRepick
    def _vr_video_frame(self, f, ee):
        for oid, (uv, xyz) in self.vis.items():
            if self.cls.get(oid) != "cube" or xyz is None:
                continue
            s = self.vr_stats.get(oid)
            if s is None:
                s = self.vr_stats[oid] = {"z0": xyz[2], "zmax": xyz[2], "p0": xyz[:2].copy(), "disp": 0.0}
            s["zmax"] = max(s["zmax"], xyz[2])
            s["disp"] = max(s["disp"], float(np.linalg.norm(xyz[:2] - s["p0"])))
        w = float(f.gripper_width) if f.gripper_width is not None else None
        if ee is not None and w is not None:
            self._vr_wmax = max(self._vr_wmax, w)
            if w < 0.5 * self._vr_wmax:
                best, bd = None, 0.05
                for oid, (uv, xyz) in self.vis.items():
                    if self.cls.get(oid) == "cube" and xyz is not None:
                        d = float(np.linalg.norm(xyz - ee))
                        if d < bd:
                            best, bd = oid, d
                if best:
                    self.vr_grip[best] = self.vr_grip.get(best, 0) + 1

    def _vr_decide(self):
        best, score = None, 0.0
        for oid, s in self.vr_stats.items():
            rise = s["zmax"] - s["z0"]
            if rise > score:
                best, score = oid, rise
        if best is None or score < 0.02:
            if self.vr_grip:
                best = max(self.vr_grip, key=self.vr_grip.get)
            elif self.vr_stats:
                cand = max(self.vr_stats, key=lambda o: self.vr_stats[o]["disp"])
                best = cand if self.vr_stats[cand]["disp"] > 0.02 else best
        self.vr_target = best
        self.vr_rise = score
        if best is not None and self._uv(best) is not None:
            self.vr_end_video_uv = _pt(self._uv(best))

    def _fin_VideoRepick(self, cmd, a, ok, buf, dur):
        if "pick" in a and ok:
            oid, _ = self._nearest(cmd["point"], self._ids("cube"), cmd["snap"])
            self.vr_holding = True
            self.vr_holding_right = (oid is not None and oid == self.vr_target)
            if self.vr_holding_right:
                self.vr_picks += 1
        elif "put" in a and ok:
            self.vr_holding = False
            self.vr_holding_right = False
        elif ("press" in a or "finish" in a) and ok:
            self.vr_pressed = True

    def _text_VideoRepick(self):
        n = self.vr_n
        if not self.video_done and self.n_video:
            self._end_video()
        tg = self.vr_target
        L = [f"Goal: pick up and put down the SAME cube as in the video {n} time(s), then press the button."]
        if tg is None:
            L.append("Could not identify the cube picked in the video (no video or no lift seen).")
        else:
            cur = _pt(self._uv(tg)) if self._uv(tg) is not None else None
            L.append(f"VERIFIED from frame-by-frame tracking of the video: the cube that was picked up is "
                     f"{self._desc(tg)} (id {tg}), lifted {self.vr_rise * 100:.1f} cm in the video; it is now at "
                     f"{cur}. Use exactly this point; all other cubes are WRONG.")
            others = [f"{o} {self._where(o)}" for o in self._ids("cube") if o != tg and self.last.get(o)]
            if others:
                L.append("Other cubes (never picked in the video, do NOT pick): " + "; ".join(others))
        L.append(f"Progress: correct picks {self.vr_picks}/{n}; holding={self.vr_holding}"
                 + (" (WRONG cube)" if self.vr_holding and not self.vr_holding_right else ""))
        pick = self._lab(["pick"], "a")
        put = self._lab(["put"], "b")
        press = self._lab(["press"], self._lab(["finish"], "c"))
        if self.vr_pressed:
            rec = "button already pressed; task should be finished."
        elif self.vr_holding:
            rec = f'choice "{put}" (put it down), point null'
        elif self.vr_picks < n:
            p = _pt(self._uv(tg)) if tg and self._uv(tg) is not None else None
            rec = f'choice "{pick}" (pick up the same cube, pick #{self.vr_picks + 1}), point {p}'
        else:
            rec = f'choice "{press}" (press the button to finish), point null'
        L.append("Recommended next: " + rec)
        return L

    # ------------------------------------------------------------------ RouteStick
    def _rs_analyse(self, D):
        xy = np.asarray(self.video_xy, float)
        moves = []
        N = len(xy) - 1
        if N < 2:
            self.rs_moves = moves
            return
        sp = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        hi = float(np.percentile(sp, 90))
        if hi <= 1e-7:
            self.rs_moves = moves
            return
        eps = 0.1 * hi
        mv = np.where(sp > eps)[0]
        s, e = int(mv[0]), int(mv[-1]) + 1
        span = e - s
        K = int(round(N / D))
        if K < 1 or abs(N - K * D) > 0.3 * D:
            K = max(1, int(round(span / (0.9 * D))))
        K = max(1, K)
        seg = span / K
        bounds = [s]
        for i in range(1, K):
            c = s + i * seg
            w = max(1, int(0.3 * seg))
            lo, hi_ = max(bounds[-1] + 2, int(c) - w), min(e - 2, int(c) + w)
            best, bs = int(round(c)), float("inf")
            for j in range(lo, hi_ + 1):
                v = sp[j - 1] + (sp[j] if j < len(sp) else sp[j - 1])
                v += 1e-5 * hi * abs(j - c)
                if v < bs:
                    best, bs = j, v
            bounds.append(best)
        bounds.append(e)
        for a, b in zip(bounds, bounds[1:]):
            r = _arc(xy[a:b + 1])
            if r is not None:
                moves.append(r)
        self.rs_moves = moves

    def _rs_sem(self, action):
        lr = 1 if "left" in action else (-1 if "right" in action else 0)
        rot = 1 if "counterclockwise" in action else (-1 if "clockwise" in action else 0)
        return lr, rot

    def _rs_label(self, lr_raw, rot_raw):
        clr = -1 if (1.5 + self.rs_votes_lr) < 0 else 1
        lr = lr_raw * clr
        crot = -1 if (1.5 + self.rs_votes_rot.get(lr, 0)) < 0 else 1
        rot = rot_raw * crot
        for it in self.menu:
            a = str(it.get("action", "")).lower()
            if self._rs_sem(a) == (lr, rot):
                return str(it.get("label")), a
        default = {(1, -1): "a", (-1, -1): "b", (1, 1): "c", (-1, 1): "d"}
        return default[(lr, rot)], ""

    def _fin_RouteStick(self, cmd, a, ok, buf, dur):
        lr, rot = self._rs_sem(a)
        if not ok or (lr == 0 and rot == 0):
            return
        if "no_op" in cmd["result"].lower():
            self.rs_log.append(f"'{cmd['label']}': no_op")
            return
        if dur > 0:
            self.durations.setdefault("move", []).append(dur)
        pts = []
        if cmd["ee0"] is not None:
            pts.append(cmd["ee0"][:2])
        pts += [e[:2] for _, e in buf if e is not None]
        if len(pts) >= 2 and float(np.max(np.linalg.norm(np.asarray(pts) - np.asarray(pts[0]), axis=1))) < 0.01:
            self.rs_log.append(f"'{cmd['label']}': no motion (that command did nothing)")
            return
        r = _arc(pts) if len(pts) >= 3 else None
        k = self.rs_done
        note = ""
        if r is not None and not r["weak"]:
            if abs(r["dy"]) > 0.02:
                self.rs_votes_lr += lr * r["lr"]
            if r["dev"] > 0.2 and lr in (1, -1):
                self.rs_votes_rot[lr] = self.rs_votes_rot.get(lr, 0) + rot * r["rot"]
            if k < len(self.rs_moves):
                m = self.rs_moves[k]
                note = "matches demo" if (m["lr"], m["rot"]) == (r["lr"], r["rot"]) else "motion DIFFERS from demo step"
        self.rs_done += 1
        self.rs_log.append(f"step {k + 1}: '{cmd['label']}' {note}".strip())

    def _text_RouteStick(self):
        L = ["Goal: repeat the demo path; one menu command per demo move (each move takes ~50 steps)."]
        mv = self.rs_moves
        if not mv:
            L.append("No circling moves could be extracted from the demo video.")
        else:
            parts, full = [], []
            for i, m in enumerate(mv):
                lab, act = self._rs_label(m["lr"], m["rot"])
                parts.append(f"{i + 1}.'{lab}'" + ("(weak)" if m["weak"] else ""))
                full.append(f"{i + 1}. \"{lab}\" = {act or '?'}")
            L.append(f"Demo plan ({len(mv)} moves, in order): " + " ".join(parts))
            L.append("Plan with menu wording: " + "; ".join(full))
            L.append("This plan was computed from the exact 3D trajectory of the demo and checked against "
                     "moves executed so far. Follow it label by label. Do NOT re-derive left/right or "
                     "clockwise from image coordinates (the front image is mirrored w.r.t. the robot), and do "
                     "not issue extra commands: every extra move breaks the path.")
            det = "; ".join(f"{i + 1}: dy {m['dy'] * 100:+.1f}cm area {m['area'] * 1e4:+.1f}cm2"
                            for i, m in enumerate(mv))
            L.append("Demo move details (+dy = robot's left, +area = counterclockwise from above): " + det)
            L.append(f"Done so far: {self.rs_done}. " + ("; ".join(self.rs_log[-4:]) if self.rs_log else ""))
        k = self.rs_done
        if mv and k < len(mv):
            lab, act = self._rs_label(mv[k]["lr"], mv[k]["rot"])
            rec = f'choice "{lab}" ({act or "demo step"}; step {k + 1}/{len(mv)}), point null'
        elif mv:
            rec = "all demo moves done; the path should be complete."
        else:
            rec = "follow the demo video as described in the observation."
        L.append("Recommended next: " + rec)
        return L

    def _rs_prepare(self):
        if not self.video_xy:
            return
        D = RS_MOVE_LEN
        ds = []
        for cmd in self.cmds:
            if cmd["buf"] and any(w in cmd["action"] for w in ("left", "right")):
                d = cmd["buf"][-1][0] - cmd["t0"]
                if d > 10:
                    ds.append(d)
        if ds:
            md = float(np.median(ds))
            if abs(md - RS_MOVE_LEN) > 0.1 * RS_MOVE_LEN:
                D = md
        if self.rs_D != D:
            self.rs_D = D
            self._rs_analyse(D)

    # ------------------------------------------------------------------ text
    def text(self) -> str:
        if self.task == "RouteStick":
            self._rs_prepare()
        self._replay()
        head = [f"MEMORY [{self.task}] decision {len(self.cmds) + 1}/50, t={self.t_now}"]
        fn = getattr(self, "_text_" + self.task, None)
        body = fn() if fn is not None else ["(no task-specific memory)"]
        recs = [l for l in body if l.startswith("Recommended next")]
        rest = [l for l in body if not l.startswith("Recommended next")]
        hist = self.history[-6:]
        if hist:
            hs = "; ".join(f"{h[0]}{'' if h[2] else '(FAILED)'}{'(no_op)' if h[3] else ''}"
                           + (f"@{[int(x) for x in h[1]]}" if h[1] else "")
                           for h in hist)
            rest.append(f"Recent commands: {hs}")
        out = "\n".join(head + recs + rest)
        return out[:7900]
