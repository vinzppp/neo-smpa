"""Memory module for the RoboMME controller (RouteStick, SwingXtimes, VideoUnmaskSwap, StopCube, VideoRepick)."""
import re
import math
import numpy as np

try:
    from arbiter_kb.systems.arbiter_kb import ArbiterKBSystem
except Exception:  # pragma: no cover
    ArbiterKBSystem = None

NUMW = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10}
ORDW = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
        "eighth": 8, "ninth": 9, "tenth": 10}

_SC_PRESS = []  # learned press durations (steps until the cube stopped) across episodes
_SC_PREP2 = []  # learned durations of a repeated 'move to the top of the button' (arm already there)


def _ok(rec):
    r = str(rec.get("result") or "").lower()
    s = str(rec.get("status") or "").lower()
    if "error" in r or "error" in s or "invalid" in r or "fail" in r:
        return False
    return rec.get("result") is not None


def _noop(rec):
    r = str(rec.get("result") or "").lower()
    return "no_op" in r or "noop" in r


class MemoryModule:
    def __init__(self, params, task):
        self.params = params
        self.task = task
        self._init()

    # ------------------------------------------------------------------ state
    def _init(self):
        self.meta = None
        self.goal = ""
        self.cls = {}
        self.attrs = {}
        self.last = {}
        self.vid = []
        self.exe = []
        self.t_now = None
        self.menu = []
        self.hist = []
        self.decisions = 0
        self.sc_mode = None
        self.sc_inside = False
        self.sc_visits = []
        self.sc_init_inside = None
        self.sc_dnow = None
        self.sc_series = []
        self._sc_skip = False
        self.kbs = None
        self.um_prev_vis = {}
        self.um_lastpos = {}
        self.um_hider = {}
        self.revealed = {}
        self.rp_z0 = {}
        self.rp_zmax = {}
        self.rp_start = {}
        self.rp_disp = {}

    def reset(self, meta):
        self._sc_learn_press()
        self._init()
        self.meta = meta
        self.goal = str(getattr(meta, "task_goal", "") or "")
        for item in (getattr(meta, "objects", None) or []):
            try:
                oid, c, a = item
                self.cls[oid] = c
                self.attrs[oid] = dict(a or {})
            except Exception:
                pass
        if self.task == "VideoUnmaskSwap" and ArbiterKBSystem is not None:
            try:
                self.kbs = ArbiterKBSystem(self.params)
                self.kbs.reset(meta, None)
            except Exception:
                self.kbs = None

    # ------------------------------------------------------------------ helpers
    def _goal_count(self):
        g = self.goal.lower()
        m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+) times", g)
        if m:
            w = m.group(1)
            return int(w) if w.isdigit() else NUMW.get(w, 1)
        if "twice" in g:
            return 2
        return 1

    def _goal_ord(self):
        g = self.goal.lower()
        m = re.search(r"for the (\w+) time", g) or re.search(r"on its (\w+) visit", g)
        if m:
            w = m.group(1)
            if w.isdigit():
                return int(w)
            if w in ORDW:
                return ORDW[w]
            w2 = re.sub(r"(st|nd|rd|th)$", "", w)
            if w2.isdigit():
                return int(w2)
        return 1

    def _color_of(self, oid):
        if oid is None:
            return None
        a = self.attrs.get(oid, {})
        c = a.get("color") or a.get("colour")
        if c:
            return str(c).lower()
        for col in ("red", "green", "blue", "yellow", "purple", "orange", "pink", "white", "black", "cyan", "brown", "gray", "grey"):
            if col in oid.lower():
                return col
        return None

    def _ids(self, c):
        return sorted([o for o, k in self.cls.items() if k == c])

    def _cube_by_color(self, color):
        for o in self._ids("cube"):
            if self._color_of(o) == color:
                return o
        return None

    def _pt(self, oid):
        r = self.last.get(oid)
        if r is None or r.get("uv") is None:
            return None
        uv = r["uv"]
        return [int(round(float(uv[1]))), int(round(float(uv[0])))]

    def _nearest_px(self, point, cls):
        if point is None:
            return None
        try:
            point = [float(point[0]), float(point[1])]
        except Exception:
            return None
        best, bd = None, 1e18
        for o in self._ids(cls):
            p = self._pt(o)
            if p is None:
                continue
            d = (p[0] - point[0]) ** 2 + (p[1] - point[1]) ** 2
            if d < bd:
                best, bd = o, d
        return best

    def _label(self, *kws, exclude=()):
        for it in self.menu:
            a = str(it.get("action", "")).lower()
            if all(k in a for k in kws) and not any(e in a for e in exclude):
                return it.get("label")
        return None

    def _lab(self, *kws, exclude=()):
        l = self._label(*kws, exclude=exclude)
        return f"'{l}'" if l else "(" + " ".join(kws) + ")"

    # ------------------------------------------------------------------ feeding
    def feed(self, frames):
        for f in frames or []:
            self._frame(f)

    def _frame(self, f):
        objs = {}
        for oid, o in (f.objects or {}).items():
            if oid not in self.cls:
                self.cls[oid] = o.cls
            if not o.visible:
                continue
            xyz = None if o.xyz is None else np.asarray(o.xyz, float).reshape(-1)[:3].copy()
            uv = None if o.uv is None else np.asarray(o.uv, float).reshape(-1)[:2].copy()
            objs[oid] = (xyz, uv)
            self.last[oid] = {"xyz": xyz, "uv": uv, "t": int(f.t)}
        rec = {"t": int(f.t), "ee": np.asarray(f.ee_xyz, float).reshape(-1)[:3].copy(),
               "g": float(f.gripper_width), "video": bool(f.is_video), "objs": objs}
        self.t_now = rec["t"]
        if rec["video"]:
            self.vid.append(rec)
        else:
            self.exe.append(rec)
            if self.hist:
                self.hist[-1]["frames"].append(rec)
        task = self.task
        if task == "StopCube":
            self._sc_frame(rec)
        elif task == "VideoUnmaskSwap":
            if self.kbs is not None:
                try:
                    self.kbs.step(f)
                except Exception:
                    self.kbs = None
            self._um_frame(rec)
        elif task == "VideoRepick":
            if rec["video"]:
                for o in self._ids("cube"):
                    if o in objs and objs[o][0] is not None:
                        x = objs[o][0]
                        if o not in self.rp_z0:
                            self.rp_z0[o] = x[2]
                            self.rp_zmax[o] = x[2]
                            self.rp_start[o] = x.copy()
                            self.rp_disp[o] = 0.0
                        self.rp_zmax[o] = max(self.rp_zmax[o], x[2])
                        self.rp_disp[o] = max(self.rp_disp[o], float(np.linalg.norm(x - self.rp_start[o])))

    # StopCube ---------------------------------------------------------------
    def _sc_ids(self):
        cubes = self._ids("cube")
        tg = [o for o in self._ids("target") if "button" not in o.lower()]
        return (cubes[0] if cubes else None), (tg[0] if tg else None)

    def _sc_learn_press(self):
        """From the last episode: how many steps the press command needed until the cube stopped,
        and how long a repeated 'move to the top of the button' lasted."""
        try:
            if self.task != "StopCube":
                return
            cube, _ = self._sc_ids()
            seen_prep = False
            for h in self.hist:
                if "prepare" in h["action"] or "top of the button" in h["action"]:
                    if seen_prep and h["frames"] and _ok(h):
                        _SC_PREP2.append(h["frames"][-1]["t"] - h["frames"][0]["t"] + 1)
                    if _ok(h):
                        seen_prep = True
                    continue
                if "press" not in h["action"] or not h["frames"] or cube is None:
                    continue
                pos = [(f["t"], f["objs"][cube][0]) for f in h["frames"] if cube in f["objs"] and f["objs"][cube][0] is not None]
                if len(pos) < 5:
                    continue
                t0 = h["frames"][0]["t"]
                for i in range(1, len(pos) - 3):
                    if all(np.linalg.norm(pos[j][1] - pos[j - 1][1]) < 2e-4 for j in range(i, i + 3)):
                        _SC_PRESS.append(pos[i][0] - t0)
                        break
        except Exception:
            pass

    def _sc_frame(self, rec):
        cube, tg = self._sc_ids()
        if cube is None or tg is None or cube not in rec["objs"]:
            return
        cx, cu = rec["objs"][cube]
        tr = self.last.get(tg)
        if tr is None:
            return
        d = None
        if self.sc_mode in (None, "xyz") and cx is not None and tr.get("xyz") is not None:
            self.sc_mode = "xyz"
            d = float(np.linalg.norm(cx[:2] - tr["xyz"][:2]))
            tin, tout = 0.03, 0.05
        elif self.sc_mode in (None, "uv") and cu is not None and tr.get("uv") is not None:
            self.sc_mode = "uv"
            d = float(np.linalg.norm(cu - tr["uv"]))
            tin, tout = 10.0, 18.0
        if d is None:
            return
        self.sc_dnow = d
        self.sc_series.append((rec["t"], d))
        if self.sc_init_inside is None:
            self.sc_init_inside = d < tin
            self.sc_inside = d < tout and self.sc_init_inside
            self._sc_skip = self.sc_inside
            return
        if self.sc_inside:
            if not self._sc_skip and self.sc_visits:
                v = self.sc_visits[-1]
                if d < v[2]:
                    v[1], v[2] = rec["t"], d
            if d > tout:
                self.sc_inside = False
                self._sc_skip = False
        else:
            if d < tin:
                self.sc_inside = True
                self._sc_skip = False
                self.sc_visits.append([rec["t"], rec["t"], d, rec["video"]])

    def _sc_interval(self):
        times = [v[1] for v in self.sc_visits]
        if len(times) >= 2:
            ints = np.diff(times)
            return float(np.mean(ints[-2:])), "measured between visits"
        if len(times) == 1 and self.sc_series:
            tv = times[0]
            after = [(t, d) for t, d in self.sc_series if t > tv]
            if len(after) >= 5:
                ds = np.array([d for _, d in after])
                i = int(np.argmax(ds))
                if i < len(ds) - 3 and ds[-1] < ds[i] - 0.01 * (1 if self.sc_mode == "xyz" else 300):
                    return 2.0 * (after[i][0] - tv), "2 x (visit -> turning point)"
            before = [(t, d) for t, d in self.sc_series if t <= tv]
            if before:
                ds = np.array([d for _, d in before])
                i = int(np.argmax(ds))
                dt = tv - before[i][0]
                if dt > 5:
                    return 2.0 * dt, "2 x (turning point/start -> first visit)"
        return None, None

    # Unmask -------------------------------------------------------------------
    def _near_cont(self, objs, pos, xy_only=True):
        best, bd = None, 1e18
        for o in self._ids("container"):
            v = objs.get(o)
            p = v[0] if v is not None and v[0] is not None else (self.last.get(o) or {}).get("xyz")
            if p is None:
                continue
            dd = float(np.linalg.norm((p - pos)[:2] if xy_only else (p - pos)))
            if dd < bd:
                best, bd = o, dd
        return best

    def _um_frame(self, rec):
        objs = rec["objs"]
        for c in self._ids("cube"):
            vis = c in objs and objs[c][0] is not None
            prev = self.um_prev_vis.get(c, False)
            if vis:
                pos = objs[c][0]
                self.um_lastpos[c] = pos.copy()
                if not prev and not rec["video"] and self.exe and len(self.exe) > 1:
                    k = self._near_cont(objs, pos)
                    if k is not None:
                        self.revealed[k] = c
            elif prev and rec["video"] and c in self.um_lastpos:
                k = self._near_cont(objs, self.um_lastpos[c])
                if k is not None:
                    self.um_hider[c] = k
            self.um_prev_vis[c] = vis

    # ------------------------------------------------------------------ decisions
    def set_menu(self, menu):
        self.menu = list(menu or [])

    def note_segment(self, segment):
        pass

    def chose(self, command, menu):
        if menu:
            self.menu = list(menu)
        self.decisions += 1
        lab, pt, act = None, None, ""
        if isinstance(command, dict):
            lab = command.get("choice")
            pt = command.get("point")
            for it in self.menu:
                if str(it.get("label")) == str(lab):
                    act = str(it.get("action", ""))
        self.hist.append({"label": lab, "point": pt, "action": act.lower(), "result": None,
                          "status": None, "frames": [], "n": self.decisions})

    def executed(self, result, status):
        if self.hist:
            self.hist[-1]["result"] = str(result)
            self.hist[-1]["status"] = str(status)

    # ------------------------------------------------------------------ text
    def text(self):
        out = [f"[MEMORY] task={self.task}; decisions made so far: {self.decisions}/50; current t={self.t_now}"]
        try:
            fn = {"StopCube": self._t_stop, "SwingXtimes": self._t_swing, "VideoUnmaskSwap": self._t_unmask,
                  "VideoRepick": self._t_repick, "RouteStick": self._t_route}.get(self.task)
            if fn:
                out += fn()
        except Exception as e:
            out.append(f"(analysis error: {type(e).__name__}: {e})")
        out.append("Command history (latest last):")
        for h in self.hist[-8:]:
            dur = ""
            if h["frames"]:
                dur = f", {h['frames'][-1]['t'] - h['frames'][0]['t'] + 1} steps"
            out.append(f"  #{h['n']}: {h['label']} '{h['action']}' point={h['point']} -> {h['result']}{dur}")
        s = "\n".join(out)
        return s[:7900]

    def _okhist(self, *kws):
        return [h for h in self.hist if _ok(h) and all(k in h["action"] for k in kws)]

    # StopCube ---------------------------------------------------------------
    def _t_stop(self):
        N = self._goal_ord()
        L = [f"Goal: press the button so the cube stops on its visit number {N} to the target."]
        vis = self.sc_visits
        c = len(vis)
        L.append(f"Visits counted so far: {c}" +
                 (" [times: " + ", ".join(str(v[1]) for v in vis) + "]" if vis else ""))
        if self.sc_init_inside:
            L.append("(cube started on the target; not counted as a visit)")
        if self.sc_dnow is not None:
            unit = "m" if self.sc_mode == "xyz" else "px"
            L.append(f"Cube-target distance now: {self.sc_dnow:.3f} {unit}; cube {'ON' if self.sc_inside else 'off'} target.")
        statics = [h for h in self._okhist("static") if h["frames"] and not _noop(h)]
        S = 100.0
        if statics:
            S = float(max(h["frames"][-1]["t"] - h["frames"][0]["t"] + 1 for h in statics))
            L.append(f"One 'remain static' lasts up to ~{S:.0f} steps.")
        P = float(np.median(_SC_PRESS)) if _SC_PRESS else 20.0
        preps = [h for h in self.hist if _ok(h) and ("prepare" in h["action"] or "top of the button" in h["action"])]
        prep_durs = list(_SC_PREP2)
        for h in preps[1:]:
            if h["frames"]:
                prep_durs.append(h["frames"][-1]["t"] - h["frames"][0]["t"] + 1)
        Da = float(np.max(prep_durs)) if prep_durs else None
        tol = 8.0
        last = self.hist[-1] if self.hist else None
        last_noop = last is not None and ("static" in last["action"] or "prepare" in last["action"]) and _noop(last)
        prepared = bool(preps)
        interval, how = self._sc_interval()
        pred = None
        if interval is not None and c >= 1 and self.t_now is not None and c < N:
            pred = vis[-1][1] + (N - c) * interval
            L.append(f"Time between visits ~{interval:.0f} steps ({how}); predicted visit #{N} at t~{pred:.0f} "
                     f"(in {pred - self.t_now:.0f} steps). Press needs ~{P:.0f} steps to stop the cube.")
        pl, sl, bl = self._lab("prepare"), self._lab("static"), self._lab("press")
        if c > N or (c == N and not self.sc_inside):
            rec = f"Visit #{N} already passed; press {bl} now."
        elif c == N and self.sc_inside:
            rec = f"Cube is on the target for visit #{N} NOW -> press {bl} immediately."
        elif not prepared:
            rec = f"First choose {pl} (move above the button)."
        elif last_noop:
            rec = f"The last waiting command returned no_op: press {bl} NOW."
        elif pred is None:
            rec = f"Choose {sl} to keep observing."
        else:
            tau = pred - self.t_now
            if tau - S >= P - tol:
                rec = f"Visit #{N} is due in ~{tau:.0f} steps -> choose {sl} (wait)."
            elif tau - P <= tol:
                rec = f"Visit #{N} is due in ~{tau:.0f} steps (press takes ~{P:.0f}) -> press {bl} NOW."
            elif Da is None or tau - Da >= P - tol:
                rec = (f"Visit #{N} is due in ~{tau:.0f} steps: pressing now would stop the cube too early, and "
                       f"'remain static' (~{S:.0f} steps) would overshoot. Choose {pl} again as a SHORT wait "
                       f"(the arm is already above the button), then press.")
            else:
                rec = f"Visit #{N} is due in ~{tau:.0f} steps; no shorter wait is available -> press {bl} NOW."
        L.append("RECOMMENDATION: " + rec)
        return L

    # Swing --------------------------------------------------------------------
    def _t_swing(self):
        N = self._goal_count()
        m = re.search(r"pick up the (\w+) cube", self.goal.lower())
        color = m.group(1) if m else None
        cube = self._cube_by_color(color) if color else None
        if cube is None:
            cubes = self._ids("cube")
            cube = cubes[0] if cubes else None
        tg = [o for o in self._ids("target") if "button" not in o.lower()]
        right = left = None
        if len(tg) >= 2:
            ys = []
            for o in tg:
                r = self.last.get(o, {})
                if r.get("xyz") is not None:
                    ys.append((float(r["xyz"][1]), o))
            if len(ys) >= 2:
                ys.sort()
                right, left = ys[0][1], ys[-1][1]
            else:
                us = []
                for o in tg:
                    r = self.last.get(o, {})
                    us.append((float(r["uv"][0]) if r.get("uv") is not None else 0.0, o))
                us.sort()
                right, left = us[0][1], us[-1][1]
        L = [f"Goal: pick {color} cube, then (right-side target -> left-side target) x{N}, then put the cube down and press the button."]
        L.append("NOTE: 'right-side'/'left-side' are from the ROBOT's point of view. The camera faces the robot, so the "
                 "RIGHT-side target is on the LEFT of the image (smaller x column) and the LEFT-side target is on the image right.")
        L.append(f"Cube {cube} at {self._pt(cube)}. RIGHT-side target = {right} at point {self._pt(right) if right else None}; "
                 f"LEFT-side target = {left} at point {self._pt(left) if left else None}.")
        picked, put, pressed, moves = False, False, False, []
        for h in self.hist:
            if not _ok(h):
                continue
            a = h["action"]
            if "pick" in a:
                picked = True
                put = False
            elif "top of the target" in a or "move to" in a:
                o = self._nearest_px(h["point"], "target")
                moves.append("R" if o == right else ("L" if o == left else "?"))
            elif "put" in a or "table" in a:
                put = True
            elif "press" in a:
                pressed = True
        sw, expect = 0, "R"
        for mv in moves:
            if mv == "R":
                expect = "L"
            elif mv == "L" and expect == "L":
                sw += 1
                expect = "R"
        L.append(f"Progress: picked={picked}, target moves so far={''.join(moves) or '-'} (R=right-side, L=left-side), "
                 f"completed swings={sw}/{N}, put down={put}, pressed={pressed}.")
        L.append("Any extra or wrong-order move makes the task fail; follow NEXT exactly.")
        if not picked:
            rec = f"choose {self._lab('pick')} with point {self._pt(cube)} (pick the {color} cube)"
        elif sw < N:
            if expect == "L":
                rec = f"choose {self._lab('top')} with point {self._pt(left)} (LEFT-side target)"
            else:
                rec = f"choose {self._lab('top')} with point {self._pt(right)} (RIGHT-side target)"
        elif not put:
            rec = f"choose {self._lab('table')} (put the cube on the table)"
        elif not pressed:
            rec = f"choose {self._lab('press')} (press the button)"
        else:
            rec = "task sequence complete"
        L.append("NEXT: " + rec + f" [swing {min(sw + 1, N)} of {N}].")
        return L

    # Unmask -------------------------------------------------------------------
    def _t_unmask(self):
        colors = re.findall(r"hiding the (\w+) cube", self.goal.lower())
        L = [f"Goal: pick containers hiding: {colors} (in this order)."]
        picked = []
        for h in self.hist:
            if _ok(h) and "pick" in h["action"]:
                picked.append(self._nearest_px(h["point"], "container"))
        puts = len(self._okhist("put"))
        if self.revealed:
            L.append("Seen during execution: " + ", ".join(f"{k} hid {self._color_of(v) or v}" for k, v in self.revealed.items()))
        answers = []
        for col in colors:
            cube = self._cube_by_color(col)
            best, info = None, ""
            for k, v in self.revealed.items():
                if v == cube:
                    best, info = k, "revealed"
            if best is None and self.kbs is not None and cube is not None:
                try:
                    dist = self.kbs.believe_inside(cube)
                    probs = sorted(((p, k) for k, p in dist.probs.items() if k is not None), reverse=True)
                    probs = [(p, k) for p, k in probs if k not in self.revealed or self.revealed[k] == cube]
                    if probs:
                        best = probs[0][1]
                        info = "KB belief " + ", ".join(f"{k}:{p:.2f}" for p, k in probs[:3])
                except Exception:
                    pass
            fb = self.um_hider.get(cube)
            if best is None:
                best, info = fb, "seen covered in video"
            elif fb is not None and fb != best:
                info += f"; video-tracking alternative: {fb}"
            answers.append(best)
            L.append(f"{col} cube ({cube}) -> container {best} now at {self._pt(best) if best else None} [{info}]")
        L.append(f"Progress: containers picked={picked}, put-downs={puts}.")
        p = len(picked)
        if p > puts and p < len(colors):
            rec = f"{self._lab('put')} put down the container"
        elif p < len(colors):
            tgt = answers[p]
            if tgt in picked:
                others = [c for c in self._ids("container") if c not in picked]
                tgt = others[0] if others else tgt
            rec = f"{self._lab('pick')} pick container {tgt} at point {self._pt(tgt)} (hides {colors[p]})"
        else:
            rec = "all required containers picked; task should be complete"
        L.append("NEXT: " + rec)
        return L

    # Repick -------------------------------------------------------------------
    def _t_repick(self):
        N = self._goal_count()
        best, br = None, -1.0
        for o, z0 in self.rp_z0.items():
            r = self.rp_zmax[o] - z0
            if r > br:
                best, br = o, r
        how = f"rose {br:.3f} m in video"
        if best is None or br < 0.015:
            if self.rp_disp:
                best = max(self.rp_disp, key=lambda k: self.rp_disp[k])
                how = f"moved most in video ({self.rp_disp[best]:.3f} m)"
        L = [f"Goal: do {N} full pick-up-and-put-down cycle(s) of the cube picked in the video, and only THEN press the button."]
        L.append(f"Cube picked in the video: {best} ({self._color_of(best) or ''}; {how}); its current position: {self._pt(best) if best else None}")
        picks = [h for h in self._okhist("pick")]
        puts = len(self._okhist("put"))
        pressed = bool(self._okhist("press"))
        for h in picks:
            lifted = None
            rmax = 0.0
            fr = h["frames"]
            if fr:
                for o in self._ids("cube"):
                    zs = [f["objs"][o][0][2] for f in fr if o in f["objs"] and f["objs"][o][0] is not None]
                    if len(zs) > 1 and max(zs) - zs[0] > rmax:
                        rmax, lifted = max(zs) - zs[0], o
            if lifted is not None and rmax > 0.015 and lifted != best:
                L.append(f"WARNING: decision #{h['n']} lifted {lifted}, not {best}.")
        cycles = min(len(picks), puts)
        L.append(f"Progress: completed cycles={cycles}/{N} (picks={len(picks)}, put-downs={puts}), pressed={pressed}.")
        if len(picks) > puts:
            rec = f"{self._lab('put')} put it down"
        elif len(picks) < N:
            rec = (f"{self._lab('pick')} pick up {best} at point {self._pt(best)}. "
                   f"Only {cycles} of {N} cycles are done - pressing the button now would FAIL the task; "
                   f"do NOT choose {self._lab('press')} yet (the video's pick does not count).")
        elif not pressed:
            rec = f"{self._lab('press')} press the button to finish (all {N} cycles done)"
        else:
            rec = "done"
        L.append("NEXT: " + rec)
        return L

    # RouteStick ----------------------------------------------------------------
    def _stick_points(self):
        pts = []
        for o, r in self.last.items():
            x = r.get("xyz")
            if x is not None:
                pts.append((o, np.asarray(x[:2], float)))
        return pts

    def _rfeat(self, Q):
        dy = float(Q[-1, 1] - Q[0, 1])
        weak_dir = False
        if abs(dy) < 0.03:
            i = int(np.argmax(np.abs(Q[:, 1] - Q[0, 1])))
            dy2 = float(Q[i, 1] - Q[0, 1])
            weak_dir = True
            dirsign = np.sign(dy2) if abs(dy2) > 1e-4 else 0.0
        else:
            dirsign = np.sign(dy)
        X = Q[:, 0] - Q[0, 0]
        Y = Q[:, 1] - Q[0, 1]
        Xc = np.append(X, X[0])
        Yc = np.append(Y, Y[0])
        area = 0.5 * float(np.sum(Xc[:-1] * Yc[1:] - Xc[1:] * Yc[:-1]))
        # winding angle around the stick that is circled (largest |winding|), x-y plane, z up:
        # > 0 = counterclockwise seen from above, < 0 = clockwise
        wind, wobj = 0.0, None
        xy = Q[:, :2]
        for o, c in self._stick_points():
            if np.linalg.norm(xy[0] - c) < 0.025 or np.linalg.norm(xy[-1] - c) < 0.025:
                continue
            v = xy - c
            if np.min(np.linalg.norm(v, axis=1)) < 0.005:
                continue
            ang = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
            w = float(ang[-1] - ang[0])
            if abs(w) > abs(wind):
                wind, wobj = w, o
        if abs(wind) > 1.5:
            feat, src = wind, "winding"
        else:
            feat, src = area * 1e3, "area"
        return dy, dirsign, weak_dir, area, wind, wobj, feat, src

    def _segments(self, P):
        if len(P) < 5:
            return []
        sp = np.linalg.norm(np.diff(P, axis=0), axis=1)
        ref = float(np.percentile(sp, 90))
        if ref <= 1e-7:
            return []
        mv = sp > 0.15 * ref
        n = len(mv)
        runs, i = [], 0
        while i < n:
            j = i
            while j < n and mv[j] == mv[i]:
                j += 1
            runs.append([bool(mv[i]), i, j])
            i = j
        for k in range(1, len(runs) - 1):
            if not runs[k][0] and runs[k][2] - runs[k][1] < 3:
                runs[k][0] = True
        segs, cur = [], None
        for m, s, e in runs:
            if m:
                cur = [s, e] if cur is None else [cur[0], e]
            elif cur is not None:
                segs.append(cur)
                cur = None
        if cur is not None:
            segs.append(cur)
        lens = [float(np.sum(sp[s:e])) for s, e in segs]
        if not lens:
            return []
        mx = max(lens)
        return [(s, e + 1) for (s, e), l in zip(segs, lens) if l >= 0.2 * mx]

    def _t_route(self):
        ex = [h for h in self.hist if _ok(h) and not _noop(h) and h["frames"] and ("left" in h["action"] or "right" in h["action"])]
        ls, cs, durs = [], [], []
        for h in ex:
            P = np.array([f["ee"] for f in h["frames"]])
            if len(P) < 3:
                continue
            durs.append(len(P))
            dy, ds, weak, area, wind, wobj, feat, src = self._rfeat(P)
            a = h["action"]
            isl = "left" in a
            iscw = "clockwise" in a and "counterclockwise" not in a and "counter-clockwise" not in a
            if ds != 0 and not weak:
                ls.append(ds * (1 if isl else -1))
            if abs(feat) > 0.5:
                cs.append(np.sign(feat) * (1 if iscw else -1))
        left_sign = (1 if sum(ls) >= 0 else -1) if ls else 1
        cw_sign = (1 if sum(cs) > 0 else -1) if cs else -1
        L = ["Direction convention (" + ("learned from executed moves" if (ls and cs) else "prior")
             + f"): 'left' = world {'+' if left_sign > 0 else '-'}y; 'clockwise' = path winding "
             f"{'clockwise' if cw_sign < 0 else 'counterclockwise'} around the circled stick, seen from above."]
        P = np.array([f["ee"] for f in self.vid]) if self.vid else np.zeros((0, 3))
        T = len(P)
        dur = float(np.median(durs)) if durs else 50.0
        moves = []
        if T >= 5:
            n = max(1, int(round(T / dur)))
            segs = self._segments(P)
            if len(segs) != n:
                b = np.linspace(0, T, n + 1).round().astype(int)
                segs = [(int(b[i]), int(min(T, b[i + 1] + 1))) for i in range(n)]
            for s, e in segs:
                Q = P[s:e]
                if len(Q) < 3:
                    continue
                path = float(np.sum(np.linalg.norm(np.diff(Q, axis=0), axis=1)))
                if path < 0.02:
                    continue
                dy, ds, weak, area, wind, wobj, feat, src = self._rfeat(Q)
                isl = ds == left_sign
                iscw = np.sign(feat) == cw_sign
                want = ("left" if isl else "right", "clockwise" if iscw else "counterclockwise")
                lab = None
                for it in self.menu:
                    a = str(it.get("action", "")).lower()
                    ccw = "counterclockwise" in a or "counter-clockwise" in a
                    if want[0] in a and ((want[1] == "clockwise") == (not ccw)):
                        lab = it.get("label")
                disagree = abs(wind) > 1.5 and abs(area) > 5e-4 and np.sign(wind) != np.sign(area)
                moves.append((want, lab, dy, area, wind, wobj, src, weak or abs(feat) < 0.5, disagree))
        done = len(ex)
        if moves:
            seq = " -> ".join(str(m[1]) for m in moves)
            L.append(f"Option sequence decoded from the video ({len(moves)} moves): {seq}. Moves executed so far: {done}.")
        if done < len(moves):
            w, lab = moves[done][0], moves[done][1]
            L.append(f"MANDATORY NEXT CHOICE: '{lab}' ({w[0]} target, {w[1]}) = video move {done + 1} of {len(moves)}. "
                     "It was decoded from the recorded 3D trajectory; do NOT substitute your own reading of the video.")
        elif moves:
            L.append("All demonstrated moves have been executed.")
        L.append("Details:")
        for i, (w, lab, dy, area, wind, wobj, src, weak, dis) in enumerate(moves):
            L.append(f"  move {i + 1}: {w[0]}, {w[1]} -> option {lab} (dy={dy:+.3f} m, winding={math.degrees(wind):+.0f} deg "
                     f"around {wobj}, area={area * 1e4:+.1f} cm2, used {src}{', uncertain' if weak else ''}"
                     f"{', area disagrees' if dis else ''})")
        return L
