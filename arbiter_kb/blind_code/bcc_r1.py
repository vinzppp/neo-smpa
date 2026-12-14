import re
import math
import numpy as np

try:
    from arbiter_kb.systems.arbiter_kb import ArbiterKBSystem
except Exception:  # pragma: no cover
    ArbiterKBSystem = None

WORDS = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
       "eighth": 8, "ninth": 9, "tenth": 10}

PRESS_LEAD = 8          # assumed steps between issuing the press and the cube stopping
ROUTE_MOVE_LEN = 50     # timesteps per RouteStick move (observed)


def _num(w, default=1):
    if w is None:
        return default
    w = w.lower()
    if w.isdigit():
        return int(w)
    return WORDS.get(w, ORD.get(w, default))


def _failed(result, status):
    s = f"{result} {status}".lower()
    return any(k in s for k in ("error", "fail", "invalid", "exception", "cannot", "can't"))


def _kind_of(action):
    a = (action or "").lower()
    if "prepare" in a:
        return "prep"
    if "remain static" in a or "static" in a:
        return "wait"
    if "press" in a:
        return "press"
    if "pick up" in a or "pick" in a:
        return "pick"
    if "put" in a:
        return "put"
    if "circling" in a or "nearest" in a:
        return "route"
    if "move to the top" in a or "move" in a:
        return "move"
    return "other"


DEFAULT_MENUS = {
    "SwingXtimes": [("a", "pick up the cube"), ("b", "move to the top of the target"),
                    ("c", "put the cube on the table"), ("d", "press the button")],
    "VideoUnmaskSwap": [("a", "pick up the container"), ("b", "put down the container")],
    "StopCube": [("a", "move to the top of the button to prepare"), ("b", "remain static"),
                 ("c", "press button to stop the cube")],
    "VideoRepick": [("a", "pick up the cube"), ("b", "put it down"), ("c", "press the button to finish")],
    "RouteStick": [("a", "move to the nearest left target by circling around the stick clockwise"),
                   ("b", "move to the nearest right target by circling around the stick clockwise"),
                   ("c", "move to the nearest left target by circling around the stick counterclockwise"),
                   ("d", "move to the nearest right target by circling around the stick counterclockwise")],
}


class MemoryModule:
    def __init__(self, params, task: str):
        self.params = params
        self.task = task
        self.meta = None
        self._init_state()

    # ------------------------------------------------------------------ state
    def _init_state(self):
        self.video = []
        self.exe = []
        self.hist = []
        self.menu = []
        self.cls_of = {}
        self.attr = {}
        self.uv_exec = {}
        self.uv_any = {}
        self.uv_video_first = {}
        self.last_xyz = {}
        self.kb = None
        self.kb_err = None
        self.segment = ""
        self.goal = ""
        self.n_text = 0
        self.N = 1
        self.color = None
        self.colors = []

    def reset(self, meta) -> None:
        self._init_state()
        self.meta = meta
        self.goal = (getattr(meta, "task_goal", "") or "").strip()
        for item in (getattr(meta, "objects", None) or []):
            try:
                oid, cls, attrs = item
                self.cls_of[oid] = cls
                self.attr[oid] = dict(attrs or {})
            except Exception:
                pass
        g = self.goal.lower()
        if self.task == "SwingXtimes":
            m = re.search(r"pick up the (\w+) cube", g)
            self.color = m.group(1) if m else None
            m = re.search(r"(\w+) times", g)
            self.N = _num(m.group(1)) if m else 1
        elif self.task == "VideoUnmaskSwap":
            self.colors = re.findall(r"hiding the (\w+) cube", g)
        elif self.task == "StopCube":
            m = re.search(r"for the (\w+) time", g) or re.search(r"on its (\w+) visit", g)
            self.N = _num(m.group(1)) if m else 1
        elif self.task == "VideoRepick":
            m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+times", g)
            if m:
                self.N = _num(m.group(1))
            elif "twice" in g:
                self.N = 2
            else:
                self.N = 1
        if self.task == "VideoUnmaskSwap" and ArbiterKBSystem is not None:
            try:
                self.kb = ArbiterKBSystem(self.params)
                self.kb.reset(meta)
            except Exception as e:
                self.kb = None
                self.kb_err = repr(e)[:120]

    def feed(self, frames) -> None:
        for f in frames or []:
            if getattr(f, "is_video", False):
                self.video.append(f)
            else:
                self.exe.append(f)
            for oid, o in (f.objects or {}).items():
                if oid not in self.cls_of:
                    self.cls_of[oid] = o.cls
                if not o.visible:
                    continue
                if o.uv is not None:
                    uv = (float(o.uv[0]), float(o.uv[1]))
                    self.uv_any[oid] = uv
                    if not f.is_video:
                        self.uv_exec[oid] = uv
                    elif oid not in self.uv_video_first:
                        self.uv_video_first[oid] = uv
                if o.xyz is not None:
                    self.last_xyz[oid] = (np.asarray(o.xyz, dtype=float), f.t, f.is_video)
            if self.kb is not None:
                try:
                    self.kb.step(f)
                except Exception as e:
                    self.kb_err = repr(e)[:120]
                    self.kb = None

    def set_menu(self, menu) -> None:
        self.menu = list(menu or [])

    def note_segment(self, segment: str) -> None:
        self.segment = segment or ""

    def chose(self, command, menu) -> None:
        if not command:
            return
        menu = menu or self.menu
        ch = str(command.get("choice", "")).strip()
        action = ""
        for it in menu or []:
            if str(it.get("label", "")).strip().lower() == ch.lower():
                action = it.get("action", "")
                break
        if not action:
            for it in menu or []:
                if ch and ch.lower() in str(it.get("action", "")).lower():
                    action = it.get("action", "")
                    ch = it.get("label", ch)
                    break
        if not action:
            for lab, act in DEFAULT_MENUS.get(self.task, []):
                if lab == ch.lower():
                    action = act
        pt = command.get("point")
        try:
            pt = [float(pt[0]), float(pt[1])] if pt is not None else None
        except Exception:
            pt = None
        self.hist.append({"choice": ch, "action": action, "kind": _kind_of(action),
                          "point": pt, "start": len(self.exe), "ok": None, "result": ""})

    def executed(self, result: str, status: str) -> None:
        if self.hist and self.hist[-1]["ok"] is None:
            self.hist[-1]["ok"] = not _failed(result, status)
            self.hist[-1]["result"] = str(result)[:80]

    # ---------------------------------------------------------------- helpers
    def _label(self, kind, want=None):
        items = [(str(it.get("label", "")), str(it.get("action", ""))) for it in self.menu] \
            or DEFAULT_MENUS.get(self.task, [])
        for lab, act in items:
            if _kind_of(act) == kind and (want is None or want(act.lower())):
                return lab
        return "?"

    def _window(self, i):
        s = self.hist[i]["start"]
        e = self.hist[i + 1]["start"] if i + 1 < len(self.hist) else len(self.exe)
        return self.exe[s:e]

    def _project(self, xyz, t):
        m = self.meta
        if m is None or m.K is None or m.E is None:
            return None
        try:
            E = np.asarray(m.E)
            idx = int(min(max(t, 0), len(E) - 1))
            pc = E[idx] @ np.array([xyz[0], xyz[1], xyz[2], 1.0])
            if pc[2] <= 1e-6:
                return None
            q = np.asarray(m.K) @ pc
            return (float(q[0] / q[2]), float(q[1] / q[2]))
        except Exception:
            return None

    def _pix(self, oid):
        uv = self.uv_exec.get(oid)
        if uv is None and oid in self.last_xyz:
            x, t, _ = self.last_xyz[oid]
            uv = self._project(x, t)
        if uv is None:
            uv = self.uv_any.get(oid)
        if uv is None:
            return None
        return [int(round(uv[1])), int(round(uv[0]))]

    def _ids(self, cls):
        return sorted(o for o, c in self.cls_of.items() if c == cls)

    def _xyz(self, oid):
        v = self.last_xyz.get(oid)
        return None if v is None else v[0]

    def _nearest_by_pix(self, pt, ids):
        best, bd = None, 1e18
        if pt is None:
            return None
        for oid in ids:
            p = self._pix(oid)
            if p is None:
                continue
            d = (p[0] - pt[0]) ** 2 + (p[1] - pt[1]) ** 2
            if d < bd:
                best, bd = oid, d
        return best

    def _cube_by_color(self, color):
        cubes = self._ids("cube")
        if color:
            for oid in cubes:
                if str(self.attr.get(oid, {}).get("color", "")).lower() == color.lower():
                    return oid
            for oid in cubes:
                if color.lower() in oid.lower():
                    return oid
        return cubes[0] if cubes else None

    def _obj_z_series(self, frames, oid):
        out = []
        for f in frames:
            o = f.objects.get(oid)
            if o is not None and o.visible and o.xyz is not None:
                out.append(float(o.xyz[2]))
        return out

    def _first_z(self, oid):
        for fr in (self.exe, self.video):
            z = self._obj_z_series(fr[:50], oid)
            if z:
                return min(z)
        return None

    def _lifted_after(self, i, oid):
        w = self._window(i)
        z0 = self._first_z(oid)
        if not w or z0 is None:
            return None
        zs = self._obj_z_series(w[-max(3, len(w) // 4):], oid)
        if not zs:
            return None
        return zs[-1] > z0 + 0.02

    def _held_now(self, oid):
        if not self.exe or oid not in self.last_xyz:
            return None
        f = self.exe[-1]
        o = f.objects.get(oid)
        z0 = self._first_z(oid)
        if o is None or not o.visible or o.xyz is None or z0 is None:
            return None
        x = np.asarray(o.xyz, float)
        near = np.linalg.norm(x - np.asarray(f.ee_xyz, float)) < 0.08
        return bool(near and x[2] > z0 + 0.025)

    def _ok(self, h):
        return h["ok"] is not False

    # ------------------------------------------------------------------- text
    def text(self) -> str:
        self.n_text += 1
        head = [f"MEMORY ({self.task}); goal: {self.goal}"]
        body = []
        try:
            fn = {"SwingXtimes": self._swing, "VideoUnmaskSwap": self._unmask, "StopCube": self._stop,
                  "VideoRepick": self._repick, "RouteStick": self._route}.get(self.task)
            if fn is not None:
                body = fn()
        except Exception as e:
            body = [f"(memory analysis error: {repr(e)[:150]})"]
        nxt = [l for l in body if l.startswith("NEXT")]
        rest = [l for l in body if not l.startswith("NEXT")]
        lines = head + nxt + rest
        if self.hist:
            hs = []
            for h in self.hist[-8:]:
                st = "ok" if h["ok"] else ("FAILED" if h["ok"] is False else "?")
                p = "" if h["point"] is None else f"@[{int(h['point'][0])},{int(h['point'][1])}]"
                hs.append(f"{h['choice']}{p}({h['kind']},{st})")
            lines.append(f"Commands so far ({len(self.hist)}): " + " ".join(hs))
        lines.append("Points are [y, x] = [row, column] pixels in the front image.")
        return "\n".join(lines)[:7900]

    def _fmt(self, p):
        return "null" if p is None else f"[{p[0]}, {p[1]}]"

    # ---------------------------------------------------------- SwingXtimes
    def _swing(self):
        L = []
        cube = self._cube_by_color(self.color)
        tg = [t for t in self._ids("target") if self._xyz(t) is not None]
        right = left = None
        if len(tg) >= 2:
            tg_sorted = sorted(tg, key=lambda t: self._xyz(t)[1])
            right, left = tg_sorted[0], tg_sorted[-1]
        elif len(tg) == 1:
            right = left = tg[0]
        plan = [("pick", cube)]
        for _ in range(self.N):
            plan += [("move", "R"), ("move", "L")]
        plan += [("put", None), ("press", None)]
        ptr = 0
        for i, h in enumerate(self.hist):
            if ptr >= len(plan) or not self._ok(h):
                continue
            k, arg = plan[ptr]
            if h["kind"] != k:
                if h["kind"] == "put" and k == "move":
                    L.append("Warning: cube was put down before the swings were finished.")
                continue
            if k == "pick":
                if cube and self._lifted_after(i, cube) is False:
                    continue
            if k == "move" and h["point"] is not None and right and left and right != left:
                hit = self._nearest_by_pix(h["point"], [right, left])
                want = right if arg == "R" else left
                if hit is not None and hit != want:
                    continue
            ptr += 1
        L.append(f"Parsed: cube color={self.color} (id {cube}), back-and-forth repeats N={self.N}.")
        L.append(f"RIGHT-side target = {right} at pixel {self._fmt(self._pix(right) if right else None)}; "
                 f"LEFT-side target = {left} at pixel {self._fmt(self._pix(left) if left else None)}; "
                 f"cube at {self._fmt(self._pix(cube) if cube else None)}.")
        L.append("Full plan: pick cube -> (right target, left target) x N -> put cube on table -> press button.")
        done_sw = sum(1 for k in plan[:ptr] if k[0] == "move") // 2
        L.append(f"Progress: {ptr}/{len(plan)} steps done; completed swings (right+left) = {done_sw} of {self.N}.")
        held = self._held_now(cube) if cube else None
        L.append(f"Cube held now: {'unknown' if held is None else ('yes' if held else 'no')}.")
        if ptr >= len(plan):
            L.append("All steps done (button pressed). If the episode is still running, press the button again: "
                     f"choose '{self._label('press')}'.")
            return L
        k, arg = plan[ptr]
        if k == "move" and held is False and ptr > 0:
            L.append(f"NEXT: cube seems not held -> re-pick it: choose '{self._label('pick')}' point {self._fmt(self._pix(cube))}.")
            return L
        if k == "pick":
            L.append(f"NEXT: choose '{self._label('pick')}' with point {self._fmt(self._pix(cube))} (the {self.color} cube).")
        elif k == "move":
            t = right if arg == "R" else left
            side = "RIGHT" if arg == "R" else "LEFT"
            L.append(f"NEXT: choose '{self._label('move')}' with point {self._fmt(self._pix(t) if t else None)} "
                     f"({side}-side target, swing {done_sw + 1} of {self.N}).")
        elif k == "put":
            L.append(f"NEXT: choose '{self._label('put')}' (point null) - all {self.N} swings are done.")
        else:
            L.append(f"NEXT: choose '{self._label('press')}' (point null) to finish.")
        return L

    # ------------------------------------------------------ VideoUnmaskSwap
    def _unmask(self):
        L = []
        conts = self._ids("container")
        cube_ids = [self._cube_by_color(c) for c in self.colors] or self._ids("cube")[:1]
        fb = {}
        for cid in cube_ids:
            if cid is None:
                continue
            for f in reversed(self.video):
                o = f.objects.get(cid)
                if o is None or not o.visible or o.xyz is None:
                    continue
                best, bd = None, 1e9
                for k in conts:
                    c = f.objects.get(k)
                    if c is not None and c.visible and c.xyz is not None:
                        d = float(np.linalg.norm(np.asarray(c.xyz)[:2] - np.asarray(o.xyz)[:2]))
                        if d < bd:
                            best, bd = k, d
                fb[cid] = best
                break
        answers = []
        used = set()
        firstpick = None
        for h in self.hist:
            if h["kind"] == "pick" and self._ok(h) and h["point"] is not None:
                firstpick = self._nearest_by_pix(h["point"], conts)
                break
        for n, cid in enumerate(cube_ids):
            ans, p, dd = None, None, None
            if self.kb is not None and cid is not None:
                try:
                    dist = self.kb.believe_inside(cid)
                    dd = {k: v for k, v in dist.as_dict().items()}
                    order = sorted(((v, k) for k, v in dist.probs.items() if k is not None), reverse=True)
                    excl = set(used)
                    if n > 0 and firstpick:
                        excl.add(firstpick)
                    for v, k in order:
                        if k not in excl:
                            ans, p = k, v
                            break
                except Exception as e:
                    self.kb_err = repr(e)[:120]
            if ans is None:
                ans = fb.get(cid)
            if ans:
                used.add(ans)
            answers.append(ans)
            color = self.colors[n] if n < len(self.colors) else "?"
            ps = f" (belief {p:.2f})" if p is not None else ""
            alt = f"; simple tracking says {fb.get(cid)}" if fb.get(cid) and fb.get(cid) != ans else ""
            L.append(f"The {color} cube ({cid}) is hidden under container {ans}{ps} at pixel "
                     f"{self._fmt(self._pix(ans) if ans else None)}{alt}.")
            if dd:
                L.append("   belief: " + ", ".join(f"{k}:{v:.2f}" for k, v in sorted(dd.items(), key=lambda x: -x[1])[:4]))
        L.append("Containers now: " + ", ".join(f"{c}@{self._fmt(self._pix(c))}" for c in conts))
        if self.kb_err:
            L.append(f"(tracker note: {self.kb_err})")
        plan = []
        for n in range(len(answers)):
            plan += [("pick", n), ("put", n)]
        ptr = 0
        for h in self.hist:
            if ptr < len(plan) and self._ok(h) and h["kind"] == plan[ptr][0]:
                ptr += 1
        L.append(f"Progress: {ptr}/{len(plan)} (plan: pick container of cube 1, put it down"
                 + (", pick container of cube 2, put it down)." if len(answers) > 1 else ")."))
        if ptr >= len(plan):
            L.append("Plan finished.")
        else:
            k, n = plan[ptr]
            if k == "pick":
                a = answers[n]
                L.append(f"NEXT: choose '{self._label('pick')}' with point {self._fmt(self._pix(a) if a else None)} "
                         f"(container hiding the {self.colors[n] if n < len(self.colors) else '?'} cube).")
            else:
                L.append(f"NEXT: choose '{self._label('put')}' (point null).")
        return L

    # ------------------------------------------------------------ StopCube
    def _stop(self):
        L = []
        a_prep, a_wait, a_press = self._label('prep'), self._label('wait'), self._label('press')
        cube = (self._ids("cube") or [None])[0]
        tgt = (self._ids("target") or [None])[0]
        L.append(f"Goal: stop the cube exactly at the target on visit #{self.N} (earlier or later = failure).")
        prep_idx = [i for i, h in enumerate(self.hist) if h["kind"] == "prep" and self._ok(h)]
        if not prep_idx:
            L.append(f"NEXT: choose '{a_prep}' (move above the button first).")
            return L
        # durations of commands
        wait_d, prep_d = [], []
        for i, h in enumerate(self.hist):
            n = len(self._window(i))
            h["dur"] = n
            if h["kind"] == "wait":
                wait_d.append(n)
            elif h["kind"] == "prep" and i != prep_idx[0]:
                prep_d.append(n)
        # cube-target distances
        ts, ds = [], []
        txyz = self._xyz(tgt) if tgt else None
        for f in self.exe:
            o = f.objects.get(cube) if cube else None
            tt = f.objects.get(tgt) if tgt else None
            tx = np.asarray(tt.xyz, float) if (tt is not None and tt.visible and tt.xyz is not None) else txyz
            if o is None or not o.visible or o.xyz is None or tx is None:
                continue
            ts.append(f.t)
            ds.append(float(np.linalg.norm(np.asarray(o.xyz, float)[:2] - tx[:2])))
        t_now = self.exe[-1].t if self.exe else 0
        visits = []
        arriving = False
        eta = None
        if ds:
            inside = False
            bt, bd = None, 1e9
            for t, d in zip(ts, ds):
                if not inside:
                    if d < 0.035:
                        inside, bt, bd = True, t, d
                else:
                    if d < bd:
                        bt, bd = t, d
                    if d > 0.05:
                        inside = False
                        visits.append(bt)
            if inside:
                if ds[-1] > bd + 0.004:
                    visits.append(bt)
                else:
                    arriving = True
            # approach eta
            if len(ds) >= 4:
                k = min(5, len(ds) - 1)
                dt = ts[-1] - ts[-1 - k]
                v = (ds[-1 - k] - ds[-1]) / max(dt, 1)
                if v > 1e-4:
                    eta = ds[-1] / v
        count = len(visits)
        L.append(f"Completed target visits so far: {count} at t={visits[-6:]}; now t={t_now}; "
                 + (f"cube-target distance {ds[-1]:.3f} m" if ds else "cube not visible")
                 + (" (cube is AT the target right now)" if arriving else "")
                 + (f"; cube approaching, reaches target in ~{eta:.0f} steps" if eta is not None and eta < 150 else "")
                 + ".")
        nz_wait = [d for d in wait_d if d > 0]
        Dw = nz_wait[-1] if nz_wait else None
        nz_prep = [d for d in prep_d if d > 0]
        Dp = nz_prep[-1] if nz_prep else None
        L.append(f"Durations: '{a_wait}' ~{Dw if Dw else 'unknown (~100?)'} steps; repeated '{a_prep}' "
                 f"~{Dp if Dp else ('0/no-op' if prep_d else 'untested')} steps; press needs ~{PRESS_LEAD} steps (assumed).")
        # no-op handling
        last = self.hist[-1] if self.hist else None
        if last is not None and last.get("dur", 1) == 0 and last["kind"] == "wait":
            if len(self.hist) >= 2 and self.hist[-2]["kind"] == "wait" and self.hist[-2].get("dur", 1) == 0:
                L.append(f"NEXT: '{a_wait}' does nothing (no_op, time not advancing). Choose '{a_prep}' instead.")
                return L
        if last is not None and last.get("dur", 1) == 0 and last["kind"] == "prep" and len(self.hist) >= 3 \
                and all(h.get("dur", 1) == 0 for h in self.hist[-3:]):
            L.append(f"NEXT: no command advances time any more; choose '{a_press}'.")
            return L
        if count >= self.N:
            L.append(f"NEXT: visit #{self.N} has already happened/passed - choose '{a_press}' NOW.")
            return L
        if arriving and count == self.N - 1:
            L.append(f"NEXT: the cube is at the target for visit #{self.N} right now - choose '{a_press}' NOW.")
            return L
        preds = []
        if count >= 2:
            diffs = [visits[j + 1] - visits[j] for j in range(count - 1)]
            pattern = diffs[-2:] if len(diffs) >= 2 else diffs[-1:]
            t = visits[-1]
            j = 0
            while len(preds) < 12:
                t += pattern[j % len(pattern)]
                preds.append(t)
                j += 1
            if preds and preds[0] < t_now - 5:
                preds = [p for p in preds if p >= t_now - 5]
            L.append(f"Visit interval(s) {pattern}; next predicted visits at t={preds[:4]}.")
        j = self.N - count  # how many visits from now
        tN = None
        if preds and j - 1 < len(preds):
            tN = preds[j - 1]
        elif j == 1 and eta is not None:
            tN = t_now + eta
        explore_prep = not prep_d
        if tN is None:
            if explore_prep and len(self.hist) >= 1 and self.hist[-1]["kind"] == "prep":
                L.append(f"NEXT: choose '{a_prep}' once more (already above button; this measures a short time step).")
            else:
                L.append(f"NEXT: choose '{a_wait}' to observe more visits (target visit #{self.N} still {j} visits away).")
            return L
        delta = tN - t_now
        L.append(f"Visit #{self.N} predicted at t~{tN:.0f}, i.e. in {delta:.0f} steps.")
        Dw_e = Dw if Dw else 100
        if explore_prep and delta > Dw_e + 40:
            L.append(f"NEXT: choose '{a_prep}' once (already above the button) to measure how many steps it takes "
                     f"(useful as a short wait for fine timing).")
            return L
        best = None
        mmax = 8 if (Dp and Dp > 0) else 0
        for k in range(0, 12):
            for m in range(0, mmax + 1):
                err = delta - PRESS_LEAD - k * Dw_e - m * (Dp or 0)
                if err < -25:
                    continue
                key = (abs(err), k + m)
                if best is None or key < best[0]:
                    best = (key, k, m, err)
        if best is None or (best[1] == 0 and best[2] == 0):
            L.append(f"NEXT: choose '{a_press}' NOW (press lands ~{delta - PRESS_LEAD:.0f} steps from the visit; best possible).")
            return L
        _, k, m, err = best
        plan = f"{k} x '{a_wait}' + {m} x '{a_prep}' then press (expected timing error {err:.0f} steps)"
        if k > 0:
            L.append(f"NEXT: choose '{a_wait}'. Plan: {plan}.")
        else:
            L.append(f"NEXT: choose '{a_prep}' (short wait, already above button). Plan: {plan}.")
        return L

    # ---------------------------------------------------------- VideoRepick
    def _repick(self):
        L = []
        cubes = self._ids("cube")
        picked, best = None, 0.0
        for c in cubes:
            zs = self._obj_z_series(self.video, c)
            if len(zs) >= 2:
                lift = max(zs) - min(zs[:5])
                if lift > best:
                    picked, best = c, lift
        if picked is None and self.video:
            best_m = 0.0
            for c in cubes:
                pts = [np.asarray(f.objects[c].xyz, float) for f in self.video
                       if c in f.objects and f.objects[c].visible and f.objects[c].xyz is not None]
                if len(pts) >= 2:
                    m = float(np.linalg.norm(pts[-1][:2] - pts[0][:2]))
                    if m > best_m:
                        picked, best_m = c, m
        cur = picked
        if picked is not None and picked not in self.uv_exec and self.exe:
            vx = self._xyz(picked)
            bd = 1e9
            for c in cubes:
                if c in self.uv_exec and self._xyz(c) is not None and vx is not None:
                    d = float(np.linalg.norm(self._xyz(c)[:2] - vx[:2]))
                    if d < bd:
                        cur, bd = c, d
        color = self.attr.get(picked, {}).get("color", "") if picked else ""
        curpix = self._pix(cur) if cur else None
        vfirst = self.uv_video_first.get(picked) if picked else None
        vp = None if vfirst is None else [int(round(vfirst[1])), int(round(vfirst[0]))]
        L.append(f"Video analysis (tracked by object identity): the cube picked up in the video is {picked}"
                 f"{(' (' + color + ')') if color else ''}, lifted {best:.3f} m. It is NOW at pixel {self._fmt(curpix)}.")
        if vp is not None and curpix is not None and abs(vp[0] - curpix[0]) + abs(vp[1] - curpix[1]) > 8:
            other = None
            bd = 1e9
            for c in cubes:
                if c == cur:
                    continue
                p = self._pix(c)
                if p is None:
                    continue
                d = abs(p[0] - vp[0]) + abs(p[1] - vp[1])
                if d < bd:
                    other, bd = c, d
            L.append(f"Note: at the start of the video it was at {self._fmt(vp)}; cubes have moved since. "
                     f"Use its CURRENT pixel {self._fmt(curpix)}"
                     + (f", not the cube now near the old spot ({other})." if other and bd < 10 else "."))
        plan = []
        for _ in range(self.N):
            plan += [("pick", None), ("put", None)]
        plan.append(("press", None))
        ptr = 0
        for i, h in enumerate(self.hist):
            if ptr >= len(plan) or not self._ok(h) or h["kind"] != plan[ptr][0]:
                continue
            if h["kind"] == "pick":
                if cur and h["point"] is not None:
                    hit = self._nearest_by_pix(h["point"], cubes)
                    if hit is not None and hit != cur:
                        L.append(f"Warning: an earlier pick took {hit}, not the target cube.")
                        continue
                if cur and self._lifted_after(i, cur) is False:
                    continue
            ptr += 1
        npick = sum(1 for k in plan[:ptr] if k[0] == "pick")
        nput = sum(1 for k in plan[:ptr] if k[0] == "put")
        L.append(f"Required pick+put cycles: {self.N}. Completed: {npick} picks, {nput} puts. "
                 f"Do NOT press the button before {self.N} full pick+put cycles are done.")
        if ptr >= len(plan):
            L.append("Done.")
            return L
        k = plan[ptr][0]
        if k == "pick":
            L.append(f"NEXT: choose '{self._label('pick')}' with point {self._fmt(curpix)} "
                     f"(pick #{npick + 1} of {self.N} of {picked}).")
        elif k == "put":
            L.append(f"NEXT: choose '{self._label('put')}' (point null) (put-down #{nput + 1} of {self.N}).")
        else:
            L.append(f"NEXT: all {self.N} cycles done - choose '{self._label('press')}' (point null) to finish.")
        return L

    # ----------------------------------------------------------- RouteStick
    def _sig(self, pts):
        pts = np.asarray(pts, float)[:, :2]
        if len(pts) < 2:
            return None
        s, e = pts[0], pts[-1]
        ch = e - s
        Ln = float(np.linalg.norm(ch))
        if Ln < 1e-6:
            return {"dy": 0.0, "dx": 0.0, "chord": 0.0, "dev": 0.0, "start": s, "end": e}
        rel = pts - s
        cr = (ch[0] * rel[:, 1] - ch[1] * rel[:, 0]) / Ln
        i = int(np.argmax(np.abs(cr)))
        return {"dy": float(ch[1]), "dx": float(ch[0]), "chord": Ln, "dev": float(cr[i]), "start": s, "end": e}

    def _static_centers(self, frames):
        acc = {}
        for f in frames:
            for oid, o in (f.objects or {}).items():
                if o.visible and o.xyz is not None:
                    acc.setdefault(oid, []).append(np.asarray(o.xyz, float)[:2])
        out = []
        for oid, l in acc.items():
            a = np.array(l)
            if len(a) >= 3 and float(np.max(np.std(a, axis=0))) < 0.01:
                out.append(a.mean(axis=0))
        return out

    def _rot(self, xy, centers):
        """+1 clockwise (seen from above, z up), -1 counterclockwise, 0 unknown."""
        xy = np.asarray(xy, float)
        if len(xy) < 3:
            return 0, "none", 0.0
        best_tot = 0.0
        for c in centers:
            r = xy - c
            dist = np.linalg.norm(r, axis=1)
            if dist.min() < 0.025:
                continue
            ang = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
            tot = float(ang[-1] - ang[0])
            if abs(tot) > abs(best_tot):
                best_tot = tot
        if abs(best_tot) > 2.5:
            return (1 if best_tot < 0 else -1), "winding", best_tot
        # total heading change on arc-length resampled path
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] > 0.02:
            step = 0.004
            s = np.arange(0.0, cum[-1], step)
            rx = np.interp(s, cum, xy[:, 0])
            ry = np.interp(s, cum, xy[:, 1])
            if len(rx) >= 3:
                h = np.unwrap(np.arctan2(np.diff(ry), np.diff(rx)))
                turn = float(h[-1] - h[0])
                if abs(turn) > 0.6:
                    return (1 if turn < 0 else -1), "turning", turn
        sg = self._sig(xy)
        if sg and abs(sg["dev"]) > 0.003:
            return (1 if sg["dev"] > 0 else -1), "bulge", sg["dev"]
        return 0, "none", 0.0

    def _video_segments(self, move_len):
        n_fr = len(self.video)
        if n_fr < 5:
            return []
        P = np.array([np.asarray(f.ee_xyz, float)[:2] for f in self.video])
        n = max(1, int(round(n_fr / float(move_len))))
        sp = np.linalg.norm(np.diff(P, axis=0), axis=1)
        if len(sp) >= 5:
            sps = np.convolve(sp, np.ones(5) / 5.0, mode="same")
        else:
            sps = sp
        bounds = [0]
        for k in range(1, n):
            b = int(round(k * n_fr / n))
            lo, hi = max(1, b - 8), min(len(sps) - 1, b + 8)
            if hi > lo:
                b = lo + int(np.argmin(sps[lo:hi + 1]))
            bounds.append(b)
        bounds.append(n_fr - 1)
        segs = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a >= 2:
                segs.append(P[a:b + 1])
        return segs

    def _route(self):
        L = []
        items = [(str(it.get("label", "")), str(it.get("action", "")).lower()) for it in self.menu] \
            or DEFAULT_MENUS["RouteStick"]
        lab_sem = {}
        for lab, act in items:
            act = act.lower()
            lr = "left" if "left" in act else ("right" if "right" in act else None)
            rot = "ccw" if "counterclockwise" in act or "counter-clockwise" in act else ("cw" if "clockwise" in act else None)
            if lr and rot:
                lab_sem[lab] = (lr, rot)
        vcent = self._static_centers(self.video)
        ecent = self._static_centers(self.exe) or vcent
        v_lr = v_rot = 0
        exec_lens = []
        exec_info = []
        for i, h in enumerate(self.hist):
            if h["kind"] != "route" or not self._ok(h):
                continue
            w = self._window(i)
            if len(w) < 3:
                continue
            exec_lens.append(len(w))
            xy = np.array([np.asarray(f.ee_xyz, float)[:2] for f in w])
            sg = self._sig(xy)
            r, meth, mag = self._rot(xy, ecent)
            exec_info.append((h["choice"], sg, r))
            sem = lab_sem.get(h["choice"])
            if sg is None or sem is None:
                continue
            if abs(sg["dy"]) > 0.01:
                v_lr += int(np.sign(sg["dy"])) * (1 if sem[0] == "left" else -1)
            if r != 0:
                v_rot += r * (1 if sem[1] == "cw" else -1)
        flip_lr = v_lr < 0
        flip_rot = v_rot < 0
        move_len = float(np.median(exec_lens)) if exec_lens else ROUTE_MOVE_LEN
        if move_len < 20:
            move_len = ROUTE_MOVE_LEN
        segs = self._video_segments(move_len)
        seq = []
        for xy in segs:
            sg = self._sig(xy)
            r, meth, mag = self._rot(xy, vcent)
            sy = (np.sign(sg["dy"]) if sg else 0) * (-1 if flip_lr else 1)
            rr = r * (-1 if flip_rot else 1)
            lr = "left" if sy > 0 else "right"
            rot = "cw" if rr > 0 else ("ccw" if rr < 0 else "?")
            lab = "?"
            for lb, sem in lab_sem.items():
                if sem == (lr, rot):
                    lab = lb
            desc = f"{lr} target, {'clockwise' if rot == 'cw' else ('counterclockwise' if rot == 'ccw' else 'rotation unclear')}"
            seq.append((lab, desc, meth))
        L.append(f"Video path ({len(self.video)} frames, ~{move_len:.0f} frames per move) = {len(segs)} moves: " +
                 " ".join(f"{k + 1}:{lab}({desc})" for k, (lab, desc, _) in enumerate(seq)))
        cal = "checked against executed moves" if (v_lr or v_rot) else "default convention"
        L.append(f"Direction convention: {cal}" + (" (flipped)" if (flip_lr or flip_rot) else "") + ".")
        k = sum(1 for h in self.hist if h["kind"] == "route" and self._ok(h))
        for j, (ch, sg, r) in enumerate(exec_info):
            if j < len(seq) and seq[j][0] != "?" and ch != seq[j][0]:
                L.append(f"Note: executed move {j + 1} was '{ch}' but the video shows '{seq[j][0]}'.")
        L.append(f"Moves executed: {k} of {len(segs)}.")
        if not segs:
            L.append("Could not extract the path from the video; follow the demonstration text.")
        elif k >= len(segs):
            L.append("All video moves reproduced; the task should be complete.")
        else:
            L.append(f"NEXT: choose '{seq[k][0]}' ({seq[k][1]}), move {k + 1} of {len(segs)}; point null. "
                     f"Follow this sequence exactly.")
        return L
