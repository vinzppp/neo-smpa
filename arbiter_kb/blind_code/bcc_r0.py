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
        self.last_xyz = {}
        self.kb = None
        self.kb_err = None
        self.segment = ""
        self.goal = ""
        self.n_text = 0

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
        # parse goal
        self.N = 1
        self.color = None
        self.colors = []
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
                          "point": pt, "start": len(self.exe), "ok": None})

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
        """True / False / None(unknown): object raised at end of command i's window."""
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
        lines = [f"MEMORY ({self.task}) decision #{self.n_text}; goal: {self.goal}"]
        try:
            fn = {"SwingXtimes": self._swing, "VideoUnmaskSwap": self._unmask, "StopCube": self._stop,
                  "VideoRepick": self._repick, "RouteStick": self._route}.get(self.task)
            if fn is not None:
                lines += fn()
        except Exception as e:
            lines.append(f"(memory analysis error: {repr(e)[:150]})")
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
        L.append(f"RIGHT-side target (smaller world y) = {right} at pixel {self._fmt(self._pix(right) if right else None)}; "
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
        # fallback: container nearest each cube when it was last seen in the video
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
        cube = (self._ids("cube") or [None])[0]
        tgt = (self._ids("target") or [None])[0]
        L.append(f"Parsed: press the button exactly when the cube reaches the target for visit #{self.N}.")
        if cube is None or tgt is None or not self.exe:
            L.append("Cube/target not yet observed. NEXT: choose "
                     f"'{self._label('prep')}' first, then '{self._label('wait')}' to observe.")
            return L
        txyz = self._xyz(tgt)
        ts, ds = [], []
        for f in self.exe:
            o = f.objects.get(cube)
            tt = f.objects.get(tgt)
            tx = np.asarray(tt.xyz, float) if (tt is not None and tt.visible and tt.xyz is not None) else txyz
            if o is None or not o.visible or o.xyz is None or tx is None:
                continue
            ts.append(f.t)
            ds.append(float(np.linalg.norm(np.asarray(o.xyz, float)[:2] - tx[:2])))
        visits = []
        if ds:
            dmin = min(ds)
            thr_in = max(0.02, dmin + 0.012)
            thr_out = thr_in + 0.02
            inside = False
            best_t, best_d = None, 1e9
            for t, d in zip(ts, ds):
                if not inside and d < thr_in:
                    inside, best_t, best_d = True, t, d
                elif inside:
                    if d < best_d:
                        best_t, best_d = t, d
                    if d > thr_out:
                        inside = False
                        visits.append(best_t)
            if inside:
                visits.append(best_t)
            cur_inside = inside
        else:
            cur_inside = False
        t_now = self.exe[-1].t
        count = len(visits)
        L.append(f"Observed target visits so far: {count} (times {visits[-6:]}); now t={t_now}; "
                 f"current cube-target distance {ds[-1]:.3f} m" if ds else "Cube not visible.")
        D = None
        for i in range(len(self.hist) - 1, -1, -1):
            if self.hist[i]["kind"] == "wait":
                w = self._window(i)
                if len(w) >= 2:
                    D = w[-1].t - w[0].t + 1
                    break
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
            L.append(f"Visit interval(s) {pattern}; next predicted visits: {preds[:4]}.")
        if D:
            L.append(f"One '{self._label('wait')}' command lasts about {D} timesteps.")
        prep_done = any(h["kind"] == "prep" and self._ok(h) for h in self.hist)
        if not prep_done:
            L.append(f"NEXT: choose '{self._label('prep')}' (move above the button).")
            return L
        if count >= self.N:
            L.append(f"Visit #{self.N} already happened (or is happening). NEXT: choose '{self._label('press')}' NOW.")
            return L
        if preds:
            tN = preds[self.N - count - 1] if self.N - count - 1 < len(preds) else None
            if tN is None:
                L.append(f"NEXT: choose '{self._label('wait')}'.")
                return L
            delta = tN - t_now
            L.append(f"Visit #{self.N} predicted at t~{tN} (in {delta} steps).")
            if D is None:
                if delta < 15:
                    L.append(f"NEXT: choose '{self._label('press')}' now.")
                else:
                    L.append(f"NEXT: choose '{self._label('wait')}' (still far).")
                return L
            e_now, e_wait = delta, delta - D
            if e_wait < 0 or abs(e_now) <= abs(e_wait):
                L.append(f"Waiting once more would overshoot -> NEXT: choose '{self._label('press')}' NOW.")
            else:
                L.append(f"NEXT: choose '{self._label('wait')}' (about {delta // max(D, 1)} more waits before pressing).")
            return L
        L.append(f"Not enough visits observed to predict timing. NEXT: choose '{self._label('wait')}'"
                 + (" (but if the cube is about to arrive for the target visit, press)." if count == self.N - 1 else "."))
        return L

    # ---------------------------------------------------------- VideoRepick
    def _repick(self):
        L = []
        cubes = self._ids("cube")
        picked, best = None, 0.0
        for c in cubes:
            zs = self._obj_z_series(self.video, c)
            if len(zs) >= 2:
                lift = max(zs) - zs[0]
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
            # id lost: nearest current cube to its last video position
            vx = self._xyz(picked)
            bd = 1e9
            for c in cubes:
                if c in self.uv_exec and self._xyz(c) is not None and vx is not None:
                    d = float(np.linalg.norm(self._xyz(c)[:2] - vx[:2]))
                    if d < bd:
                        cur, bd = c, d
        color = self.attr.get(picked, {}).get("color", "") if picked else ""
        L.append(f"Video analysis: the cube picked up in the video is {picked} {('(' + color + ')') if color else ''}"
                 f" (lifted {best:.3f} m). Its current pixel: {self._fmt(self._pix(cur) if cur else None)}.")
        L.append("Cubes now: " + ", ".join(f"{c}@{self._fmt(self._pix(c))}" for c in cubes))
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
        L.append(f"Required pick+put cycles N={self.N}; completed picks {npick}; progress {ptr}/{len(plan)}.")
        if ptr >= len(plan):
            L.append("Done.")
            return L
        k = plan[ptr][0]
        if k == "pick":
            L.append(f"NEXT: choose '{self._label('pick')}' with point {self._fmt(self._pix(cur) if cur else None)}.")
        elif k == "put":
            L.append(f"NEXT: choose '{self._label('put')}' (point null).")
        else:
            L.append(f"NEXT: choose '{self._label('press')}' (point null) to finish.")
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
            return None
        rel = pts - s
        cr = (ch[0] * rel[:, 1] - ch[1] * rel[:, 0]) / Ln
        i = int(np.argmax(np.abs(cr)))
        return {"dy": float(ch[1]), "dx": float(ch[0]), "chord": Ln, "dev": float(cr[i]), "start": s, "end": e}

    def _video_segments(self):
        if len(self.video) < 3:
            return []
        P = np.array([np.asarray(f.ee_xyz, float) for f in self.video])
        xy = P[:, :2]
        sp = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        if not np.any(sp > 0):
            return []
        thr = max(1e-5, 0.2 * float(np.percentile(sp, 90)))
        mv = sp > thr
        runs = []
        i = 0
        n = len(mv)
        while i < n:
            if mv[i]:
                j = i
                while j + 1 < n and mv[j + 1]:
                    j += 1
                runs.append([i, j])
                i = j + 1
            else:
                i += 1
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] <= 3:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        segs = []
        for a, b in merged:
            sg = self._sig(xy[a:b + 2])
            if sg and sg["chord"] > 0.03:
                segs.append(sg)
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
        # calibration from execution
        v_lr = v_rot = 0.0
        exec_sigs = []
        for i, h in enumerate(self.hist):
            if h["kind"] != "route" or not self._ok(h):
                continue
            w = self._window(i)
            if len(w) < 2:
                continue
            sg = self._sig([f.ee_xyz for f in w])
            exec_sigs.append((h["choice"], sg))
            sem = lab_sem.get(h["choice"])
            if sg is None or sem is None or sg["chord"] < 0.02:
                continue
            esy = 1 if sem[0] == "left" else -1
            esb = 1 if sem[1] == "cw" else -1
            if abs(sg["dy"]) > 0.01:
                v_lr += np.sign(sg["dy"]) * esy
            if abs(sg["dev"]) > 0.005:
                v_rot += np.sign(sg["dev"]) * esb
        flip_lr = v_lr < 0
        flip_rot = v_rot < 0

        def label_for(sg):
            if sg is None:
                return "?", "?"
            sy = np.sign(sg["dy"]) * (-1 if flip_lr else 1)
            sb = np.sign(sg["dev"]) * (-1 if flip_rot else 1)
            lr = "left" if sy > 0 else "right"
            rot = "cw" if sb > 0 else "ccw"
            for lab, sem in lab_sem.items():
                if sem == (lr, rot):
                    return lab, f"{lr} target, {'clockwise' if rot == 'cw' else 'counterclockwise'}"
            return "?", f"{lr}, {rot}"

        segs = self._video_segments()
        seq = [label_for(s) for s in segs]
        L.append(f"Video path decomposed into {len(segs)} moves: " +
                 " ".join(f"{k + 1}:{lab}({desc})" for k, (lab, desc) in enumerate(seq)))
        cal = "calibrated on executed moves" if (v_lr or v_rot) else "default convention (left=+y world, clockwise seen from above)"
        L.append(f"Direction convention: {cal}.")
        k = sum(1 for h in self.hist if h["kind"] == "route" and self._ok(h))
        # alignment with current position
        if self.exe and segs and k < len(segs):
            ee = np.asarray(self.exe[-1].ee_xyz, float)[:2]
            dk = float(np.linalg.norm(segs[k]["start"] - ee))
            if k + 1 < len(segs):
                dk1 = float(np.linalg.norm(segs[k + 1]["start"] - ee))
                if dk > 0.05 and dk1 < 0.03:
                    k += 1
                    L.append("(Skipped a video move that does not start at the current position.)")
        for j, (ch, sg) in enumerate(exec_sigs):
            if j < len(seq) and seq[j][0] != "?" and ch != seq[j][0]:
                L.append(f"Note: executed move {j + 1} was '{ch}' but the video shows '{seq[j][0]}'.")
        L.append(f"Moves executed: {k} of {len(segs)}.")
        if not segs:
            L.append("Could not extract the path from the video; follow the demonstration text.")
        elif k >= len(segs):
            L.append("All video moves reproduced; the task should be complete.")
        else:
            L.append(f"NEXT: choose '{seq[k][0]}' ({seq[k][1]}), move {k + 1} of {len(segs)}; point null.")
        return L
