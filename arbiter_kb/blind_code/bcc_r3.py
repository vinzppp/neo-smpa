import re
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
        snap = {}
        try:
            for oid in self.cls_of:
                p = self._pix(oid)
                if p is not None:
                    snap[oid] = p
        except Exception:
            snap = {}
        self.hist.append({"choice": ch, "action": action, "kind": _kind_of(action),
                          "point": pt, "start": len(self.exe), "ok": None, "result": "",
                          "snap": snap, "noop": False})

    def executed(self, result: str, status: str) -> None:
        if self.hist and self.hist[-1]["ok"] is None:
            self.hist[-1]["ok"] = not _failed(result, status)
            self.hist[-1]["result"] = str(result)[:80]
            self.hist[-1]["noop"] = "no_op" in f"{result} {status}".lower() or "noop" in f"{result}".lower()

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

    def _nearest_by_pix(self, pt, ids, snap=None):
        best, bd = None, 1e18
        if pt is None:
            return None
        for oid in ids:
            p = snap.get(oid) if snap else self._pix(oid)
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
        nxt = [l for l in body if l.startswith("NEXT") or l.startswith("PROGRESS") or l.startswith("WARNING")]
        rest = [l for l in body if l not in nxt]
        lines = head + nxt + rest
        if self.hist:
            hs = []
            for h in self.hist[-8:]:
                st = "no_op" if h.get("noop") else ("ok" if h["ok"] else ("FAILED" if h["ok"] is False else "?"))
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
                hit = self._nearest_by_pix(h["point"], [right, left], h.get("snap"))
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
                firstpick = self._nearest_by_pix(h["point"], conts, h.get("snap"))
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
        wait_d, prep_d = [], []
        last_wait_noop = False
        last_prep_noop = False
        n_wait_noop = 0
        for i, h in enumerate(self.hist):
            n = len(self._window(i))
            h["dur"] = n
            noop = bool(h.get("noop")) or n == 0
            if h["kind"] == "wait":
                last_wait_noop = noop
                if noop:
                    n_wait_noop += 1
                else:
                    wait_d.append(n)
            elif h["kind"] == "prep" and i != prep_idx[0]:
                last_prep_noop = noop
                prep_d.append(0 if noop else n)
        b_ok = not last_wait_noop
        Dp = None
        if prep_d:
            Dp = prep_d[-1]
        a_ok = not last_prep_noop and (Dp is None or Dp > 0)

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
        ENTER, EXIT = 0.03, 0.05
        visits = []
        inside = False
        mt, md = None, 1e9
        started_inside = False
        for idx, (t, d) in enumerate(zip(ts, ds)):
            if not inside:
                if d < ENTER:
                    inside, mt, md = True, t, d
                    if idx == 0:
                        started_inside = True
            else:
                if d < md:
                    mt, md = t, d
                if d > EXIT:
                    inside = False
                    if not (started_inside and not visits and mt == ts[0]):
                        visits.append(mt)
                    started_inside = False
        in_progress = inside
        count = len(visits)
        eta = None
        approaching = False
        if len(ds) >= 4:
            k = min(5, len(ds) - 1)
            dt = ts[-1] - ts[-1 - k]
            v = (ds[-1 - k] - ds[-1]) / max(dt, 1)
            if v > 1e-4:
                approaching = True
                eta = ds[-1] / v
        period_pat = None
        if count >= 2:
            diffs = [visits[j + 1] - visits[j] for j in range(count - 1)]
            period_pat = diffs[-2:] if (len(diffs) >= 2 and abs(diffs[-1] - diffs[-2]) > 0.2 * diffs[-1]) else [diffs[-1]]
        elif count == 1 and ds:
            v0 = visits[0]
            seg = [(t, d) for t, d in zip(ts, ds) if t > v0]
            if seg:
                tmax, dmax = max(seg, key=lambda x: x[1])
                if ds[-1] < dmax - 0.01 and tmax > v0:
                    period_pat = [2 * (tmax - v0)]
        preds = []
        if period_pat and count >= 1:
            t = visits[-1]
            j = 0
            while len(preds) < 12:
                t += period_pat[j % len(period_pat)]
                preds.append(t)
                j += 1
        status = (f"Completed target visits: {count} (at t={visits[-6:]}); now t={t_now}; "
                  + (f"cube-target distance {ds[-1]:.3f} m" if ds else "cube not visible"))
        if in_progress:
            status += f"; the cube IS AT the target now (this is visit #{count + 1})"
        elif approaching and eta is not None and eta < 200:
            status += f"; approaching, next arrival (visit #{count + 1}) in ~{eta:.0f} steps"
        L.append(status + ".")
        Dw_max = max(wait_d) if wait_d else 102
        L.append(f"Durations: '{a_wait}' {wait_d[-4:] if wait_d else 'unknown (~50-100)'} steps"
                 f"{' (NOW A NO_OP: it does not advance time)' if not b_ok else ''}; repeated '{a_prep}' "
                 f"{('~' + str(Dp) + ' steps') if Dp else ('no_op' if Dp == 0 else 'untested (short wait)')}; "
                 f"press stops the cube ~{PRESS_LEAD} steps after being chosen (assumed).")
        if not b_ok:
            L.append(f"WARNING: '{a_wait}' (remain static) did NOTHING {n_wait_noop} time(s) in this episode "
                     f"(no_op: time does not pass). Choosing '{a_wait}' again wastes a decision. "
                     f"Re-choosing '{a_prep}' is allowed even though you are already above the button, and it lets time pass.")
        if period_pat:
            L.append(f"Visit period {period_pat}; upcoming visits predicted at t={preds[:4]} "
                     f"(= visits #{count + 1}..#{count + 4}).")
        if count >= self.N:
            L.append(f"NEXT: visit #{self.N} has already passed - choose '{a_press}' now (best effort).")
            return L
        if in_progress and count + 1 == self.N:
            L.append(f"NEXT: the cube is at the target on visit #{self.N} right now - choose '{a_press}' NOW.")
            return L
        jj = self.N - count
        tN = None
        if preds and jj - 1 < len(preds):
            tN = preds[jj - 1]
        elif jj == 1 and eta is not None and not in_progress:
            tN = t_now + eta
        if tN is None:
            if b_ok:
                L.append(f"NEXT: choose '{a_wait}' (visit #{self.N} is still {jj} visits away; keep observing). "
                         f"Do NOT press yet.")
            elif a_ok:
                L.append(f"NEXT: choose '{a_prep}' (the only command that lets time pass now; '{a_wait}' is a no_op). "
                         f"Do NOT choose '{a_wait}' and do NOT press yet.")
            else:
                L.append(f"NEXT: nothing advances time any more - choose '{a_press}'.")
            return L
        dl = tN - t_now - PRESS_LEAD
        L.append(f"Visit #{self.N} predicted at t~{tN:.0f}, i.e. in {tN - t_now:.0f} steps; "
                 f"press should be chosen in ~{dl:.0f} steps.")
        if dl <= 10:
            L.append(f"NEXT: choose '{a_press}' NOW (visit #{self.N} is imminent).")
        elif b_ok and dl >= Dw_max + 5:
            L.append(f"NEXT: choose '{a_wait}' (one wait of ~{Dw_max} steps fits before visit #{self.N}). Do NOT press yet.")
        elif a_ok and (Dp is None or Dp <= dl + 8):
            L.append(f"NEXT: choose '{a_prep}' NOW (a SHORT wait"
                     f"{(' of ~' + str(Dp) + ' steps') if Dp else ''} while staying above the button). "
                     f"Pressing now would stop the cube ~{dl:.0f} steps BEFORE it reaches the target = FAILURE; "
                     f"'{a_wait}' (~{Dw_max} steps) would overshoot visit #{self.N}.")
        elif b_ok and dl >= 0.8 * Dw_max:
            L.append(f"NEXT: choose '{a_wait}' (closest available wait). Do NOT press yet.")
        else:
            L.append(f"NEXT: choose '{a_press}' NOW (no shorter wait available; best possible timing).")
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
        held = self._held_now(cur) if cur else None
        plan = []
        for _ in range(self.N):
            plan += [("pick", None), ("put", None)]
        plan.append(("press", None))
        ptr = 0
        warns = []
        for i, h in enumerate(self.hist):
            if ptr >= len(plan) or not self._ok(h) or h["kind"] != plan[ptr][0]:
                continue
            if h["kind"] == "pick":
                if cur and h["point"] is not None:
                    hit = self._nearest_by_pix(h["point"], cubes, h.get("snap"))
                    if hit is not None and hit != cur:
                        warns.append(f"Warning: an earlier pick took {hit}, not the target cube.")
                        continue
                if cur and self._lifted_after(i, cur) is False:
                    continue
            ptr += 1
        npick = sum(1 for k in plan[:ptr] if k[0] == "pick")
        nput = sum(1 for k in plan[:ptr] if k[0] == "put")
        L.append(f"PROGRESS: you have completed {nput} of the {self.N} required pick-and-put-down cycles "
                 f"({npick} picks, {nput} put-downs by you). The pick shown in the video does NOT count. "
                 + (f"{self.N - nput} more cycle(s) are REQUIRED before pressing the button."
                    if nput < self.N else "All cycles done."))
        L.append(f"Video analysis (tracked by object identity): the cube picked up in the video is {picked}"
                 f"{(' (' + color + ')') if color else ''}. It is NOW at pixel {self._fmt(curpix)}"
                 f"{' (currently held in the gripper)' if held else ''}.")
        L.extend(warns)
        if ptr >= len(plan):
            L.append("Done.")
            return L
        k = plan[ptr][0]
        press = self._label('press')
        if k == "pick":
            L.append(f"NEXT: choose '{self._label('pick')}' with point {self._fmt(curpix)} "
                     f"(your pick #{npick + 1} of {self.N} of {picked}). Choosing '{press}' now would FAIL the task "
                     f"(only {nput} of {self.N} cycles done).")
        elif k == "put":
            L.append(f"NEXT: choose '{self._label('put')}' (point null) (your put-down #{nput + 1} of {self.N})."
                     + (f" Do NOT choose '{press}' yet: after this put-down, cycle(s) {nput + 2}..{self.N} are still required."
                        if nput + 1 < self.N else ""))
        else:
            L.append(f"NEXT: all {self.N} cycles done - choose '{press}' (point null) to finish.")
        return L

    # ----------------------------------------------------------- RouteStick
    def _rot(self, xy):
        """+1 clockwise (seen from above, z up), -1 counterclockwise, 0 unknown."""
        xy = np.asarray(xy, float)
        if len(xy) < 3:
            return 0, "none", 0.0
        x, y = xy[:, 0], xy[:, 1]
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        plen = float(seg.sum())
        chord = float(np.linalg.norm(xy[-1] - xy[0]))
        scale = max(chord, plen / 3.0, 1e-4) ** 2
        rel = area / scale
        if abs(rel) > 0.02:
            return (1 if area < 0 else -1), "area", rel
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] > 0.02:
            s = np.arange(0.0, cum[-1], 0.004)
            rx = np.interp(s, cum, x)
            ry = np.interp(s, cum, y)
            if len(rx) >= 3:
                h = np.unwrap(np.arctan2(np.diff(ry), np.diff(rx)))
                turn = float(h[-1] - h[0])
                if abs(turn) > 0.6:
                    return (1 if turn < 0 else -1), "turning", turn
        if abs(rel) > 0.003:
            return (1 if area < 0 else -1), "area(weak)", rel
        return 0, "none", rel

    def _video_segments(self, move_len):
        n_fr = len(self.video)
        if n_fr < 5:
            return []
        P = np.array([np.asarray(f.ee_xyz, float)[:2] for f in self.video])
        n = max(1, int(round((n_fr - 1) / float(move_len))))
        sp = np.linalg.norm(np.diff(P, axis=0), axis=1)
        sps = np.convolve(sp, np.ones(5) / 5.0, mode="same") if len(sp) >= 5 else sp
        bounds = [0]
        for k in range(1, n):
            b = int(round(k * (n_fr - 1) / n))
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
            rot = "ccw" if ("counterclockwise" in act or "counter-clockwise" in act) else ("cw" if "clockwise" in act else None)
            if lr and rot:
                lab_sem[lab] = (lr, rot)
        exec_lens = []
        exec_meas = []
        for i, h in enumerate(self.hist):
            if h["kind"] != "route" or not self._ok(h):
                continue
            s = max(h["start"] - 1, 0)
            e = self.hist[i + 1]["start"] if i + 1 < len(self.hist) else len(self.exe)
            w = self.exe[s:e]
            if len(w) < 3:
                continue
            exec_lens.append(len(w) - 1)
            xy = np.array([np.asarray(f.ee_xyz, float)[:2] for f in w])
            dy = float(xy[-1, 1] - xy[0, 1])
            r, meth, mag = self._rot(xy)
            exec_meas.append((h["choice"], dy, r))
        v_lr = v_rot = 0
        for ch, dy, r in exec_meas:
            sem = lab_sem.get(ch)
            if sem is None:
                continue
            if abs(dy) > 0.01:
                v_lr += int(np.sign(dy)) * (1 if sem[0] == "left" else -1)
            if r != 0:
                v_rot += r * (1 if sem[1] == "cw" else -1)
        flip_lr = v_lr < 0
        flip_rot = v_rot < 0
        move_len = float(np.median(exec_lens)) if exec_lens else ROUTE_MOVE_LEN
        if move_len < 20:
            move_len = ROUTE_MOVE_LEN
        segs = self._video_segments(move_len)
        vid = []
        for xy in segs:
            dy = float(xy[-1, 1] - xy[0, 1])
            r, meth, mag = self._rot(xy)
            vid.append((dy, r, meth, mag))

        # Where does execution start: at the video's start or at its end?
        reverse = True
        start_note = "robot starts where the video ended"
        if self.video and self.exe:
            p0 = np.asarray(self.exe[0].ee_xyz, float)[:2]
            vs = np.asarray(self.video[0].ee_xyz, float)[:2]
            ve = np.asarray(self.video[-1].ee_xyz, float)[:2]
            ds_, de_ = float(np.linalg.norm(p0 - vs)), float(np.linalg.norm(p0 - ve))
            if ds_ + 0.03 < de_:
                reverse = False
                start_note = "robot starts at the video's start point"
        if reverse:
            expected = [(-d[0], -d[1]) for d in reversed(vid)]
        else:
            expected = [(d[0], d[1]) for d in vid]

        def to_label(dy, r):
            sy = np.sign(dy) * (-1 if flip_lr else 1)
            rr = r * (-1 if flip_rot else 1)
            lr = "left" if sy > 0 else "right"
            rot = "cw" if rr > 0 else ("ccw" if rr < 0 else "?")
            lab = "?"
            for lb, sem in lab_sem.items():
                if sem == (lr, rot):
                    lab = lb
            if lab == "?":
                for lb, sem in lab_sem.items():
                    if sem[0] == lr:
                        lab = lb
                        break
            desc = f"{lr} target, {'clockwise' if rot == 'cw' else ('counterclockwise' if rot == 'ccw' else 'rotation unclear')}"
            return lab, desc

        seq = [to_label(dy, r) for dy, r in expected]
        L.append(f"Path to execute ({len(seq)} moves, computed from the exact 3D trajectory of the video; {start_note}"
                 f"{', so the demonstrated path is retraced from this end' if reverse else ''}): "
                 + " ".join(f"{k + 1}:{lab}({desc})" for k, (lab, desc) in enumerate(seq)))
        L.append("Video moves measured: " + "; ".join(
            f"{k + 1}: dy={d[0]:+.3f}m {d[2]}={d[3]:+.2f}" for k, d in enumerate(vid)))
        cal = "checked against executed moves" if (v_lr or v_rot) else "default convention"
        L.append(f"Direction convention: {cal}" + (" (flipped)" if (flip_lr or flip_rot) else "") + ".")
        k = sum(1 for h in self.hist if h["kind"] == "route" and self._ok(h))
        for j, (ch, dy, r) in enumerate(exec_meas):
            if j < len(expected):
                er, edy = expected[j][1], expected[j][0]
                if (np.sign(dy) != np.sign(edy) and abs(dy) > 0.01) or (r != 0 and er != 0 and r != er):
                    L.append(f"Note: executed move {j + 1} ('{ch}') did not match the planned move {j + 1}.")
        L.append(f"Moves executed: {k} of {len(seq)}.")
        if not seq:
            L.append("Could not extract the path from the video; follow the demonstration text.")
        elif k >= len(seq):
            L.append("All moves done; the task should be complete.")
        else:
            L.append(f"NEXT: choose '{seq[k][0]}' ({seq[k][1]}), move {k + 1} of {len(seq)}; point null. "
                     f"This sequence was computed exactly from the trajectories - follow it exactly, do not substitute another option.")
        return L
