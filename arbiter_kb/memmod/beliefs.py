"""L2: relation beliefs behind one interface, so the provider can be swapped without touching a task program.

Every provider answers `inside(cube)` with an Answer: the most likely container (or None), its probability, the time
of the evidence, the provider's name, the support ids and the full distribution.

  bsg     the frozen Belief Scene Graph (ArbiterKBSystem on the cube / container / target objects): cover
          distributions, swap mixing, exclusivity, retraction.
  simple  last observation only: a cube that vanishes within `r_cover` (xy) of a visible container is inside it, with
          probability 1; it follows that container's track id. No swap reasoning, no probabilities.
  none    knows nothing.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from ..common_observation import CORE_CLASSES
from ..params import Params
from ..types import EpisodeMeta, FrameObs


@dataclass
class Answer:
    """The uniform result of a belief query."""

    value: object  # the most likely value (None: unknown)
    conf: float  # its probability, 0..1
    t: int  # time of the latest evidence
    source: str  # provider name
    support: list = field(default_factory=list)
    probs: dict = field(default_factory=dict)  # every hypothesis with its probability (None key: unknown/elsewhere)


class NoProvider:
    name = "none"

    def __init__(self, params: Params | None = None):
        self.t = -1

    def reset(self, meta: EpisodeMeta) -> None:
        self.t = -1

    def step(self, frame: FrameObs) -> None:
        self.t = frame.t

    def inside(self, cube: str) -> Answer:
        return Answer(None, 0.0, self.t, self.name, [], {None: 1.0})

    def events(self) -> list:
        return []


class SimpleProvider(NoProvider):
    name = "simple"

    def __init__(self, params: Params | None = None):
        self.r_cover = (params or Params()).rule.r_cover
        self.reset(None)

    def reset(self, meta) -> None:
        self.t, self.prev, self.cover = -1, {}, {}

    def step(self, frame: FrameObs) -> None:
        self.t = frame.t
        for oid, o in frame.objects.items():
            if o.cls != "cube":
                continue
            p = self.prev.get(oid)
            if o.visible:
                self.cover.pop(oid, None)
            elif p is not None and p.visible and p.xyz is not None:
                near = [(float(np.linalg.norm(c.xyz[:2] - p.xyz[:2])), cid) for cid, c in frame.objects.items()
                        if c.cls == "container" and c.visible and c.xyz is not None]
                best = min(near) if near else None
                self.cover[oid] = (best[1] if best is not None and best[0] < self.r_cover else None, frame.t)
        self.prev = dict(frame.objects)

    def inside(self, cube: str) -> Answer:
        if cube not in self.cover or self.cover[cube][0] is None:
            return Answer(None, 0.0, self.cover.get(cube, (None, self.t))[1], self.name, [], {None: 1.0})
        bin_id, t = self.cover[cube]
        return Answer(bin_id, 1.0, t, self.name, [f"o{t}:{cube}"], {bin_id: 1.0})


class BSGProvider(NoProvider):
    name = "bsg"

    def __init__(self, params: Params | None = None):
        from ..systems.arbiter_kb import ArbiterKBSystem

        self.system = ArbiterKBSystem(params or Params())
        self.core, self.t = set(), -1

    def reset(self, meta: EpisodeMeta) -> None:
        self.core = {oid for oid, cls, _ in meta.objects if cls in CORE_CLASSES}
        self.system.reset(dataclasses.replace(meta, objects=[o for o in meta.objects if o[0] in self.core]))
        self.t = -1

    def step(self, frame: FrameObs) -> None:
        self.t = frame.t
        self.system.step(dataclasses.replace(frame, objects={k: v for k, v in frame.objects.items() if k in self.core}))

    def inside(self, cube: str) -> Answer:
        d = self.system.believe_inside(cube) if cube in self.core else None
        if d is None:
            return Answer(None, 0.0, self.t, self.name, [], {None: 1.0})
        key, p = d.argmax()
        return Answer(key, float(p), int(d.t), self.name, list(d.support), dict(d.probs))

    def events(self) -> list:
        """The BSG's own event log (cover, swap, pick, place, reveal, press), for debugging and audits."""
        return list(self.system.kb.events)


PROVIDERS = {"bsg": BSGProvider, "simple": SimpleProvider, "none": NoProvider}
