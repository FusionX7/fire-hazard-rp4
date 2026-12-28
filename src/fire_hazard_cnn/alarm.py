"""Temporal persistence filter that turns per-frame detections into alarms.

A single-frame detector fires on sunsets, red jackets and steam. Requiring a
class to be seen in N of the last M sampled frames removes most of those
one-off false positives at the cost of a small, predictable delay
(roughly N / sample_fps seconds).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Detection:
    cls_name: str
    conf: float
    xyxyn: tuple[float, float, float, float]  # normalised to [0, 1]

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxyn
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class AlarmConfig:
    # Per-class confidence thresholds. Smoke is usually lower-confidence than
    # flame, so it gets a lower bar. The detector passes the ones from settings.toml.
    conf: dict[str, float] = field(default_factory=lambda: {"fire": 0.45, "smoke": 0.35})
    window: int = 10          # M: number of most recent sampled frames considered
    min_hits: int = 6         # N: frames within the window that must contain the class
    min_box_area: float = 0.0  # ignore boxes smaller than this fraction of the frame
    cooldown_s: float = 60.0  # after an alarm, stay quiet for this long (per class)

    def __post_init__(self) -> None:
        if not 1 <= self.min_hits <= self.window:
            raise ValueError("require 1 <= min_hits <= window")


@dataclass(frozen=True)
class AlarmEvent:
    cls_name: str
    t: float                 # seconds (video time or monotonic clock)
    hits: int
    window: int
    best: Detection          # highest-confidence detection in the triggering frame


class PersistenceFilter:
    def __init__(self, config: AlarmConfig):
        self.cfg = config
        self._hist: dict[str, deque[bool]] = {
            c: deque(maxlen=config.window) for c in config.conf
        }
        self._last_alarm: dict[str, float] = {}

    def reset(self) -> None:
        for d in self._hist.values():
            d.clear()
        self._last_alarm.clear()

    def _passes(self, d: Detection) -> bool:
        thr = self.cfg.conf.get(d.cls_name)
        return thr is not None and d.conf >= thr and d.area >= self.cfg.min_box_area

    def update(self, t: float, detections: list[Detection]) -> list[AlarmEvent]:
        """Feed one sampled frame's detections; return any alarms raised now."""
        kept = [d for d in detections if self._passes(d)]
        events: list[AlarmEvent] = []
        for cls_name, hist in self._hist.items():
            cls_dets = [d for d in kept if d.cls_name == cls_name]
            hist.append(bool(cls_dets))
            if not cls_dets:
                continue
            hits = sum(hist)
            if hits < self.cfg.min_hits:
                continue
            last = self._last_alarm.get(cls_name)
            if last is not None and t - last < self.cfg.cooldown_s:
                continue
            self._last_alarm[cls_name] = t
            best = max(cls_dets, key=lambda d: d.conf)
            events.append(AlarmEvent(cls_name, t, hits, len(hist), best))
        return events


def detections_from_result(result) -> list[Detection]:
    """Convert an ultralytics ``Results`` object into Detection objects."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    names = result.names
    xyxyn = boxes.xyxyn.cpu().numpy().tolist()
    confs = boxes.conf.cpu().numpy().tolist()
    clss = boxes.cls.cpu().numpy().astype(int).tolist()
    return [
        Detection(names[c], float(p), tuple(float(v) for v in b))
        for b, p, c in zip(xyxyn, confs, clss, strict=True)
    ]
