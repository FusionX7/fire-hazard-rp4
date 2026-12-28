"""Turns the boxes of single frames into one alarm that lasts as long as the fire does.

    tracker = AlarmTracker("Kitchen", {"fire": 0.30, "smoke": 0.30})
    for t, frame in frames:
        new_alarm = tracker.update(t, detections)     # an Alarm when one starts, else None
        state = tracker.state(camera_ok=True, cpu_temp_c=55.0)

Starting is strict and ending is slow, on purpose:
    starts   when fire or smoke is in 6 of the last 10 frames
    stays    while it is in at least 3 of the last 10. A flame that flickers, or is
             half hidden by its own smoke, is easy to miss in many frames
    ends     after 30 seconds of watching without that

Fire and smoke are followed apart, but share one alarm. So smoke that turns into
fire is the same alarm, and it ends when both are gone.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence

from fire_hazard_cnn.alarm import AlarmConfig, Detection, PersistenceFilter
from fire_hazard_cnn.contract import KINDS, Alarm, DetectorState, new_alarm_id

log = logging.getLogger(__name__)

WINDOW = 10  # frames, which is 2 seconds at 5 frames a second
HITS_TO_START = 6
HITS_TO_STAY = 3
CLEAR_AFTER_S = 30.0
# A longer time between two frames means that the camera was out. That time says
# nothing about the fire, so it doesn't count towards the 30 seconds. It is far
# more than a slow Pi needs for a frame: beyond it hits aren't added up, so a Pi
# that slow would never raise an alarm.
MAX_GAP_S = 5.0


class AlarmTracker:
    def __init__(self, camera: str, confidence: Mapping[str, float], clock: Callable[[], float] = time.time) -> None:
        """``confidence`` gives the lowest one that counts, for fire and for smoke."""
        self._camera = camera
        self._clock = clock
        # Without a cooldown, a filter reports on every frame where there were enough hits.
        self._start, self._stay = (
            PersistenceFilter(AlarmConfig(conf=dict(confidence), window=WINDOW, min_hits=hits, cooldown_s=0.0))
            for hits in (HITS_TO_START, HITS_TO_STAY))
        self._quiet_s: dict[str, float] = {}  # for what is being seen: seconds since the last good sighting
        self._alarm: Alarm | None = None
        self._last_t: float | None = None

    def update(self, t: float, detections: Sequence[Detection]) -> Alarm | None:
        """Call this for every frame, with its time in seconds, also when nothing was found in it."""
        passed = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        if passed > MAX_GAP_S:
            # Don't add up hits from before and after the camera was out.
            self._start.reset()
            self._stay.reset()
            passed = 0.0

        started = {event.cls_name: event for event in self._start.update(t, detections)}
        stayed = {event.cls_name for event in self._stay.update(t, detections)}
        for kind in list(self._quiet_s):
            self._quiet_s[kind] = 0.0 if kind in stayed else self._quiet_s[kind] + passed
            if self._quiet_s[kind] >= CLEAR_AFTER_S:
                del self._quiet_s[kind]
        for kind in started:
            self._quiet_s[kind] = 0.0

        if not self._quiet_s:
            if self._alarm is not None:
                log.info("alarm %s is over", self._alarm.id)
                self._alarm = None
            return None
        if self._alarm is not None:
            return None

        kind = next(kind for kind in KINDS if kind in started)  # fire first, if both start at once
        now = self._clock()
        self._alarm = Alarm(id=new_alarm_id(now), camera=self._camera, kind=kind,
                            confidence=started[kind].best.conf, started_at=now)
        log.warning("alarm %s: %s", self._alarm.id, kind)
        return self._alarm

    def state(self, *, camera_ok: bool, cpu_temp_c: float | None) -> DetectorState:
        """What to write to state.json now."""
        return DetectorState(
            alarm_id=self._alarm.id if self._alarm else None,
            kinds=tuple(kind for kind in KINDS if kind in self._quiet_s),
            alarm_started_at=self._alarm.started_at if self._alarm else None,
            camera_ok=camera_ok,
            cpu_temp_c=cpu_temp_c,
        )
