from types import SimpleNamespace

import numpy as np
import pytest

from fire_hazard_cnn.alarm import AlarmConfig, Detection, PersistenceFilter, detections_from_result

FIRE = Detection("fire", 0.9, (0.1, 0.1, 0.4, 0.4))
WEAK_FIRE = Detection("fire", 0.2, (0.1, 0.1, 0.4, 0.4))
SMOKE = Detection("smoke", 0.5, (0.2, 0.2, 0.6, 0.6))
TINY_FIRE = Detection("fire", 0.9, (0.1, 0.1, 0.11, 0.11))


def make(window=5, min_hits=3, cooldown=10.0, **kw):
    return PersistenceFilter(AlarmConfig(window=window, min_hits=min_hits, cooldown_s=cooldown, **kw))


def run(filt, frames, start_t=0.0, dt=1.0):
    events = []
    for i, dets in enumerate(frames):
        events += filt.update(start_t + i * dt, dets)
    return events


def test_no_alarm_below_min_hits():
    assert run(make(), [[FIRE], [], [FIRE], [], []]) == []


def test_alarm_exactly_at_min_hits():
    events = run(make(), [[FIRE], [FIRE], [FIRE]])
    assert len(events) == 1
    assert events[0].cls_name == "fire" and events[0].t == 2.0 and events[0].hits == 3


def test_hits_expire_outside_window():
    # 2 hits, then 4 empty frames push them out of a window of 5.
    assert run(make(), [[FIRE], [FIRE], [], [], [], [], [FIRE]]) == []


def test_cooldown_suppresses_repeats_then_rearms():
    filt = make(cooldown=10.0)
    events = run(filt, [[FIRE]] * 15)  # t = 0..14
    assert [e.t for e in events] == [2.0, 12.0]


def test_per_class_thresholds_and_independence():
    filt = make(conf={"fire": 0.5, "smoke": 0.4})
    assert run(filt, [[WEAK_FIRE]] * 5) == []
    events = run(make(conf={"fire": 0.5, "smoke": 0.4}), [[SMOKE]] * 3)
    assert [e.cls_name for e in events] == ["smoke"]


def test_min_box_area_filters_tiny_boxes():
    assert run(make(min_box_area=0.001), [[TINY_FIRE]] * 5) == []


def test_unknown_class_ignored():
    other = Detection("person", 0.99, (0, 0, 1, 1))
    assert run(make(), [[other]] * 5) == []


def test_alarm_only_on_frame_with_detection():
    # Window holds 3 hits but the current frame is empty -> no alarm on that frame.
    filt = make(window=5, min_hits=3)
    assert run(filt, [[FIRE], [FIRE]]) == []
    assert filt.update(2.0, []) == []
    assert len(filt.update(3.0, [FIRE])) == 1


def test_invalid_config():
    with pytest.raises(ValueError):
        AlarmConfig(window=3, min_hits=4)


def test_boxes_from_the_model_are_converted():
    """A stand-in for what Ultralytics returns, so that this needs no model."""
    boxes = SimpleNamespace(xyxyn=torch_like([[0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 1.0, 1.0]]),
                            conf=torch_like([0.9, 0.4]), cls=torch_like([1.0, 0.0]))
    boxes_with_length = type("Boxes", (SimpleNamespace,), {"__len__": lambda self: 2})(**vars(boxes))
    result = SimpleNamespace(boxes=boxes_with_length, names={0: "smoke", 1: "fire"})

    fire, smoke = detections_from_result(result)
    assert (fire.cls_name, fire.conf, fire.xyxyn) == ("fire", 0.9, (0.1, 0.2, 0.3, 0.4))
    assert (smoke.cls_name, smoke.area) == ("smoke", 0.25)
    assert detections_from_result(SimpleNamespace(boxes=None, names={})) == []


def torch_like(values):
    array = np.array(values)
    return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: array))
