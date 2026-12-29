"""Alarms must reach Telegram whatever breaks. Uses a stand-in server, so nothing is really sent."""

import email
import json
import logging
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise

import pytest

from fire_hazard_cnn import notifier as module
from fire_hazard_cnn import telegram as telegram_module
from fire_hazard_cnn.contract import Alarm, DetectorState, SharedFiles
from fire_hazard_cnn.fake_detector import CASES, FakeDetector
from fire_hazard_cnn.gpio import SimulatedOutput
from fire_hazard_cnn.message_queue import Queue
from fire_hazard_cnn.notifier import Notifier, duration
from fire_hazard_cnn.siren import Siren
from fire_hazard_cnn.tap_listener import TapListener
from fire_hazard_cnn.telegram import BadToken, Refused, Tap, Telegram, Unreachable
from fire_hazard_cnn.water import MAX_OPEN_S, Water

TOKEN = "123456789:" + "FAKE-token_for_tests" * 2
ANN, BOB = 111, 222


class StandIn:
    """Answers like Telegram. ``answer`` can be changed to make it misbehave."""

    def __init__(self):
        self.received = []  # (chat_id, text) of each message it accepted
        self.photos = []    # (chat_id, jpeg, fields) of each photo it accepted
        self.fields = []    # everything sent along with each text
        self.order = []     # "text" and "photo", as they arrived
        self.edits = []     # everything sent along with each edited message
        self.notes = []     # what was shown to people who tapped
        self.alerts = []    # those that stay on the screen
        self.updates = []   # taps that Telegram still holds
        self.answer_edit = lambda body: (200, {"ok": True, "result": True})
        self.answer_updates = self.give_updates
        self.answer = self.accept
        self.answer_photo = self.accept_photo
        self.server = None
        self.port = 0

    def accept(self, chat_id, text):
        self.received.append((chat_id, text))
        self.order.append("text")
        return 200, {"ok": True, "result": {"message_id": len(self.received), "username": "test_bot"}}

    def accept_photo(self, chat_id, jpeg, fields):
        self.photos.append((chat_id, jpeg, fields))
        self.order.append("photo")
        return 200, {"ok": True, "result": {"message_id": 1000 + len(self.photos)}}

    def tap(self, user_id, data, name="Ann"):
        self.updates.append({"update_id": 500 + len(self.updates), "callback_query": {
            "id": f"tap-{len(self.updates)}", "from": {"id": user_id, "first_name": name}, "data": data}})

    def give_updates(self, body):
        """Like Telegram: forgets what came before the offset, and waits a little when there is nothing."""
        assert body["allowed_updates"] == ["callback_query"]
        self.confirmed = body.get("offset", 0)
        waiting = [u for u in self.updates if u["update_id"] >= self.confirmed]
        if not waiting:
            time.sleep(0.05)
        return 200, {"ok": True, "result": waiting}

    def start(self):
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                assert self.path.startswith(f"/bot{TOKEN}/")
                if self.path.endswith("/sendPhoto"):
                    form = email.message_from_bytes(
                        b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
                    fields = {part.get_param("name", header="Content-Disposition"): part.get_payload(decode=True)
                              for part in form.get_payload()}
                    jpeg = fields.pop("photo")
                    fields = {key: json.loads(value) for key, value in fields.items()}
                    status, answer = stand_in.answer_photo(fields.pop("chat_id"), jpeg, fields)
                elif self.path.endswith("/editMessageText"):
                    status, answer = stand_in.answer_edit(json.loads(body))
                    if answer["ok"]:
                        stand_in.edits.append(json.loads(body))
                elif self.path.endswith("/answerCallbackQuery"):
                    body = json.loads(body)
                    stand_in.notes.append(body["text"])
                    stand_in.alerts += [body["text"]] if body["show_alert"] else []
                    status, answer = 200, {"ok": True, "result": True}
                elif self.path.endswith("/getUpdates"):
                    status, answer = stand_in.answer_updates(json.loads(body))
                else:
                    body = json.loads(body)
                    before = len(stand_in.received)
                    status, answer = stand_in.answer(body.get("chat_id"), body.get("text"))
                    if len(stand_in.received) > before:
                        stand_in.fields.append(body)
                data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.port = self.server.server_port  # the same one again after a restart
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def stop(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def texts(self, chat_id=ANN):
        return [text for chat, text in self.received if chat == chat_id]


def refuse(code, description, **parameters):
    return code, {"ok": False, "error_code": code, "description": description, "parameters": parameters}


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")  # also for the programs started below
    s = StandIn()
    s.start()
    yield s
    s.stop()


class World:
    """The notifier on a pretend clock, plus the detector's side of the files."""

    def __init__(self, folder, server):
        self.folder, self.server = folder, server
        self.now = 1000.0
        self.shared = SharedFiles(folder / "data", folder / "live", clock=self.clock, monotonic=lambda: self.now)
        self.state = DetectorState(cpu_temp_c=55.0)  # what the detector reports. None when it isn't running
        self.count = 0
        self.queue = None
        self.devices = []  # the siren and water programs, when they run

    def clock(self):
        return 1_800_000_000.0 + self.now

    def start(self, chat_ids=(ANN,)):
        self.queue = Queue(self.folder / "data" / "notifier.sqlite3")
        self.notifier = Notifier(self.shared, self.queue, Telegram(TOKEN, self.server.url), chat_ids,
                                 clock=self.clock, monotonic=lambda: self.now)

    def stop(self):
        if self.queue:
            self.queue.close()

    def run(self, seconds):
        for _ in range(seconds):
            if self.state:
                self.shared.write_state(self.state)
            for device in self.devices:
                device.step()
            self.notifier.step()
            self.now += 1

    def alarm(self, kind="fire", photo=None):
        self.count += 1
        camera = f"camera {self.count}"
        self.shared.write_alarm(Alarm(id=f"alarm-{self.count:03}", camera=camera, kind=kind,
                                      confidence=0.87, started_at=self.clock()), photo)
        return camera

    def fire(self, *kinds, photo=None):
        """An alarm that is still going on, unlike alarm()."""
        self.alarm(kinds[0], photo)
        self.state = replace(self.state, alarm_id=f"alarm-{self.count:03}", kinds=kinds,
                             alarm_started_at=self.clock())

    def tap(self, action, user_id=ANN, name="Ann", alarm_id=None):
        self.notifier.handle_tap(Tap(id="tap", user_id=user_id, name=name,
                                     data=f"{action}:{alarm_id or f'alarm-{self.count:03}'}"))

    def fire_ends(self):
        self.state = replace(self.state, alarm_id=None, kinds=(), alarm_started_at=None)


@pytest.fixture
def world(tmp_path, server):
    w = World(tmp_path, server)
    w.start()
    yield w
    w.stop()


def cameras(texts):
    return [line.removeprefix("Camera: ") for t in texts for line in t.splitlines() if line.startswith("Camera: ")]


# the normal case -------------------------------------------------------------

def test_an_alarm_is_sent_once(world, server):
    world.alarm()
    world.run(30)

    [text] = server.texts()
    assert text.startswith("🔥 FIRE detected")
    assert "Camera: camera 1" in text and "87%" in text
    assert "late" not in text


def test_everyone_gets_it(world, server):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    world.alarm("smoke")
    world.run(5)

    assert len(server.texts(ANN)) == len(server.texts(BOB)) == 1
    assert "SMOKE" in server.texts(BOB)[0]


def test_at_most_one_message_a_second_to_each_chat(world, server):
    for _ in range(5):
        world.alarm()
    for sent in range(1, 6):
        world.run(1)
        assert len(server.received) == sent


# outages ---------------------------------------------------------------------

def test_alarms_raised_offline_all_arrive_after_reconnecting(world, server):
    server.stop()
    expected = [world.alarm()]
    world.run(90)
    expected.append(world.alarm())
    world.run(90)
    expected.append(world.alarm())
    server.start()
    world.run(20)

    assert cameras(server.texts()) == expected[::-1]  # the newest first
    newest, middle, oldest = server.texts()
    assert "late" not in newest
    assert "from 1 min ago" in middle
    assert "from 3 min ago" in oldest


def test_alarms_raised_offline_arrive_after_a_restart(world, server):
    server.stop()
    before = world.alarm()
    world.run(30)
    world.stop()                    # the notifier goes down with one alarm waiting,
    while_down = world.alarm()      # another comes while it is down,
    world.start()                   # and it comes back before the internet does
    world.run(30)
    server.start()
    world.run(20)

    assert cameras(server.texts()) == [while_down, before]


def test_sent_alarms_are_not_sent_again_after_a_restart(world, server):
    world.alarm()
    world.run(5)
    world.stop()
    world.start()
    world.run(30)

    assert len(server.received) == 1


@pytest.mark.parametrize("trouble", [
    lambda chat, text: refuse(502, "Bad Gateway"),
    lambda chat, text: (200, b"<html>Please log in to the hotel Wi-Fi</html>"),
    lambda chat, text: (404, b"not found"),
    lambda chat, text: (200, []),
])
def test_server_trouble_is_retried(world, server, trouble):
    server.answer = trouble
    camera = world.alarm()
    world.run(30)
    server.answer = server.accept
    world.run(11)

    assert cameras(server.texts()) == [camera]


def test_retries_slow_down_but_stay_within_ten_seconds(world, server):
    tries = []
    server.answer = lambda chat, text: (tries.append(world.now), refuse(500, "down"))[1]
    world.alarm()
    world.run(60)

    gaps = [b - a for a, b in pairwise(tries)]
    assert gaps[:3] == [1, 2, 5]
    assert set(gaps[3:]) == {10}


def test_no_answer_means_send_again(world, server, monkeypatch):
    monkeypatch.setattr(telegram_module, "TIMEOUT_S", (0.2, 0.2))

    def accept_but_answer_too_late(chat_id, text):
        answer = server.accept(chat_id, text)
        time.sleep(0.6)
        return answer

    server.answer = accept_but_answer_too_late
    world.alarm()
    world.run(1)
    server.answer = server.accept
    world.run(5)

    assert len(server.received) == 2  # twice, rather than perhaps never


# refusals --------------------------------------------------------------------

def test_one_person_blocking_the_bot_does_not_stop_the_others(world, server):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    blocked = True

    def answer(chat_id, text):
        if chat_id == ANN and blocked:
            return refuse(403, "Forbidden: bot was blocked by the user")
        return server.accept(chat_id, text)

    server.answer = answer
    world.alarm()
    world.run(1)
    assert len(server.texts(BOB)) == 1

    blocked = False
    world.run(61)
    assert len(server.texts(ANN)) == 1  # still arrives once unblocked


def test_waits_as_long_as_telegram_asks(world, server):
    tries = []

    def answer(chat_id, text):
        tries.append(world.now)
        return refuse(429, "Too Many Requests", retry_after=7) if len(tries) == 1 else server.accept(chat_id, text)

    server.answer = answer
    world.alarm()
    world.run(20)

    assert tries[1] - tries[0] == 7
    assert len(server.received) == 1


def test_a_refused_message_does_not_hold_up_the_rest(world, server):
    good = world.alarm()
    bad = world.alarm()
    server.answer = lambda chat, text: refuse(400, "Bad Request") if bad in text else server.accept(chat, text)
    world.run(70)

    assert cameras(server.texts()) == [good]


def test_revoked_token_stops_the_program_and_keeps_the_alarm(world, server):
    server.answer = lambda chat, text: refuse(401, "Unauthorized")
    camera = world.alarm()
    with pytest.raises(BadToken):
        world.run(1)
    world.stop()

    server.answer = server.accept
    world.start()
    world.run(1)
    assert cameras(server.texts()) == [camera]


# photos ----------------------------------------------------------------------

JPEG = b"\xff\xd8 pretend \r\n photo \x00 \xff\xd9"


def test_photo_follows_the_text_as_a_silent_reply(world, server):
    world.alarm()  # an earlier message, so that the numbers differ
    world.run(2)
    world.alarm(photo=JPEG)
    world.run(1)
    assert (len(server.received), server.photos) == (2, [])
    world.run(10)

    [(chat_id, jpeg, fields)] = server.photos
    assert (chat_id, jpeg) == (ANN, JPEG)
    assert fields["disable_notification"] is True
    assert fields["reply_parameters"] == {"message_id": 2, "allow_sending_without_reply": True}
    assert len(server.received) == 2


def test_after_an_outage_every_text_goes_before_any_photo(world, server):
    server.stop()
    for number in (b"1", b"2", b"3"):
        world.alarm(photo=JPEG + number)
    world.run(30)
    server.start()
    world.run(20)

    assert server.order == ["text"] * 3 + ["photo"] * 3
    replies = {jpeg[-1:]: fields["reply_parameters"]["message_id"] for _, jpeg, fields in server.photos}
    assert replies == {b"3": 1, b"2": 2, b"1": 3}  # each photo answers its own text


def test_text_arrives_and_later_alarms_are_on_time_while_photos_fail(world, server):
    server.answer_photo = lambda *args: refuse(502, "Bad Gateway")
    first = world.alarm(photo=JPEG)
    world.run(30)
    second = world.alarm(photo=JPEG)
    world.run(1)

    assert cameras(server.texts()) == [first, second]  # within the same second

    server.answer_photo = server.accept_photo
    world.run(61)
    assert len(server.photos) == 2


@pytest.mark.parametrize("answer, tries", [
    (lambda: refuse(400, "Bad Request: IMAGE_PROCESS_FAILED"), 1),  # it won't get better
    (lambda: refuse(502, "Bad Gateway"), 5),                         # it may
])
def test_how_often_a_photo_is_tried(world, server, answer, tries):
    count = []
    server.answer_photo = lambda *args: (count.append(1), answer())[1]
    world.alarm(photo=JPEG)
    world.run(90)
    assert len(count) == tries


def test_refused_photo_does_not_delay_the_next_alarm(world, server):
    server.answer_photo = lambda *args: refuse(400, "Bad Request: IMAGE_PROCESS_FAILED")
    world.alarm(photo=JPEG)
    world.run(3)
    world.alarm()
    world.run(1)
    assert len(server.received) == 2


def test_waits_as_long_as_telegram_asks_for_photos_too(world, server):
    server.answer_photo = lambda *args: refuse(429, "Too Many Requests", retry_after=7)
    world.alarm(photo=JPEG)
    world.run(2)
    server.answer_photo = server.accept_photo
    world.run(6)
    assert server.photos == []
    world.run(2)
    assert len(server.photos) == 1


def test_deleted_photo_is_skipped_and_the_others_still_arrive(world, server):
    server.stop()
    world.alarm(photo=JPEG + b"1")
    world.alarm(photo=JPEG + b"2")
    world.run(5)
    world.shared.snapshot_path("alarm-002").unlink()  # the one that would go first
    server.start()
    world.run(20)
    assert len(server.received) == 2
    assert [jpeg for _, jpeg, _ in server.photos] == [JPEG + b"1"]


def test_alarm_without_a_photo_is_not_an_error(world, server, caplog):
    world.alarm()
    world.run(5)
    assert len(server.received) == 1
    assert "photo" not in caplog.text


def test_photo_waits_until_its_own_text_has_arrived(world):
    world.queue.add_alarm("a", [ANN], "text", None, photo=True)
    assert world.queue.next_photo(ANN) is None
    world.queue.mark_sent(world.queue.next_text(ANN).id, 55)
    assert world.queue.next_photo(ANN)[1:] == ("a", 55)


def test_waiting_photo_is_sent_once_after_a_restart(world, server):
    world.alarm(photo=JPEG)
    world.run(1)
    world.stop()
    world.start()
    world.run(5)
    world.stop()
    world.start()
    world.run(5)
    assert (len(server.received), len(server.photos)) == (1, 1)


def test_someone_who_blocked_the_bot_does_not_hold_up_photos(world, server):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    server.answer = lambda chat, text: refuse(403, "Forbidden") if chat == ANN else server.accept(chat, text)
    world.alarm(photo=JPEG)
    world.run(5)
    assert [chat for chat, _, _ in server.photos] == [BOB]


# a long alarm ----------------------------------------------------------------

def firsts(server, chat_id=ANN):
    """The first line of each message, without its duration."""
    return [text.splitlines()[0].split(" after ")[0] for text in server.texts(chat_id)]


def test_long_fire_sends_an_update_a_minute_then_an_all_clear(world, server):
    world.fire("fire", "smoke")
    world.run(200)
    world.fire_ends()
    world.run(100)

    alarm, *updates, clear = server.texts()
    assert alarm.startswith("🔥 FIRE")
    assert updates == [f"🔥 Still seeing fire and smoke after {n} min" for n in (1, 2, 3)]
    assert clear.startswith("✅ All clear") and "lasted 3 min" in clear


def test_updates_come_a_minute_apart(world, server):
    world.fire("smoke")
    counts = []
    for _ in range(190):
        world.run(1)
        counts.append(len(server.received))
    arrived = [second for second, (a, b) in enumerate(pairwise([0, *counts])) if b > a]
    assert arrived == [0, 60, 120, 180]


def test_updates_make_a_sound_and_the_all_clear_does_not_and_both_are_replies(world, server):
    world.alarm()
    world.run(3)
    world.fire("fire")
    world.run(70)
    world.fire_ends()
    world.run(10)

    _, alarm, update, clear = server.fields
    assert [m["disable_notification"] for m in (alarm, update, clear)] == [False, False, True]
    assert "reply_parameters" not in alarm
    for message in (update, clear):
        assert message["reply_parameters"] == {"message_id": 2, "allow_sending_without_reply": True}


def test_short_gap_is_not_an_all_clear(world, server):
    """Such as a detector that restarts, and needs a moment to see the fire again."""
    world.fire("fire")
    world.run(10)
    world.fire_ends()
    world.run(4)
    world.fire("fire")
    world.run(10)
    assert firsts(server) == ["🔥 FIRE detected"] * 2


def test_no_all_clear_while_the_camera_or_detector_is_out(world, server):
    world.fire("fire")
    world.run(10)
    world.fire_ends()
    world.state = replace(world.state, camera_ok=False)
    world.run(100)
    world.state = None
    world.run(100)
    assert not any("All clear" in text for text in server.texts())

    world.state = DetectorState()
    world.run(30)
    assert sum("All clear" in text for text in server.texts()) == 1


def test_no_updates_while_the_camera_is_out(world, server):
    world.fire("fire")
    world.state = replace(world.state, camera_ok=False)
    world.run(200)
    assert not any("Still seeing" in text for text in server.texts())


def test_restart_in_the_middle_still_gives_the_all_clear(world, server):
    world.fire("fire")
    world.run(100)
    world.stop()
    world.fire_ends()
    world.start()
    world.run(10)
    assert "lasted 1 min" in server.texts()[-1]
    world.stop()
    world.start()
    world.run(100)
    assert sum("All clear" in text for text in server.texts()) == 1


def test_offline_updates_do_not_pile_up(world, server):
    server.stop()
    world.fire("fire")
    world.run(600)
    server.start()
    world.run(11)
    assert firsts(server) == ["⏱ Sent late. This is from 10 min ago.", "🔥 Still seeing fire"]

    server.stop()
    world.run(300)
    world.fire_ends()
    world.run(30)
    server.start()
    world.run(20)
    assert firsts(server)[2:] == ["✅ All clear: the camera no longer sees fire or smoke. The alarm lasted 15 min."]


def test_alarm_goes_before_notices(world, server):
    server.stop()
    world.alarm()
    world.state = replace(world.state, camera_ok=False)
    world.run(30)
    server.start()
    world.run(12)
    assert "FIRE" in server.texts()[0]
    assert "Camera lost" in server.texts()[1]


def test_notice_never_overtakes_its_own_alarm(world, server):
    server.answer = lambda chat, text: refuse(400, "Bad Request")
    world.fire("fire")
    world.run(1)
    server.answer = server.accept  # tried again after a minute, when an update is waiting too
    world.run(70)
    assert firsts(server) == ["⏱ Sent late. This is from 1 min ago.", "🔥 Still seeing fire"]
    assert server.fields[1]["reply_parameters"]["message_id"] == 1


def test_alarm_whose_file_could_not_be_saved_is_still_sent(world, server):
    world.state = DetectorState(alarm_id="alarm-lost", kinds=("fire",), alarm_started_at=world.clock())
    world.run(5)
    [text] = server.texts()
    assert "FIRE detected" in text and "couldn't be saved" in text


def test_old_state_from_a_dead_detector_starts_nothing(world, server):
    world.shared.write_state(DetectorState(alarm_id="alarm-old", kinds=("fire",), alarm_started_at=world.clock()))
    world.state = None
    world.now += 30
    world.run(20)
    assert server.received == []


def test_fire_after_smoke_is_told_at_once_and_only_once(world, server):
    world.fire("smoke")
    world.run(20)
    for kinds in (("fire", "smoke"), ("smoke",), ("fire", "smoke")):
        world.state = replace(world.state, kinds=kinds)
        world.run(2)
        assert firsts(server) == ["💨 SMOKE detected", "🔥 FIRE detected as well. This alarm started with smoke."]
    assert server.fields[1]["disable_notification"] is False
    world.stop()
    world.start()
    world.run(5)
    assert len(server.received) == 2


def test_smoke_after_fire_is_not_a_message_of_its_own(world, server):
    world.fire("fire")
    world.run(10)
    world.state = replace(world.state, kinds=("fire", "smoke"))
    world.run(10)
    assert len(server.received) == 1


# buttons ---------------------------------------------------------------------

def buttons(body):
    """{what it says: what comes back when it is tapped}"""
    return {b["text"]: b["callback_data"] for row in body.get("reply_markup", {}).get("inline_keyboard", [])
            for b in row}


def test_alarm_has_three_buttons_and_updates_have_one(world, server):
    world.fire("fire")
    world.run(70)
    world.fire_ends()
    world.run(10)
    alarm, update, clear = server.fields
    assert buttons(alarm) == {"✋ Acknowledge": "ack:alarm-001", "False alarm": "false_alarm:alarm-001",
                              "Real fire": "real_fire:alarm-001"}
    assert buttons(update) == {"✋ Acknowledge": "ack:alarm-001"}
    assert buttons(clear) == {}


def test_button_data_fits_in_telegrams_limit():
    assert max(len(f"{action}:".encode()) for action in ("ack", "false_alarm", "real_fire")) + 40 <= 64


@pytest.mark.parametrize("action", ["ack", "false_alarm", "real_fire"])
def test_any_answer_stops_the_updates_but_not_the_all_clear(world, server, action):
    world.fire("fire")
    world.run(70)
    world.tap(action)
    world.run(300)
    assert len(server.received) == 2
    world.fire_ends()
    world.run(10)
    assert "All clear" in server.texts()[-1]
    assert "won't get more updates" in server.notes[0]


def test_acknowledging_only_stops_your_own_updates(world, server):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    world.fire("fire")
    world.run(10)
    world.tap("ack")
    world.run(120)
    assert (len(server.texts(ANN)), len(server.texts(BOB))) == (1, 3)

    edits = {body["chat_id"]: body for body in server.edits}
    assert len(server.edits) == 2
    for body in edits.values():  # Bob sees that Ann knows
        assert body["text"].startswith("🔥 FIRE detected") and "👁 Seen by Ann at " in body["text"]
    assert "✋ Acknowledge" not in buttons(edits[ANN])
    assert "✋ Acknowledge" in buttons(edits[BOB])
    assert "False alarm" in buttons(edits[ANN])


def test_update_still_waiting_when_you_acknowledge_is_dropped(world, server):
    world.fire("fire")
    world.run(55)
    server.stop()
    world.run(10)  # an update is waiting now
    world.tap("ack")
    server.start()
    world.run(30)
    assert len(server.received) == 1


def test_acknowledged_smoke_does_not_hide_the_fire(world, server):
    world.fire("smoke")
    world.run(10)
    world.tap("ack")
    world.run(100)
    assert len(server.received) == 1

    world.state = replace(world.state, kinds=("fire", "smoke"))
    world.run(1)
    assert "FIRE detected as well" in server.texts()[-1]
    world.run(70)
    assert "Still seeing fire and smoke" in server.texts()[-1]
    assert "✋ Acknowledge" in buttons(server.edits[-1])  # it can be tapped again
    world.tap("ack")
    count = len(server.received)
    world.run(200)
    assert len(server.received) == count


def test_acknowledged_stays_so_after_a_restart(world, server):
    world.fire("fire")
    world.run(10)
    world.tap("ack")
    world.stop()
    world.start()
    world.run(200)
    assert len(server.received) == 1
    assert len(server.edits) == 1


def test_labels_are_saved_with_the_alarm_and_can_be_changed(world, server):
    world.alarm(photo=JPEG)
    world.run(5)
    world.tap("real_fire")
    world.run(2)
    world.tap("false_alarm", name="Ann B")
    world.run(2)

    label = world.shared.read_labels()["alarm-001"]
    assert (label.label, label.by) == ("false_alarm", "Ann B")
    assert world.shared.snapshot_path("alarm-001").exists()
    assert "🏷 Real fire, says Ann" in server.edits[0]["text"]
    assert "🏷 False alarm, says Ann B" in server.edits[1]["text"]
    assert list(buttons(server.edits[1])) == ["✓ False alarm", "Real fire"]


def test_tapping_twice_changes_nothing(world, server):
    world.alarm()
    world.run(3)
    for _ in range(3):
        world.tap("false_alarm")
    world.run(5)
    assert len(world.shared.labels_path.read_text().splitlines()) == 1
    assert len(server.edits) == 1
    assert len(server.notes) == 3


@pytest.mark.parametrize("action", ["ack", "false_alarm", "real_fire"])
def test_taps_from_other_accounts_are_ignored(world, server, caplog, action):
    world.fire("fire")
    world.run(10)
    world.tap(action, user_id=999, name="Eve")
    world.run(60)
    assert "Still seeing" in server.texts()[-1]
    assert (server.notes, server.edits, world.shared.read_labels()) == ([], [], {})
    assert "ignored a tap from user 999" in caplog.text


@pytest.mark.parametrize("data", ["ack:alarm-999", "open_water:alarm-999", "silence:alarm-999", "false_alarm:../../x", "ack", "", ":::"])
def test_unknown_buttons_do_nothing(world, server, data):
    world.alarm()
    world.run(3)
    world.notifier.handle_tap(Tap(id="tap", user_id=ANN, name="Ann", data=data))
    world.run(3)
    assert server.notes == ["I don't know this alarm any more"]
    assert (server.edits, world.shared.read_labels()) == ([], {})


def test_answer_that_can_not_be_saved_says_so(world, server, monkeypatch):
    def full(*args):
        raise OSError("No space left on device")

    world.alarm()
    world.run(3)
    monkeypatch.setattr(world.shared, "add_label", full)
    world.tap("false_alarm")
    world.run(3)
    assert "Couldn't save" in server.notes[0]
    assert server.edits == []


def test_edits_are_retried_and_do_not_hold_up_alarms(world, server):
    world.alarm()
    world.run(3)
    accept = server.answer_edit
    server.answer_edit = lambda body: refuse(502, "Bad Gateway")
    world.tap("ack")
    world.run(10)
    world.alarm()
    world.run(1)
    assert len(server.received) == 2
    server.answer_edit = accept
    world.run(61)
    assert len(server.edits) == 1


def test_message_that_was_deleted_is_not_edited_forever(world, server):
    tries = []
    server.answer_edit = lambda body: (tries.append(1), refuse(400, "message to edit not found"))[1]
    world.alarm(photo=JPEG)
    world.run(1)
    world.tap("ack")
    world.run(60)
    assert len(tries) == 1
    assert len(server.photos) == 1


def test_answer_while_bob_is_unreachable_is_in_his_first_message(world, server):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    server.answer = lambda chat, text: refuse(403, "Forbidden") if chat == BOB else server.accept(chat, text)
    world.alarm()
    world.run(3)
    world.tap("false_alarm")
    server.answer = server.accept
    world.run(70)
    assert "🏷 False alarm, says Ann" in server.texts(BOB)[0]
    assert [body["chat_id"] for body in server.edits] == [ANN]


# siren and water -------------------------------------------------------------

@pytest.fixture
def siren(world):
    output = SimulatedOutput("siren")
    world.devices.append(Siren(world.shared, output, monotonic=lambda: world.now))
    return output


@pytest.fixture
def valve(world):
    output = SimulatedOutput("water")
    world.devices.append(Water(world.shared, output, monotonic=lambda: world.now))
    return output


def press(world, words, user_id=ANN, name="Ann"):
    """Tap the newest button that says this, wherever this person sees it."""
    shown = {}
    for number, body in enumerate(world.server.fields, 1):
        if body["chat_id"] == user_id:
            shown[number] = buttons(body)
    for body in world.server.edits:
        if body["chat_id"] == user_id:
            shown[body["message_id"]] = buttons(body)
    data = [found[words] for _, found in sorted(shown.items()) if words in found][-1]
    world.notifier.handle_tap(Tap(id="tap", user_id=user_id, name=name, data=data))


def news(server, chat_id=ANN):
    """Messages about the water, without the questions."""
    return [text for text in server.texts(chat_id) if "ater" in text and "Open the water" not in text]


def now_shown(server, message_id=1):
    return [body for body in server.edits if body["message_id"] == message_id][-1]


def test_buttons_only_for_programs_that_run_and_alarms_that_are_on(world, server, siren, valve):
    world.fire("fire")
    world.run(1)
    assert list(buttons(server.fields[0])) == ["✋ Acknowledge", "🔇 Silence siren", "💧 Open water",
                                               "False alarm", "Real fire"]
    world.run(62)
    assert list(buttons(server.fields[1])) == ["✋ Acknowledge", "🔇 Silence siren", "💧 Open water"]
    assert server.edits == []
    world.devices.clear()  # both programs stop
    world.run(12)
    assert list(buttons(now_shown(server))) == ["✋ Acknowledge", "False alarm", "Real fire"]


def test_buttons_go_away_when_the_alarm_is_over(world, server, siren, valve):
    world.fire("fire")
    world.run(10)
    world.fire_ends()
    world.run(10)
    [edit] = server.edits
    assert list(buttons(edit)) == ["✋ Acknowledge", "False alarm", "Real fire"]


def test_silence_button_silences_and_everyone_sees_who_did_it(world, server, siren):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    world.fire("fire")
    world.run(5)
    assert siren.is_on
    press(world, "🔇 Silence siren")
    world.run(3)
    assert not siren.is_on
    assert server.notes == ["Silencing the siren"]
    assert {body["chat_id"] for body in server.edits} == {ANN, BOB}
    for body in server.edits:
        assert "🔇 Siren silenced by Ann at " in body["text"]
        assert "🔇 Silence siren" not in buttons(body)
        assert "✋ Acknowledge" in buttons(body)  # silencing doesn't stop the updates

    world.fire_ends()
    world.run(20)
    world.tap("false_alarm")
    world.run(3)
    assert "🔇 Siren silenced by Ann at " in server.edits[-1]["text"]  # also when it's over


def test_silencing_from_home_shows_too(world, server, siren):
    world.fire("fire")
    world.run(5)
    world.shared.send_request("siren", on=False, by="Home")
    world.run(3)
    assert "🔇 Siren silenced from the Home app at " in now_shown(server)["text"]
    world.tap("silence")  # on a screen that didn't update yet
    assert server.notes == ["The siren is already silenced"]


def test_fire_after_silenced_smoke_brings_the_button_back(world, server, siren):
    world.fire("smoke")
    world.run(5)
    press(world, "🔇 Silence siren")
    world.run(5)
    world.state = replace(world.state, kinds=("fire", "smoke"))
    world.shared.write_state(world.state)
    world.notifier.step()  # the notifier sees the fire before the siren does
    assert "🔇 Silence siren" in buttons(server.fields[-1])
    world.run(3)
    assert siren.is_on
    assert "🔇 Silence siren" in buttons(now_shown(server))
    assert "silenced" not in now_shown(server)["text"]
    press(world, "🔇 Silence siren", name="Bob")
    world.run(3)
    assert not siren.is_on
    assert "silenced by Bob" in now_shown(server)["text"]


def test_old_button_does_not_silence_a_new_alarm(world, server, siren):
    world.fire("fire")
    world.run(5)
    world.fire_ends()
    world.run(10)
    world.fire("fire")
    world.run(5)
    world.tap("silence", alarm_id="alarm-001")
    world.run(3)
    assert siren.is_on
    assert server.notes == ["This alarm is over"]
    world.tap("false_alarm", alarm_id="alarm-001")
    world.run(2)
    assert "🔇 Silence siren" not in buttons(now_shown(server))


def test_silencing_that_can_not_work_says_so(world, server, siren, monkeypatch):
    world.fire("fire")
    world.run(5)
    monkeypatch.setattr(world.shared, "send_request", full_disk)
    press(world, "🔇 Silence siren")
    assert "Couldn't silence" in server.alerts[0]
    world.devices.clear()
    world.run(12)
    world.tap("silence")
    assert "isn't running" in server.alerts[1]


def full_disk(*args, **kwargs):
    raise OSError("No space left on device")


def test_water_opens_only_after_a_yes_and_everyone_hears_about_it(world, server, valve):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    world.run(5)
    assert not valve.is_on
    assert "Never on burning oil" in server.texts(ANN)[-1]
    assert not any("Open the water" in text for text in server.texts(BOB))

    press(world, "Yes, open the water")
    world.run(2)
    assert valve.is_on
    assert "⛔ Stop water" in buttons(now_shown(server, 3))  # right where Ann said yes
    for chat_id in (ANN, BOB):
        assert news(server, chat_id) == ["💧 Water opened by Ann. It closes by itself after 30 seconds."]
    assert "⛔ Stop water" in buttons(now_shown(server)) and "💧 Open water" not in buttons(now_shown(server))

    world.run(35)
    assert not valve.is_on
    for chat_id in (ANN, BOB):
        assert news(server, chat_id)[1:] == ["✅ The water is closed again. It was open for 30 seconds."]
    assert "💧 Open water" in buttons(now_shown(server))
    assert MAX_OPEN_S == 30  # the messages say so


def test_anyone_can_stop_the_water_with_one_tap(world, server, valve):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    world.shared.send_request("water", on=True, by="Home")  # without an alarm
    world.run(3)
    assert valve.is_on
    assert news(server, BOB) == ["💧 Water opened from the Home app. It closes by itself after 30 seconds."]
    press(world, "⛔ Stop water", user_id=BOB, name="Bob")
    world.run(3)
    assert not valve.is_on
    assert news(server, BOB)[1:] == ["✅ The water is closed again. It was open for 3 seconds."]
    assert server.notes == ["Stopping the water"]
    assert buttons(server.fields[-1]) == {}


@pytest.mark.parametrize("seconds, opens", [(29, True), (30, False), (600, False)])
def test_late_yes_does_not_open_the_water(world, server, valve, seconds, opens):
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    yes = buttons(server.fields[-1])["Yes, open the water"]
    world.now += seconds  # nothing runs meanwhile, as in a long outage
    world.notifier.handle_tap(Tap(id="tap", user_id=ANN, name="Ann", data=yes))
    world.shared.write_water(world.shared.read_water())
    world.run(2)
    assert valve.is_on == opens


def test_unanswered_question_says_that_nothing_opened(world, server, valve):
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    world.run(40)
    [edit] = [body for body in server.edits if body["message_id"] == 2]
    assert "didn't open the water" in edit["text"] and buttons(edit) == {}
    press(world, "💧 Open water")  # and it can be asked again
    press(world, "Yes, open the water")
    world.run(2)
    assert valve.is_on


def test_each_yes_counts_once_and_only_for_the_newest_question(world, server, valve):
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    old = buttons(server.fields[-1])["Yes, open the water"]
    press(world, "💧 Open water")
    new = buttons(server.fields[-1])["Yes, open the water"]
    world.notifier.handle_tap(Tap(id="tap", user_id=ANN, name="Ann", data=old))
    world.run(2)
    assert not valve.is_on and "Too late" in server.alerts[-1]
    world.notifier.handle_tap(Tap(id="tap", user_id=ANN, name="Ann", data=new))
    world.run(2)
    press(world, "⛔ Stop water")
    world.run(2)
    world.notifier.handle_tap(Tap(id="tap", user_id=ANN, name="Ann", data=new))
    world.run(2)
    assert not valve.is_on


def test_question_can_not_be_answered_by_someone_else_or_after_a_restart(world, server, valve):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    yes = buttons(server.fields[-1])["Yes, open the water"]
    world.notifier.handle_tap(Tap(id="tap", user_id=BOB, name="Bob", data=yes))
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    world.run(1)
    world.notifier.handle_tap(Tap(id="tap", user_id=ANN, name="Ann", data=yes))
    world.run(3)
    assert not valve.is_on


def test_cancel_leaves_the_water_closed(world, server, valve):
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    yes = buttons(server.fields[-1])["Yes, open the water"]
    press(world, "Cancel")
    world.notifier.handle_tap(Tap(id="tap", user_id=ANN, name="Ann", data=yes))
    world.run(5)
    assert not valve.is_on
    assert "Cancelled" in now_shown(server, 2)["text"] and buttons(now_shown(server, 2)) == {}
    assert news(server) == []


@pytest.mark.parametrize("data", ["silence:alarm-001", "open_water:alarm-001", "yes_water:x", "stop_water"])
def test_strangers_can_not_touch_the_siren_or_the_water(world, server, siren, valve, data):
    world.fire("fire")
    world.shared.send_request("water", on=True, by="Home")
    world.run(3)
    count = len(server.received)
    tap = Tap(id="tap", user_id=999, name="Eve", data=data)
    world.notifier.stop_water_at_once(tap)
    world.notifier.handle_tap(tap)
    world.run(3)
    assert siren.is_on and valve.is_on
    assert (server.notes, len(server.received)) == ([], count)


def test_valve_that_does_not_open_is_reported_every_time(world, server, valve, monkeypatch):
    def broken(on):
        if on:
            raise OSError("pin is busy")

    monkeypatch.setattr(valve, "set", broken)
    world.fire("fire")
    world.run(5)
    for _ in range(2):  # the second time, its status looks the same as before
        press(world, "💧 Open water")
        press(world, "Yes, open the water")
        world.run(8)
    assert news(server) == ["⚠️ The water didn't open: pin is busy"] * 2
    world.stop()
    world.start()
    world.run(5)
    assert len(news(server)) == 2  # old news after a restart


def test_valve_that_does_not_close_is_reported_until_it_does(world, server, valve, monkeypatch):
    world.shared.send_request("water", on=True, by="Home")
    world.run(3)
    works = valve.set

    def stuck(on):
        if not on:
            raise OSError("pin is busy")

    monkeypatch.setattr(valve, "set", stuck)
    world.run(60)
    assert len(news(server)) == 2
    assert "may still be running. Close the tap by hand!" in news(server)[1]
    assert "⛔ Stop water" in buttons(server.fields[-1])
    assert not server.fields[-1]["disable_notification"]
    monkeypatch.setattr(valve, "set", works)
    world.run(5)
    assert news(server)[2].startswith("✅ The water is closed again. It was open for 6")


def test_water_program_that_stops_while_open_is_reported_once(world, server, valve):
    world.shared.send_request("water", on=True, by="Home")
    world.run(3)
    world.devices.clear()
    world.run(30)
    assert len(news(server)) == 2
    assert "close the tap by hand" in news(server)[1]


def test_water_program_that_stops_before_it_opens_is_reported(world, server, valve):
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    press(world, "Yes, open the water")
    world.devices.clear()
    world.run(20)
    assert news(server) == ["⚠️ There is no sign that the water opened. Check it."]


def test_stopping_right_after_yes_is_not_a_failure(world, server, valve):
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    press(world, "Yes, open the water")
    press(world, "⛔ Stop water")
    world.run(10)
    assert news(server) == []


def test_restart_while_the_water_is_open_still_says_that_it_closed(world, server, valve):
    world.shared.send_request("water", on=True, by="Home")
    world.run(3)
    world.stop()
    world.start()
    world.run(40)
    assert len(news(server)) == 2 and "closed again" in news(server)[1]


def test_water_that_can_not_be_asked_says_so(world, server, valve, monkeypatch):
    world.tap("stop_water")
    assert "Close the tap by hand!" in server.alerts[0]  # the notifier hasn't seen the program yet
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    monkeypatch.setattr(world.shared, "send_request", full_disk)
    press(world, "Yes, open the water")
    assert "can't be opened from here" in server.alerts[1]
    world.tap("stop_water")
    assert "Close the tap by hand!" in server.alerts[2]
    monkeypatch.undo()
    world.devices.clear()
    world.run(12)
    world.tap("open_water")
    assert "isn't running" in server.alerts[3]
    assert news(server) == []


def test_stop_water_is_sent_even_when_its_program_seems_dead(world, server, valve):
    world.shared.send_request("water", on=True, by="Home")
    [water] = world.devices
    water.step()
    assert valve.is_on
    world.tap("stop_water")  # the notifier hasn't looked yet
    water.step()
    assert not valve.is_on


def test_water_that_is_open_is_not_opened_again(world, server, valve):
    world.fire("fire")
    world.run(5)
    world.shared.send_request("water", on=True, by="Home")
    world.run(1)
    count = len(server.received)
    world.tap("open_water")
    assert server.notes == ["The water is already open"]
    assert len(server.received) == count


def test_question_that_can_not_be_sent_says_so(world, server, valve):
    world.fire("fire")
    world.run(5)
    server.answer = lambda chat, text: refuse(502, "Bad Gateway")
    world.tap("open_water")
    assert "tap again" in server.alerts[0]


def test_label_is_on_the_water_messages_too(world, server, valve):
    world.notifier._label = "TEST\n"
    world.fire("fire")
    world.run(5)
    press(world, "💧 Open water")
    press(world, "Yes, open the water")
    world.run(3)
    assert len(server.received) == 3
    assert all(body["text"].startswith("TEST\n") for body in server.fields + server.edits)


# receiving taps --------------------------------------------------------------

@pytest.fixture
def listener(server):
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        time.sleep(0.02)

    listener = TapListener(Telegram(TOKEN, server.url), sleep=sleep)
    listener.waits = waits
    yield listener
    server.answer_updates = lambda body: refuse(401, "the test is over")  # ends the thread
    while listener.taps.unfinished_tasks:
        listener.taps.task_done()
    listener.join(5)


def test_taps_come_in_and_are_confirmed_only_after_they_are_handled(server, listener):
    server.updates.append({"update_id": 499, "message": {"text": "hello bot"}})  # not a tap, so skipped
    server.updates[0]["update_id"] = 400
    server.tap(ANN, "ack:alarm-001", name="Ann\n  Smith" + "x" * 100)
    listener.start()
    tap = listener.taps.get(timeout=5)
    assert (tap.user_id, tap.data) == (ANN, "ack:alarm-001")
    assert tap.name.startswith("Ann Smithx") and len(tap.name) == 40

    time.sleep(0.2)
    assert server.confirmed == 0  # if we crashed now, Telegram would send it again
    listener.taps.task_done()
    wait_until(lambda: server.confirmed == 502)
    server.tap(ANN, "ack:alarm-002")
    server.updates[-1]["update_id"] = 502
    assert listener.taps.get(timeout=5).data == "ack:alarm-002"


def test_a_long_quiet_wait_is_not_an_error(server, listener, monkeypatch):
    monkeypatch.setattr(telegram_module, "TIMEOUT_S", (0.2, 0.2))

    def hold(body):
        time.sleep(0.5)
        return server.give_updates(body)

    server.answer_updates = hold
    server.tap(ANN, "ack:alarm-001")
    listener.start()
    listener.taps.get(timeout=5)
    assert listener.waits == []


@pytest.mark.parametrize("trouble, wait", [
    (lambda body: refuse(502, "Bad Gateway"), 5),
    (lambda body: refuse(409, "Conflict: terminated by other getUpdates request"), 30),
    (lambda body: (200, {"ok": True, "result": [{"surprise": 1}]}), 30),
])
def test_listener_keeps_trying(server, listener, caplog, trouble, wait):
    server.answer_updates = trouble
    listener.start()
    wait_until(lambda: len(listener.waits) >= 2)
    assert set(listener.waits) == {wait}
    server.answer_updates = server.give_updates
    server.tap(ANN, "ack:alarm-001")
    assert listener.taps.get(timeout=5).user_id == ANN
    assert ("another notifier" in caplog.text) == (wait == 30 and "Conflict" in caplog.text)


def test_tap_is_still_passed_on_when_acting_at_once_fails(server, caplog):
    def broken(tap):
        raise OSError("No space left on device")

    TapListener(Telegram(TOKEN, server.url), at_once=broken).start()
    listener = [t for t in threading.enumerate() if t.name == "tap-listener"][-1]
    server.tap(ANN, "stop_water")
    assert listener.taps.get(timeout=5).data == "stop_water"
    assert "couldn't act on a tap at once" in caplog.text


def test_listener_passes_on_a_bad_token(server, listener):
    server.answer_updates = lambda body: refuse(401, "Unauthorized")
    listener.start()
    assert isinstance(listener.taps.get(timeout=5), BadToken)
    listener.taps.task_done()


# device trouble --------------------------------------------------------------

LOST = {"camera_ok": False}
HOT = {"cpu_temp_c": 82.4}


@pytest.mark.parametrize("trouble, warning, over", [
    (LOST, "📷 Camera lost", "👍 The camera is back"),
    (HOT, "🌡 The Pi is too hot: 82 °C", "👍 The Pi has cooled down to 55 °C"),
])
def test_warns_once_and_says_when_it_is_over(world, server, trouble, warning, over):
    fine = world.state
    world.run(5)
    world.state = replace(fine, **trouble)
    world.run(9)
    assert server.received == []
    world.run(300)
    assert len(server.received) == 1
    world.state = fine
    world.run(100)

    first, last = server.texts()
    assert first.startswith(warning) and last.startswith(over)
    assert [m["disable_notification"] for m in server.fields] == [False, True]


@pytest.mark.parametrize("trouble", [LOST, HOT])
def test_hiccups_are_not_reported(world, server, trouble):
    fine = world.state
    for _ in range(5):
        world.state = replace(fine, **trouble)
        world.run(8)
        world.state = fine
        world.run(8)
    assert server.received == []


@pytest.mark.parametrize("trouble", [LOST, HOT])
def test_a_moment_of_calm_does_not_end_the_trouble(world, server, trouble):
    fine = world.state
    for _ in range(5):
        world.state = replace(fine, **trouble)
        world.run(12)
        world.state = fine
        world.run(8)
    assert len(server.received) == 1


def test_temperature_around_the_limit_warns_once(world, server):
    for temp in (81.0, 79.0) * 5:
        world.state = replace(world.state, cpu_temp_c=temp)
        world.run(15)
    assert len(server.received) == 1


def test_no_temperature_is_no_trouble(world, server):
    world.state = DetectorState(cpu_temp_c=None)
    world.run(100)
    assert server.received == []


def test_stopped_detector_is_reported_within_seconds(world, server):
    world.run(5)
    world.state = None
    world.run(10)
    assert server.received == []
    world.run(3)
    assert "detector isn't running" in server.texts()[0]
    assert "alarm was on" not in server.texts()[0]
    world.run(300)
    assert len(server.received) == 1

    world.state = DetectorState()
    world.run(30)
    assert "running again after 5 min" in server.texts()[1]


def test_detector_that_stops_during_an_alarm_says_so(world, server):
    world.fire("fire")
    world.run(5)
    world.state = None
    world.run(100)
    assert firsts(server) == ["🔥 FIRE detected",
                              "⚠️ The detector isn't running. You won't be warned of a fire until it is."]
    assert "alarm was on when it stopped" in server.texts()[1]


def test_detector_gets_two_minutes_to_start(world, server):
    world.state = None
    world.run(120)
    assert server.received == []
    world.run(2)
    assert "detector isn't running" in server.texts()[0]


def test_trouble_that_ends_while_the_notifier_is_down_is_closed(world, server):
    fine = world.state
    world.state = replace(fine, **LOST)
    world.run(20)
    world.stop()
    world.state = fine
    world.start()
    world.run(20)
    assert firsts(server) == ["📷 Camera lost. You won't be warned of a fire until it is back.", "👍 The camera is back"]


CLEAR = "✅ All clear: the camera no longer sees fire or smoke. The alarm lasted"
FAKE_CASES = {
    "alarm": ["🔥 FIRE detected", f"{CLEAR} less than a minute."],
    "long-fire": ["💨 SMOKE detected", "🔥 FIRE detected as well. This alarm started with smoke.", *["🔥 Still seeing fire and smoke"] * 2, f"{CLEAR} 2 min."],
    "camera-lost": ["📷 Camera lost. You won't be warned of a fire until it is back.", "👍 The camera is back"],
    "hot": ["🌡 The Pi is too hot: 84 °C. It may slow down or stop. Check its fan, and that air can reach it.",
            "👍 The Pi has cooled down to 55 °C"],
    "killed": ["🔥 FIRE detected", "⚠️ The detector isn't running. You won't be warned of a fire until it is."],
}


@pytest.mark.parametrize("cases", [[name] for name in CASES] + [list(CASES)], ids="-then-".join)
def test_each_fake_case_gives_the_right_messages(world, server, cases):
    """The fake detector and the notifier together, as you would run them. Also one after another."""
    world.state = None  # the fake detector writes the state here
    fake = FakeDetector(world.shared, clock=world.clock, monotonic=lambda: world.now,
                        sleep=lambda _: world.run(1), say=lambda text: None)
    for name in cases:
        fake.play(CASES[name])
    if cases[-1] != "killed":
        fake.play(CASES["alarm"][:1] * 4)  # all fine for a while
    world.run(8 if cases[-1] != "killed" else 30)
    got, expected = firsts(server), [message for name in cases for message in FAKE_CASES[name]]
    if len(cases) > 1:  # an alarm may overtake the end of the case before it
        got, expected = sorted(got), sorted(expected)
    assert got == expected


def test_label_marks_every_message(world, server):
    world.notifier._label = "TEST\n"
    world.fire("fire")
    world.run(70)
    world.state = replace(world.state, camera_ok=False)
    world.run(20)
    assert len(server.received) == 3
    assert all(text.startswith("TEST\n") for text in server.texts())


@pytest.mark.parametrize("seconds, words", [
    (-5, "less than a minute"), (59, "less than a minute"), (60, "1 min"), (7199, "119 min"), (7200, "2 hours")])
def test_duration(seconds, words):
    assert duration(seconds) == words


# the queue -------------------------------------------------------------------

OLD_COLUMNS = "id INTEGER PRIMARY KEY, alarm_id TEXT, chat_id INTEGER, text TEXT, about_time REAL, " \
              "refusals INTEGER NOT NULL DEFAULT 0, message_id INTEGER"
OLD_VERSIONS = {
    "texts only": OLD_COLUMNS,
    "with photos": f"{OLD_COLUMNS}, part TEXT NOT NULL DEFAULT 'text', gave_up INTEGER NOT NULL DEFAULT 0",
    "with notices": f"{OLD_COLUMNS}, part TEXT NOT NULL DEFAULT 'text', gave_up INTEGER NOT NULL DEFAULT 0, "
                    "topic TEXT, silent INTEGER NOT NULL DEFAULT 0",
    "with answers": f"{OLD_COLUMNS}, part TEXT NOT NULL DEFAULT 'text', gave_up INTEGER NOT NULL DEFAULT 0, "
                    "topic TEXT, silent INTEGER NOT NULL DEFAULT 0, stale INTEGER NOT NULL DEFAULT 0",
}


@pytest.mark.parametrize("version", OLD_VERSIONS)
def test_queue_from_earlier_versions_is_upgraded(world, server, tmp_path, version):
    """Alarms already sent stay sent, and unsent ones still arrive."""
    world.stop()
    path = tmp_path / "data" / "notifier.sqlite3"
    path.unlink()
    old = sqlite3.connect(path)
    old.execute(f"CREATE TABLE messages ({OLD_VERSIONS[version]})")
    if version in ("with notices", "with answers"):
        old.execute("CREATE TABLE ongoing (topic TEXT PRIMARY KEY, since REAL NOT NULL, alarm_id TEXT)")
    row = "INSERT INTO messages (id, alarm_id, chat_id, text, refusals, message_id"
    old.execute(f"{row}) VALUES (1, 'alarm-001', 111, 'sent before', 0, 55)")
    old.execute(f"{row}) VALUES (3, 'alarm-002', 111, 'still waiting', 1, NULL)")
    if version != "texts only":
        old.execute(f"{row}, part) VALUES (2, 'alarm-001', 111, NULL, 0, 56, 'photo')")
    old.commit()
    old.close()
    world.alarm(photo=JPEG)
    world.alarm(photo=JPEG)

    for _ in range(2):  # the second start finds the new kind of queue
        world.start()
        world.run(5)
        world.stop()
    assert server.texts() == ["still waiting"]
    assert server.photos == []

    world.start()
    world.tap("ack", alarm_id="alarm-001")
    world.run(5)
    [edit] = server.edits
    assert edit["message_id"] == 55 and "Seen by Ann" in edit["text"]


def test_unreadable_alarm_is_still_reported(world, server):
    world.shared.alarms_dir.mkdir(parents=True)
    (world.shared.alarms_dir / "alarm-broken.json").write_text("{")
    world.run(5)

    [text] = server.texts()
    assert "ALARM" in text and "alarm-broken" in text


def test_people_taken_off_the_list_get_nothing_more(world, server):
    world.stop()
    world.start(chat_ids=(ANN, BOB))
    server.stop()
    world.alarm()
    world.run(5)
    world.stop()
    server.start()
    world.start(chat_ids=(ANN,))
    world.run(20)

    assert len(server.texts(ANN)) == 1
    assert server.texts(BOB) == []


def test_a_second_notifier_is_refused(world, tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        Queue(tmp_path / "data" / "notifier.sqlite3")


# the token -------------------------------------------------------------------

def test_the_token_never_shows_in_errors_or_logs(server, caplog):
    caplog.set_level(logging.DEBUG)
    bot = Telegram(TOKEN, server.url)
    bot.send_text(ANN, "hello")
    seen = []
    server.answer = lambda chat, text: refuse(400, "Bad Request")
    with pytest.raises(Refused) as e:
        bot.send_text(ANN, "hello")
    seen.append(e)
    server.stop()
    bot = Telegram(TOKEN, server.url)
    with pytest.raises(Unreachable) as e:
        bot.send_text(ANN, "hello")
    seen.append(e)

    for e in seen:
        assert TOKEN[:20] not in str(e.getrepr(chain=True, style="short", showlocals=False))
        assert e.value.__context__ is None or e.value.__suppress_context__
    assert TOKEN[:20] not in caplog.text


# the whole program -----------------------------------------------------------

PROGRAM = """
import sys
from dataclasses import replace
from pathlib import Path
from fire_hazard_cnn import notifier as n
from fire_hazard_cnn.settings import Secrets
n.load_secrets = lambda: Secrets(bot_token={token!r}, allowed_user_ids=(111,))
settings = n.load_settings()
n.load_settings = lambda: replace(settings, data_dir=Path({data!r}), live_dir=Path({data!r}) / "live")
real = n.Telegram
n.Telegram = lambda token: real(token, {url!r})
n.TICK_S = 0.05
n.OFFLINE_WAITS_S = (0.1,)
sys.argv = ["notifier"]
n.main()
"""


def wait_until(check, seconds=15):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.05)


def test_the_real_program_survives_being_killed_while_offline(tmp_path, server):
    server.stop()
    shared = SharedFiles(tmp_path / "data", tmp_path / "live")
    code = PROGRAM.format(token=TOKEN, url=server.url, data=str(tmp_path / "data"))
    log_path = tmp_path / "log.txt"

    def raise_alarm(number):
        shared.write_alarm(Alarm(id=f"alarm-{number}", camera=f"camera {number}", kind="fire",
                                 confidence=0.9, started_at=time.time()))

    def start():
        return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=log_path.open("a"))

    raise_alarm(1)
    first = start()
    try:
        wait_until(lambda: "alarm-1 queued" in log_path.read_text())
    finally:
        first.kill()
        first.wait()

    raise_alarm(2)
    second = start()
    try:
        wait_until(lambda: "alarm-2 queued" in log_path.read_text())
        server.start()
        wait_until(lambda: len(server.received) >= 2)
        time.sleep(0.5)
        second.send_signal(signal.SIGINT)
        assert second.wait(10) == 0
    finally:
        second.kill()

    assert sorted(cameras(server.texts())) == ["camera 1", "camera 2"]
    assert TOKEN[:20] not in log_path.read_text()


def test_the_real_program_acts_on_a_tap(tmp_path, server):
    shared = SharedFiles(tmp_path / "data", tmp_path / "live")
    shared.write_alarm(Alarm(id="alarm-1", camera="camera 1", kind="fire", confidence=0.9, started_at=time.time()))
    program = subprocess.Popen([sys.executable, "-c", PROGRAM.format(token=TOKEN, url=server.url,
                                                                     data=str(tmp_path / "data"))])
    try:
        wait_until(server.texts)
        server.tap(ANN, buttons(server.fields[-1])["False alarm"])
        wait_until(lambda: server.edits)
        assert shared.read_labels()["alarm-1"].label == "false_alarm"
        assert server.notes == ["Saved: false alarm. You won't get more updates about this alarm."]
        server.answer_updates = lambda body: refuse(401, "Unauthorized")
        assert program.wait(10) == 1  # a token that is revoked later is noticed too
    finally:
        program.kill()


def test_the_real_program_stops_the_water_while_a_photo_is_being_sent(tmp_path, server):
    shared = SharedFiles(tmp_path / "data", tmp_path / "live")
    sending, sent = threading.Event(), threading.Event()

    def slowly(*args):
        sending.set()
        sent.wait(8)
        return server.accept_photo(*args)

    server.answer_photo = slowly
    shared.write_alarm(Alarm(id="alarm-1", camera="camera 1", kind="fire", confidence=0.9,
                             started_at=time.time()), JPEG)
    program = subprocess.Popen([sys.executable, "-c", PROGRAM.format(token=TOKEN, url=server.url,
                                                                     data=str(tmp_path / "data"))])
    live = SharedFiles(tmp_path / "data", tmp_path / "data" / "live")
    try:
        assert sending.wait(15)
        server.tap(ANN, "stop_water")
        wait_until(lambda: any(r.stops_water for r in live.take_requests("water")), seconds=5)
        assert server.photos == []
    finally:
        sent.set()
        program.kill()


def test_the_real_program_explains_a_bad_token(tmp_path, server):
    server.answer = lambda chat, text: refuse(401, "Unauthorized")
    code = PROGRAM.format(token=TOKEN, url=server.url, data=str(tmp_path / "data"))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=False)

    assert done.returncode == 1
    assert "@BotFather" in done.stderr
    assert TOKEN[:20] not in done.stdout + done.stderr
    assert module.TICK_S == 1.0  # the real program keeps to Telegram's limit
