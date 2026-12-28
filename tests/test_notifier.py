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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise

import pytest

from fire_hazard_cnn import notifier as module
from fire_hazard_cnn import telegram as telegram_module
from fire_hazard_cnn.contract import Alarm, SharedFiles
from fire_hazard_cnn.notifier import Notifier, Queue
from fire_hazard_cnn.telegram import BadToken, Refused, Telegram, Unreachable

TOKEN = "123456789:" + "FAKE-token_for_tests" * 2
ANN, BOB = 111, 222


class StandIn:
    """Answers like Telegram. ``answer`` can be changed to make it misbehave."""

    def __init__(self):
        self.received = []  # (chat_id, text) of each message it accepted
        self.photos = []    # (chat_id, jpeg, fields) of each photo it accepted
        self.order = []     # "text" and "photo", as they arrived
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
                else:
                    body = json.loads(body)
                    status, answer = stand_in.answer(body.get("chat_id"), body.get("text"))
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
        self.shared = SharedFiles(folder / "data", folder / "live")
        self.count = 0
        self.queue = None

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
            self.notifier.step()
            self.now += 1

    def alarm(self, kind="fire", photo=None):
        self.count += 1
        camera = f"camera {self.count}"
        self.shared.write_alarm(Alarm(id=f"alarm-{self.count:03}", camera=camera, kind=kind,
                                      confidence=0.87, started_at=self.clock()), photo)
        return camera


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
    assert "started 1 min ago" in middle
    assert "started 3 min ago" in oldest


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
    monkeypatch.setattr(telegram_module, "TIMEOUT_S", 0.2)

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
    world.queue.add("a", [ANN], "text", None, photo=True)
    assert world.queue.next_photo(ANN) is None
    world.queue.mark_sent(world.queue.next_text(ANN)[0], 55)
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


# the queue -------------------------------------------------------------------

def test_queue_from_before_photos_is_upgraded(world, server, tmp_path):
    """An alarm that was already sent stays sent, without its photo turning up days later."""
    world.stop()
    path = tmp_path / "data" / "notifier.sqlite3"
    path.unlink()
    old = sqlite3.connect(path)
    old.execute("""CREATE TABLE messages (id INTEGER PRIMARY KEY, alarm_id TEXT NOT NULL, chat_id INTEGER NOT NULL,
                   text TEXT NOT NULL, about_time REAL, refusals INTEGER NOT NULL DEFAULT 0, message_id INTEGER,
                   UNIQUE (alarm_id, chat_id))""")
    old.execute("INSERT INTO messages VALUES (1, 'alarm-001', 111, 'sent before', NULL, 0, 55)")
    old.execute("INSERT INTO messages VALUES (2, 'alarm-002', 111, 'still waiting', NULL, 1, NULL)")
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
from fire_hazard_cnn import notifier as n
from fire_hazard_cnn.settings import Secrets
n.load_secrets = lambda: Secrets(bot_token={token!r}, allowed_user_ids=(111,))
real = n.Telegram
n.Telegram = lambda token: real(token, {url!r})
n.TICK_S = 0.05
n.OFFLINE_WAITS_S = (0.1,)
sys.argv = ["notifier", "--data-dir", {data!r}]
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


def test_the_real_program_explains_a_bad_token(tmp_path, server):
    server.answer = lambda chat, text: refuse(401, "Unauthorized")
    code = PROGRAM.format(token=TOKEN, url=server.url, data=str(tmp_path / "data"))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=False)

    assert done.returncode == 1
    assert "@BotFather" in done.stderr
    assert TOKEN[:20] not in done.stdout + done.stderr
    assert module.TICK_S == 1.0  # the real program keeps to Telegram's limit
