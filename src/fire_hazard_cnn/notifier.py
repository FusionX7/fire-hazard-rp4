"""Sends every new alarm to Telegram, and keeps trying until each one has arrived.

The text goes first, because it is small and gets through a weak connection.
The photo follows as a silent reply. A photo never holds up a text.

    uv run python -m fire_hazard_cnn.notifier

To try it with the fake detector, run this in a second terminal:

    uv run python -m fire_hazard_cnn.notifier --data-dir runs/fake/data

Every message goes into a queue on disk (notifier.sqlite3 in the data folder)
before it is sent, and is marked as sent only once Telegram confirms it. So
nothing is lost if the internet, this program or the power goes. The price is
that a message can arrive twice, if the connection drops after Telegram got it
but before we heard back. For a fire alarm, twice is better than never.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from fire_hazard_cnn.contract import ContractError, SharedFiles
from fire_hazard_cnn.settings import SettingsError, load_secrets, load_settings
from fire_hazard_cnn.telegram import BadToken, Refused, Telegram, TelegramError, Unreachable

log = logging.getLogger(__name__)

TICK_S = 1.0  # also the limit Telegram sets: one message a second to each chat
OFFLINE_WAITS_S = (1, 2, 5, 10)  # after each failure in a row. The last one repeats
PHOTO_WAITS_S = (2, 5, 15, 60)  # the same, when only the photo fails
REFUSED_WAIT_S = 60.0  # when Telegram says no for one chat, such as "bot was blocked by the user"
LATE_AFTER_S = 60.0


# --------------------------------------------------------------------------- the queue

class Queue:
    """Messages waiting on disk. Only one notifier can have it open."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=1)
        try:
            # Two notifiers would send everything twice, so the first one locks the file.
            # The lock goes away by itself if the program dies.
            self._db.execute("PRAGMA locking_mode = EXCLUSIVE")
            self._db.execute("BEGIN EXCLUSIVE")
            with self._db:
                self._create_table()
        except BaseException:
            self._db.close()
            raise

    def _create_table(self) -> None:
        columns = [row[1] for row in self._db.execute("PRAGMA table_info(messages)")]
        if "part" in columns:
            return
        if columns:  # made before photos were added
            self._db.execute("ALTER TABLE messages RENAME TO old_messages")
        self._db.execute("""
            CREATE TABLE messages (
                id         INTEGER PRIMARY KEY,
                alarm_id   TEXT NOT NULL,
                chat_id    INTEGER NOT NULL,
                part       TEXT NOT NULL,               -- "text" or "photo"
                text       TEXT,
                about_time REAL,                        -- when the alarm started
                refusals   INTEGER NOT NULL DEFAULT 0,
                gave_up    INTEGER NOT NULL DEFAULT 0,  -- 1 for a photo that can't be sent
                message_id INTEGER,                     -- Telegram's number. Empty until sent
                UNIQUE (alarm_id, chat_id, part)
            )""")
        if columns:
            self._db.execute(
                "INSERT INTO messages (id, alarm_id, chat_id, part, text, about_time, refusals, message_id) "
                "SELECT id, alarm_id, chat_id, 'text', text, about_time, refusals, message_id FROM old_messages")
            self._db.execute("DROP TABLE old_messages")

    def close(self) -> None:
        self._db.close()

    def alarm_ids(self) -> set[str]:
        return {row[0] for row in self._db.execute("SELECT DISTINCT alarm_id FROM messages")}

    def add(self, alarm_id: str, chat_ids: Sequence[int], text: str, about_time: float | None, photo: bool) -> None:
        with self._db:  # all of it or nothing
            for chat_id in chat_ids:
                self._db.execute(
                    "INSERT OR IGNORE INTO messages (alarm_id, chat_id, part, text, about_time) "
                    "VALUES (?, ?, 'text', ?, ?)", (alarm_id, chat_id, text, about_time))
                if photo:
                    self._db.execute("INSERT OR IGNORE INTO messages (alarm_id, chat_id, part) "
                                     "VALUES (?, ?, 'photo')", (alarm_id, chat_id))

    def next_text(self, chat_id: int) -> tuple[int, str, float | None] | None:
        """The newest alarm first: after an outage, the fire burning now matters most.

        A refused message goes behind the others, so it can't hold them up.
        """
        return self._db.execute(
            "SELECT id, text, about_time FROM messages "
            "WHERE chat_id = ? AND part = 'text' AND message_id IS NULL "
            "ORDER BY refusals, id DESC LIMIT 1", (chat_id,)).fetchone()

    def next_photo(self, chat_id: int) -> tuple[int, str, int] | None:
        """The newest photo whose text has arrived, with the number of that text to reply to."""
        return self._db.execute(
            "SELECT photo.id, photo.alarm_id, text.message_id FROM messages AS photo "
            "JOIN messages AS text USING (alarm_id, chat_id) "
            "WHERE photo.chat_id = ? AND photo.part = 'photo' AND photo.message_id IS NULL AND NOT photo.gave_up "
            "AND text.part = 'text' AND text.message_id IS NOT NULL "
            "ORDER BY photo.id DESC LIMIT 1", (chat_id,)).fetchone()

    def mark_sent(self, row_id: int, message_id: int) -> None:
        with self._db:
            self._db.execute("UPDATE messages SET message_id = ? WHERE id = ?", (message_id, row_id))

    def mark_refused(self, row_id: int) -> None:
        with self._db:
            self._db.execute("UPDATE messages SET refusals = refusals + 1 WHERE id = ?", (row_id,))

    def give_up(self, row_id: int) -> None:
        with self._db:
            self._db.execute("UPDATE messages SET gave_up = 1 WHERE id = ?", (row_id,))


# --------------------------------------------------------------------------- the words

def alarm_text(kind: str, camera: str, confidence: float, started_at: float) -> str:
    icon = {"fire": "🔥", "smoke": "💨"}[kind]
    return (f"{icon} {kind.upper()} detected\n"
            f"Camera: {camera}\n"
            f"Time: {datetime.fromtimestamp(started_at):%H:%M:%S, %d %b}\n"
            f"Confidence: {confidence:.0%}")


def late_note(about_time: float | None, now: float) -> str:
    """Says so when a message is old, so that an old alarm isn't taken for a new one."""
    if about_time is None or now - about_time < LATE_AFTER_S:
        return ""
    minutes = int((now - about_time) // 60)
    ago = f"{minutes} min" if minutes < 120 else f"{minutes // 60} hours"
    return f"⏱ Sent late: this alarm started {ago} ago.\n\n"


# --------------------------------------------------------------------------- the notifier

class Notifier:
    def __init__(
        self,
        shared: SharedFiles,
        queue: Queue,
        telegram: Telegram,
        chat_ids: Sequence[int],
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._shared = shared
        self._queue = queue
        self._telegram = telegram
        self._chat_ids = tuple(chat_ids)
        self._clock = clock
        self._monotonic = monotonic
        self._queued = queue.alarm_ids()
        self._failures = 0  # in a row, for all chats together
        self._offline_until = float("-inf")
        self._chat_waits_until: dict[int, float] = {}
        self._photo_failures = 0
        self._photos_wait_until = float("-inf")

    def step(self) -> None:
        """Run this once a second."""
        self._queue_new_alarms()
        self._send_waiting()

    def _queue_new_alarms(self) -> None:
        for alarm_id in self._shared.list_alarm_ids():
            if alarm_id in self._queued:
                continue
            started_at = None
            try:
                alarm = self._shared.read_alarm(alarm_id)
            except FileNotFoundError:
                continue  # deleted a moment ago
            except ContractError as e:
                # Something was detected, so say it even without the details.
                log.error("alarm %s can't be read: %s", alarm_id, e)
                text = f"⚠️ ALARM, but its details can't be read. Check the camera.\nAlarm: {alarm_id}"
            else:
                started_at = alarm.started_at
                text = alarm_text(alarm.kind, alarm.camera, alarm.confidence, started_at)
            # The detector saves the photo before the alarm, so if there is one, it is here by now.
            photo = self._shared.snapshot_path(alarm_id).exists()
            self._queue.add(alarm_id, self._chat_ids, text, started_at, photo)
            self._queued.add(alarm_id)
            log.info("alarm %s queued", alarm_id)

    def _send_waiting(self) -> None:
        """At most one message to each chat. Everyone's texts go before anyone's photo."""
        if self._monotonic() < self._offline_until:
            return
        sent_text = set()
        for chat_id in self._chat_ids:
            waiting = None if self._must_wait(chat_id) else self._queue.next_text(chat_id)
            if waiting is None:
                continue
            row_id, text, about_time = waiting
            try:
                message_id = self._telegram.send_text(chat_id, late_note(about_time, self._clock()) + text)
            except Unreachable as e:
                wait = _wait(OFFLINE_WAITS_S, self._failures)
                self._failures += 1
                self._offline_until = self._monotonic() + wait
                log.warning("can't reach Telegram (%s). Trying again in %d s", e, wait)
                return  # the other chats would fail too
            except Refused as e:
                self._failures = 0
                if e.retry_after_s is None:  # too many messages isn't this message's fault
                    self._queue.mark_refused(row_id)
                self._make_wait(chat_id, e.retry_after_s or REFUSED_WAIT_S, e)
                continue
            self._failures = 0
            self._queue.mark_sent(row_id, message_id)
            sent_text.add(chat_id)
            log.info("sent an alarm to user %d", chat_id)

        for chat_id in self._chat_ids:
            if self._monotonic() < self._photos_wait_until:
                return
            if chat_id not in sent_text and not self._must_wait(chat_id):
                self._send_photo(chat_id)

    def _send_photo(self, chat_id: int) -> None:
        waiting = self._queue.next_photo(chat_id)
        if waiting is None:
            return
        row_id, alarm_id, reply_to = waiting
        try:
            jpeg = self._shared.snapshot_path(alarm_id).read_bytes()
            message_id = self._telegram.send_photo(chat_id, jpeg, reply_to)
        except Unreachable as e:
            # Only the photos wait. A new alarm's text is small and may still get through.
            wait = _wait(PHOTO_WAITS_S, self._photo_failures)
            self._photo_failures += 1
            self._photos_wait_until = self._monotonic() + wait
            log.warning("couldn't send a photo (%s). Trying again in %d s", e, wait)
        except Refused as e:
            if e.retry_after_s is not None:
                self._make_wait(chat_id, e.retry_after_s, e)
                return
            # Telegram doesn't want this photo, and asking again won't change that.
            log.error("giving up on the photo of alarm %s for user %d: %s", alarm_id, chat_id, e)
            self._queue.give_up(row_id)
        except OSError as e:
            log.error("giving up on the photo of alarm %s: %s", alarm_id, e)
            self._queue.give_up(row_id)
        else:
            self._photo_failures = 0
            self._queue.mark_sent(row_id, message_id)
            log.info("sent a photo to user %d", chat_id)

    def _must_wait(self, chat_id: int) -> bool:
        return self._monotonic() < self._chat_waits_until.get(chat_id, float("-inf"))

    def _make_wait(self, chat_id: int, seconds: float, why: Refused) -> None:
        self._chat_waits_until[chat_id] = self._monotonic() + seconds
        log.error("Telegram refused a message to user %d: %s. Trying again in %d s", chat_id, why, seconds)


def _wait(waits: Sequence[float], failures: int) -> float:
    return waits[min(failures, len(waits) - 1)]


# --------------------------------------------------------------------------- command line

def main() -> None:
    parser = argparse.ArgumentParser(description="Send alarms to Telegram.")
    parser.add_argument("--data-dir", type=Path, help="where the alarms are (default: from settings.toml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    try:
        settings, secrets = load_settings(), load_secrets()
    except SettingsError as e:
        raise SystemExit(str(e)) from None
    data_dir = args.data_dir or settings.data_dir

    try:
        queue = Queue(data_dir / "notifier.sqlite3")
    except sqlite3.OperationalError as e:
        raise SystemExit(f"Can't open the queue in {data_dir}: {e}. Is another notifier running?") from None

    telegram = Telegram(secrets.bot_token)
    notifier = Notifier(SharedFiles(data_dir, settings.live_dir), queue, telegram, secrets.allowed_user_ids)
    log.info("watching %s", data_dir / "alarms")
    try:
        try:
            log.info("connected to Telegram as @%s", telegram.get_name())
        except BadToken:
            raise
        except TelegramError as e:
            log.warning("can't reach Telegram yet (%s). Alarms wait in the queue until it works", e)
        while True:
            notifier.step()
            time.sleep(TICK_S)
    except BadToken as e:
        raise SystemExit(f"Telegram doesn't accept the bot token ({e}). Put the current one from @BotFather "
                         "in secrets.toml. Unsent alarms stay in the queue.") from None
    except KeyboardInterrupt:
        print("\nstopped. Unsent alarms stay in the queue")
    finally:
        queue.close()


if __name__ == "__main__":
    main()
