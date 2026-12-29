"""The notifier's messages, kept on disk until Telegram confirms them.

There are three kinds, in the ``part`` column:
    text    the first message about an alarm. Never dropped
    photo   its photo, sent as a reply
    notice  everything else: updates, all-clear, the water, and warnings about the camera, detector or heat

Each notice has a topic, and a new one replaces an unsent one on the same topic.
So after an hour offline you get the latest news, not sixty old updates.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Waiting:
    """A text that is ready to send."""

    id: int
    text: str
    about_time: float | None
    silent: bool
    reply_to: int | None
    part: str
    topic: str | None
    alarm_id: str | None


@dataclass(frozen=True)
class Ongoing:
    """Something that has started and not ended yet, such as an alarm or a lost camera."""

    since: float
    alarm_id: str | None


class Queue:
    """Only one notifier can have it open."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=1)
        try:
            # Two notifiers would send everything twice, so the first one locks the file.
            # The lock goes away by itself if the program dies.
            self._db.execute("PRAGMA locking_mode = EXCLUSIVE")
            self._db.execute("BEGIN EXCLUSIVE")
            with self._db:
                self._create_tables()
        except BaseException:
            self._db.close()
            raise

    def _create_tables(self) -> None:
        old_columns = [row[1] for row in self._db.execute("PRAGMA table_info(messages)")]
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS acknowledged (
                alarm_id TEXT NOT NULL,
                chat_id  INTEGER NOT NULL,
                name     TEXT NOT NULL,
                at       REAL NOT NULL,
                PRIMARY KEY (alarm_id, chat_id)
            )""")
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS silenced (
                alarm_id TEXT PRIMARY KEY,
                name     TEXT NOT NULL,
                at       REAL NOT NULL
            )""")
        if "stale" in old_columns:
            return
        if "topic" in old_columns:
            self._db.execute("ALTER TABLE messages ADD COLUMN stale INTEGER NOT NULL DEFAULT 0")
            return
        if old_columns:  # made by an earlier version
            self._db.execute("ALTER TABLE messages RENAME TO old_messages")
        self._db.execute("""
            CREATE TABLE messages (
                id         INTEGER PRIMARY KEY,
                part       TEXT NOT NULL,               -- "text", "photo" or "notice"
                topic      TEXT,                        -- of a notice
                alarm_id   TEXT,                        -- empty when it isn't about an alarm
                chat_id    INTEGER NOT NULL,
                text       TEXT,
                about_time REAL,                        -- when it happened
                silent     INTEGER NOT NULL DEFAULT 0,
                refusals   INTEGER NOT NULL DEFAULT 0,
                gave_up    INTEGER NOT NULL DEFAULT 0,  -- 1 for a photo that can't be sent
                stale      INTEGER NOT NULL DEFAULT 0,  -- 1 for an alarm whose message must be updated
                message_id INTEGER                      -- Telegram's number. Empty until sent
            )""")
        self._db.execute("CREATE UNIQUE INDEX one_each ON messages (alarm_id, chat_id, part) WHERE part != 'notice'")
        self._db.execute("CREATE TABLE ongoing (topic TEXT PRIMARY KEY, since REAL NOT NULL, alarm_id TEXT)")
        if old_columns:
            names = ", ".join(old_columns)
            if "part" in old_columns:
                self._db.execute(f"INSERT INTO messages ({names}) SELECT {names} FROM old_messages")
            else:  # the first version had only texts
                self._db.execute(f"INSERT INTO messages (part, {names}) SELECT 'text', {names} FROM old_messages")
            self._db.execute("DROP TABLE old_messages")

    def close(self) -> None:
        self._db.close()

    # adding ----------------------------------------------------------------

    def alarm_ids(self) -> set[str]:
        """Every alarm that was ever queued."""
        return {row[0] for row in self._db.execute("SELECT DISTINCT alarm_id FROM messages WHERE part = 'text'")}

    def add_alarm(self, alarm_id: str, chat_ids: Sequence[int], text: str, about_time: float | None,
                  photo: bool) -> None:
        with self._db:  # all of it or nothing
            for chat_id in chat_ids:
                self._db.execute("INSERT INTO messages (part, alarm_id, chat_id, text, about_time) "
                                 "VALUES ('text', ?, ?, ?, ?)", (alarm_id, chat_id, text, about_time))
                if photo:
                    self._db.execute("INSERT INTO messages (part, alarm_id, chat_id) VALUES ('photo', ?, ?)",
                                     (alarm_id, chat_id))

    def add_notice(self, topic: str, chat_ids: Sequence[int], text: str, about_time: float, *,
                   ends: bool, alarm_id: str | None = None, silent: bool = False) -> None:
        """``ends`` says that the ongoing thing is over. Otherwise it is remembered as ongoing."""
        with self._db:
            if ends:
                self._db.execute("DELETE FROM ongoing WHERE topic = ?", (topic,))
            else:
                self._db.execute("INSERT OR IGNORE INTO ongoing VALUES (?, ?, ?)", (topic, about_time, alarm_id))
            self._db.execute("DELETE FROM messages WHERE part = 'notice' AND topic = ? AND message_id IS NULL",
                             (topic,))
            self._db.executemany(
                "INSERT INTO messages (part, topic, alarm_id, chat_id, text, about_time, silent) "
                "VALUES ('notice', ?, ?, ?, ?, ?, ?)",
                [(topic, alarm_id, chat_id, text, about_time, silent) for chat_id in chat_ids])

    # what is going on, so that a restart doesn't forget it ------------------

    def start(self, topic: str, since: float, alarm_id: str | None = None) -> None:
        with self._db:
            self._db.execute("INSERT OR REPLACE INTO ongoing VALUES (?, ?, ?)", (topic, since, alarm_id))

    def ongoing(self, topic: str) -> Ongoing | None:
        row = self._db.execute("SELECT since, alarm_id FROM ongoing WHERE topic = ?", (topic,)).fetchone()
        return Ongoing(*row) if row else None

    def has_notice(self, topic: str, alarm_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM messages WHERE part = 'notice' AND topic = ? AND alarm_id = ?",
                                (topic, alarm_id)).fetchone() is not None

    # answers to an alarm ---------------------------------------------------

    def acknowledge(self, alarm_id: str, chat_id: int, name: str, at: float) -> None:
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO acknowledged VALUES (?, ?, ?, ?)", (alarm_id, chat_id, name, at))
            self._mark_stale(alarm_id)

    def acknowledged(self, alarm_id: str) -> dict[int, tuple[str, float]]:
        """Who acknowledged it, and when."""
        rows = self._db.execute("SELECT chat_id, name, at FROM acknowledged WHERE alarm_id = ? ORDER BY at", (alarm_id,))
        return {chat_id: (name, at) for chat_id, name, at in rows}

    def forget_acknowledged(self, alarm_id: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM acknowledged WHERE alarm_id = ?", (alarm_id,))
            self._mark_stale(alarm_id)

    def silence(self, alarm_id: str, name: str, at: float) -> None:
        """The siren was silenced during this alarm. The first one to do so counts."""
        with self._db:
            if self._db.execute("INSERT OR IGNORE INTO silenced VALUES (?, ?, ?)", (alarm_id, name, at)).rowcount:
                self._mark_stale(alarm_id)

    def forget_silenced(self, alarm_id: str) -> None:
        """The siren sounds again."""
        with self._db:
            if self._db.execute("DELETE FROM silenced WHERE alarm_id = ?", (alarm_id,)).rowcount:
                self._mark_stale(alarm_id)

    def silenced(self, alarm_id: str) -> tuple[str, float] | None:
        """Who silenced the siren, and when."""
        return self._db.execute("SELECT name, at FROM silenced WHERE alarm_id = ?", (alarm_id,)).fetchone()

    def update_message(self, alarm_id: str) -> None:
        """Its buttons have changed."""
        with self._db:
            self._mark_stale(alarm_id)

    def drop_unsent_notice(self, topic: str, chat_id: int) -> None:
        with self._db:
            self._db.execute("DELETE FROM messages WHERE part = 'notice' AND topic = ? AND chat_id = ? "
                             "AND message_id IS NULL", (topic, chat_id))

    def _mark_stale(self, alarm_id: str) -> None:
        self._db.execute("UPDATE messages SET stale = 1 WHERE part = 'text' AND alarm_id = ?", (alarm_id,))

    # sending ---------------------------------------------------------------

    def next_text(self, chat_id: int) -> Waiting | None:
        """Alarms before notices, and the newest first: the fire burning now matters most.

        A refused message goes behind the others, so it can't hold them up.
        A notice about an alarm waits for that alarm's text, and is a reply to it.
        """
        row = self._db.execute("""
            SELECT m.id, m.text, m.about_time, m.silent, alarm.message_id, m.part, m.topic, m.alarm_id
            FROM messages AS m
            LEFT JOIN messages AS alarm
                ON m.part = 'notice' AND alarm.part = 'text'
                AND alarm.alarm_id = m.alarm_id AND alarm.chat_id = m.chat_id
            WHERE m.chat_id = ? AND m.part != 'photo' AND m.message_id IS NULL
                AND (alarm.id IS NULL OR alarm.message_id IS NOT NULL)
            ORDER BY m.refusals, m.part = 'notice', m.id DESC
            LIMIT 1""", (chat_id,)).fetchone()
        return Waiting(row[0], row[1], row[2], bool(row[3]), *row[4:]) if row else None

    def next_photo(self, chat_id: int) -> tuple[int, str, int] | None:
        """The newest photo whose text has arrived, with the number of that text to reply to."""
        return self._db.execute("""
            SELECT photo.id, photo.alarm_id, alarm.message_id
            FROM messages AS photo
            JOIN messages AS alarm USING (alarm_id, chat_id)
            WHERE photo.chat_id = ? AND photo.part = 'photo' AND photo.message_id IS NULL AND NOT photo.gave_up
                AND alarm.part = 'text' AND alarm.message_id IS NOT NULL
            ORDER BY photo.id DESC
            LIMIT 1""", (chat_id,)).fetchone()

    def next_edit(self, chat_id: int) -> tuple[int, str, str, int] | None:
        """The newest alarm message that no longer shows the latest answers."""
        return self._db.execute("SELECT id, alarm_id, text, message_id FROM messages "
                                "WHERE chat_id = ? AND stale AND message_id IS NOT NULL ORDER BY id DESC LIMIT 1",
                                (chat_id,)).fetchone()

    def mark_sent(self, row_id: int, message_id: int) -> None:
        """Also for an edited message: it now shows everything."""
        with self._db:
            self._db.execute("UPDATE messages SET message_id = ?, stale = 0 WHERE id = ?", (message_id, row_id))

    def mark_refused(self, row_id: int) -> None:
        with self._db:
            self._db.execute("UPDATE messages SET refusals = refusals + 1 WHERE id = ?", (row_id,))

    def give_up(self, row_id: int) -> None:
        with self._db:
            self._db.execute("UPDATE messages SET gave_up = 1 WHERE id = ?", (row_id,))
