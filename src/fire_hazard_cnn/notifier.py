"""Tells you on Telegram about alarms, and about anything that stops the detector from seeing.

    uv run python -m fire_hazard_cnn.notifier          # the real detector
    uv run python -m fire_hazard_cnn.notifier --fake   # the fake one, marked TEST

What it sends:
    a new alarm      the text first, because it is small and gets through a weak
                     connection, then the photo. A photo never holds up a text
    a long alarm     an update every minute, then an all-clear
    smoke, then fire a message at once, also to people who acknowledged the smoke
    device trouble   camera lost, detector stopped or Pi overheating, and when it's over

Buttons under an alarm:
    Acknowledge      stops the updates, but only for the person who tapped it
    False alarm,     the same, and saves the answer in labels.jsonl, for judging
    Real fire        and retraining the model. The last answer counts

Everyone sees who answered. Taps from people who aren't in secrets.toml are ignored.

Every message goes into a queue on disk (notifier.sqlite3 in the data folder)
before it is sent, and is marked as sent only once Telegram confirms it. So
no alarm is lost if the internet, this program or the power goes. The price is
that a message can arrive twice, if the connection drops after Telegram got it
but before we heard back. For a fire alarm, twice is better than never.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import time
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from queue import Empty

from fire_hazard_cnn.contract import ContractError, DetectorState, SharedFiles
from fire_hazard_cnn.message_queue import Queue
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR, SettingsError, load_secrets, load_settings
from fire_hazard_cnn.tap_listener import TapListener
from fire_hazard_cnn.telegram import BadToken, Buttons, Refused, Tap, Telegram, TelegramError, Unreachable

log = logging.getLogger(__name__)

TICK_S = 1.0  # also the limit Telegram sets: one message a second to each chat
OFFLINE_WAITS_S = (1, 2, 5, 10)  # after each failure in a row. The last one repeats
PHOTO_WAITS_S = (2, 5, 15, 60)  # the same, when only the photo fails
REFUSED_WAIT_S = 60.0  # when Telegram says no for one chat, such as "bot was blocked by the user"
LATE_AFTER_S = 60.0

UPDATE_EVERY_S = 60.0
# After a restart the detector needs a moment before it sees the fire again. Without
# this wait, that moment would look like an all-clear.
ALL_CLEAR_AFTER_S = 5.0
STARTUP_S = 120.0  # how long the detector may take to start before we call it stopped. A Pi that boots is slow
TROUBLE_AFTER_S = 10.0  # camera or heat trouble shorter than this isn't worth a message
FINE_AFTER_S = 10.0  # and it must be over for this long before we say so
HOT_C = 80.0  # the Pi slows itself down from here
COOL_C = 75.0

ACKNOWLEDGE = "ack"
LABEL_WORDS = {"false_alarm": "False alarm", "real_fire": "Real fire"}


# --------------------------------------------------------------------------- the words

def alarm_text(kind: str, camera: str, confidence: float, started_at: float) -> str:
    icon = {"fire": "🔥", "smoke": "💨"}[kind]
    return (f"{icon} {kind.upper()} detected\n"
            f"Camera: {camera}\n"
            f"Time: {datetime.fromtimestamp(started_at):%H:%M:%S, %d %b}\n"
            f"Confidence: {confidence:.0%}")


def duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 1:
        return "less than a minute"
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} hours"


def late_note(about_time: float | None, now: float) -> str:
    """Says so when a message is old, so that an old alarm isn't taken for a new one."""
    if about_time is None or now - about_time < LATE_AFTER_S:
        return ""
    return f"⏱ Sent late. This is from {duration(now - about_time)} ago.\n\n"


# --------------------------------------------------------------------------- the notifier

class Watch:
    """Decides when trouble is worth a message, so that a short hiccup isn't."""

    def __init__(self, in_trouble: bool, trouble_after_s: float) -> None:
        self.in_trouble = in_trouble
        self._trouble_after_s = trouble_after_s
        self._changed_at: float | None = None

    def changed(self, trouble: bool | None, now: float) -> bool:
        """True once each time trouble starts or ends. ``trouble`` is None when we can't tell."""
        if trouble is None or trouble == self.in_trouble:
            self._changed_at = None
            return False
        if self._changed_at is None:
            self._changed_at = now
        if now - self._changed_at < (self._trouble_after_s if trouble else FINE_AFTER_S):
            return False
        self.in_trouble, self._changed_at = trouble, None
        return True


class Notifier:
    def __init__(
        self,
        shared: SharedFiles,
        queue: Queue,
        telegram: Telegram,
        chat_ids: Sequence[int],
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        label: str = "",
    ) -> None:
        self._shared = shared
        self._queue = queue
        self._telegram = telegram
        self._chat_ids = tuple(chat_ids)
        self._clock = clock
        self._monotonic = monotonic
        self._label = label  # goes in front of every message
        self._queued = queue.alarm_ids()
        self._failures = 0  # in a row, for all chats together
        self._offline_until = float("-inf")
        self._chat_waits_until: dict[int, float] = {}
        self._photo_failures = 0
        self._photos_wait_until = float("-inf")

        # The alarm we are following, also if it started before this program did.
        self._alarm = queue.ongoing("alarm")
        self._next_update_at = monotonic() + UPDATE_EVERY_S
        self._no_alarm_since: float | None = None

        self._started_at = monotonic()
        self._detector_seen = False
        self._watches = {
            topic: Watch(in_trouble=queue.ongoing(topic) is not None, trouble_after_s=wait)
            # A status is already 10 s old when it counts as stopped, so no need to wait more.
            for topic, wait in (("detector", 0.0), ("camera", TROUBLE_AFTER_S), ("heat", TROUBLE_AFTER_S))
        }

        self._fire_told = self._alarm is not None and self._was_fire_told(self._alarm.alarm_id)

    def step(self) -> None:
        """Run this once a second."""
        # The state is read before the alarms: the detector writes them the other
        # way round, so an alarm that the state names must be in the list.
        state = self._shared.read_state()
        if not self._shared.is_fresh(state):
            state = None  # the detector isn't running, so we don't know anything
        self._queue_new_alarms()
        self._follow_alarm(state)
        self._watch_devices(state)
        self._send_waiting()

    # alarms ----------------------------------------------------------------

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
            self._queue.add_alarm(alarm_id, self._chat_ids, text, started_at, photo)
            self._queued.add(alarm_id)
            log.info("alarm %s queued", alarm_id)

    def _follow_alarm(self, state: DetectorState | None) -> None:
        """Send an update every minute while an alarm lasts, then an all-clear."""
        now = self._monotonic()
        if state is not None and state.alarm_on:
            self._no_alarm_since = None
            if self._alarm is None or self._alarm.alarm_id != state.alarm_id:
                self._start_following(state)
            elif "fire" in state.kinds and not self._fire_told:
                # Whoever acknowledged some smoke doesn't know about this yet.
                self._queue.forget_acknowledged(state.alarm_id)
                self._add_notice("now fire", "🔥 FIRE detected as well. This alarm started with smoke.",
                                 ends=True)  # told once, so there is nothing to remember
                self._fire_told = True
            elif state.camera_ok and now >= self._next_update_at:
                self._next_update_at = max(self._next_update_at, now - UPDATE_EVERY_S) + UPDATE_EVERY_S
                self._add_notice("alarm", f"{'🔥' if 'fire' in state.kinds else '💨'} Still seeing "
                                          f"{' and '.join(state.kinds)} after {self._lasted('alarm')}", ends=False,
                                 skip=self._queue.acknowledged(state.alarm_id))
            return

        # Only a working detector with a working camera can say that it's over.
        if state is None or not state.camera_ok or self._alarm is None:
            self._no_alarm_since = None
            return
        if self._no_alarm_since is None:
            self._no_alarm_since = now
        if now - self._no_alarm_since >= ALL_CLEAR_AFTER_S:
            self._add_notice("alarm", f"✅ All clear: the camera no longer sees fire or smoke. "
                                      f"The alarm lasted {self._lasted('alarm')}.\n"
                                      "Go and check that the fire is really out.", ends=True, silent=True)
            self._alarm = None

    def _start_following(self, state: DetectorState) -> None:
        alarm_id = state.alarm_id
        file_is_missing = alarm_id not in self._queued
        if file_is_missing:
            log.error("the detector reports alarm %s, but its file isn't there", alarm_id)
            self._queue.add_alarm(alarm_id, self._chat_ids, f"⚠️ {' and '.join(state.kinds).upper()} detected, "
                                  "but the details couldn't be saved. Check the camera.",
                                  state.alarm_started_at, photo=False)
            self._queued.add(alarm_id)
        self._queue.start("alarm", self._clock(), alarm_id)
        self._alarm = self._queue.ongoing("alarm")
        self._next_update_at = self._monotonic() + UPDATE_EVERY_S
        self._fire_told = "fire" in state.kinds if file_is_missing else self._was_fire_told(alarm_id)

    def _was_fire_told(self, alarm_id: str) -> bool:
        """Whether people know that this alarm is about fire, not only smoke."""
        if self._queue.has_notice("now fire", alarm_id):
            return True
        try:
            return self._shared.read_alarm(alarm_id).kind == "fire"
        except (OSError, ContractError):
            return False

    # answers ---------------------------------------------------------------

    def handle_tap(self, tap: Tap) -> None:
        if tap.user_id not in self._chat_ids:
            log.warning("ignored a tap from user %d, who isn't in allowed_user_ids", tap.user_id)
            return
        action, _, alarm_id = tap.data.partition(":")
        if alarm_id not in self._queued or action not in (ACKNOWLEDGE, *LABEL_WORDS):
            self._answer(tap, "I don't know this alarm any more")
            return

        note = "Acknowledged. You won't get more updates about this alarm."
        if action in LABEL_WORDS:
            before = self._shared.read_labels().get(alarm_id)
            if before is None or before.label != action:
                try:
                    self._shared.add_label(alarm_id, action, tap.name)
                except OSError:
                    log.exception("couldn't save the answer for alarm %s", alarm_id)
                    self._answer(tap, "Couldn't save your answer. Please tap again.")
                    return
            note = f"Saved: {LABEL_WORDS[action].lower()}. You won't get more updates about this alarm."
        self._queue.acknowledge(alarm_id, tap.user_id, tap.name, self._clock())
        if self._alarm is not None and self._alarm.alarm_id == alarm_id:
            self._queue.drop_unsent_notice("alarm", tap.user_id)  # an update. An all-clear only comes after the alarm
        log.info("alarm %s: %s, by %s", alarm_id, action, tap.name)
        self._answer(tap, note)

    def _answer(self, tap: Tap, note: str) -> None:
        try:
            self._telegram.answer_tap(tap.id, note)
        except BadToken:
            raise
        except TelegramError as e:  # only the note is lost, such as for a tap from an hour ago
            log.info("couldn't show a note to %s: %s", tap.name, e)

    def _with_answers(self, alarm_id: str, text: str, chat_id: int) -> tuple[str, Buttons]:
        """An alarm's message with everyone's answers, and the buttons that still make sense for this person."""
        acknowledged = self._queue.acknowledged(alarm_id)
        label = self._shared.read_labels().get(alarm_id)
        lines = [f"👁 Seen by {name} at {datetime.fromtimestamp(at):%H:%M}" for name, at in acknowledged.values()]
        if label:
            lines.append(f"🏷 {LABEL_WORDS[label.label]}, says {label.by}")
        rows = [] if chat_id in acknowledged else [_acknowledge_row(alarm_id)]
        rows.append([("✓ " * (label is not None and label.label == name) + words, f"{name}:{alarm_id}")
                     for name, words in LABEL_WORDS.items()])
        return "\n\n".join([text, "\n".join(lines)] if lines else [text]), rows

    # devices ---------------------------------------------------------------

    def _watch_devices(self, state: DetectorState | None) -> None:
        now = self._monotonic()
        self._detector_seen = self._detector_seen or state is not None
        stopped = camera_lost = hot = None  # None means that we can't tell
        if state is not None:
            stopped = False
            camera_lost = not state.camera_ok
            if state.cpu_temp_c is not None:
                hot = True if state.cpu_temp_c >= HOT_C else False if state.cpu_temp_c < COOL_C else None
        elif self._detector_seen or now - self._started_at >= STARTUP_S:
            stopped = True

        if self._watches["detector"].changed(stopped, now):
            if stopped:
                alarm = "\nAn alarm was on when it stopped, so check the place now." if self._alarm else ""
                self._add_notice("detector", "⚠️ The detector isn't running. "
                                             f"You won't be warned of a fire until it is.{alarm}", ends=False)
            else:
                self._add_notice("detector", f"👍 The detector is running again after {self._lasted('detector')}",
                                 ends=True, silent=True)
        if self._watches["camera"].changed(camera_lost, now):
            if camera_lost:
                self._add_notice("camera", "📷 Camera lost. You won't be warned of a fire until it is back.\n"
                                           "Check its cable and power.", ends=False)
            else:
                self._add_notice("camera", f"👍 The camera is back after {self._lasted('camera')}",
                                 ends=True, silent=True)
        if self._watches["heat"].changed(hot, now):
            if hot:
                self._add_notice("heat", f"🌡 The Pi is too hot: {state.cpu_temp_c:.0f} °C. It may slow down "
                                         "or stop. Check its fan, and that air can reach it.", ends=False)
            else:
                self._add_notice("heat", f"👍 The Pi has cooled down to {state.cpu_temp_c:.0f} °C",
                                 ends=True, silent=True)

    def _add_notice(self, topic: str, text: str, *, ends: bool, silent: bool = False,
                    skip: Collection[int] = ()) -> None:
        alarm_id = self._alarm.alarm_id if topic in ("alarm", "now fire") and self._alarm else None
        chat_ids = [chat_id for chat_id in self._chat_ids if chat_id not in skip]
        self._queue.add_notice(topic, chat_ids, text, self._clock(), ends=ends, alarm_id=alarm_id, silent=silent)
        log.info("%s: %s", topic, text.splitlines()[0])

    def _lasted(self, topic: str) -> str:
        ongoing = self._queue.ongoing(topic)
        return duration(self._clock() - ongoing.since if ongoing else 0)

    # sending ---------------------------------------------------------------

    def _send_waiting(self) -> None:
        """At most one message to each chat. Everyone's texts go before anyone's photo."""
        if self._monotonic() < self._offline_until:
            return
        sent_text = set()
        for chat_id in self._chat_ids:
            waiting = None if self._must_wait(chat_id) else self._queue.next_text(chat_id)
            if waiting is None:
                continue
            text, buttons = waiting.text, []
            if waiting.part == "text":
                text, buttons = self._with_answers(waiting.alarm_id, text, chat_id)
            elif self._alarm is not None and waiting.alarm_id == self._alarm.alarm_id:
                buttons = [_acknowledge_row(waiting.alarm_id)]  # an update, so you can stop them right there
            text = self._label + late_note(waiting.about_time, self._clock()) + text
            try:
                message_id = self._telegram.send_text(chat_id, text, waiting.reply_to, waiting.silent, buttons)
            except Unreachable as e:
                wait = _wait(OFFLINE_WAITS_S, self._failures)
                self._failures += 1
                self._offline_until = self._monotonic() + wait
                log.warning("can't reach Telegram (%s). Trying again in %d s", e, wait)
                return  # the other chats would fail too
            except Refused as e:
                self._failures = 0
                if e.retry_after_s is None:  # too many messages isn't this message's fault
                    self._queue.mark_refused(waiting.id)
                self._make_wait(chat_id, e.retry_after_s or REFUSED_WAIT_S, e)
                continue
            self._failures = 0
            self._queue.mark_sent(waiting.id, message_id)
            sent_text.add(chat_id)
            log.info("sent a message to user %d", chat_id)

        for chat_id in self._chat_ids:
            if self._monotonic() < self._photos_wait_until:
                return
            if chat_id in sent_text or self._must_wait(chat_id):
                continue
            # Someone who just tapped a button is looking at it, so that goes first.
            if not self._edit_alarm(chat_id):
                self._send_photo(chat_id)

    def _edit_alarm(self, chat_id: int) -> bool:
        """Show the latest answers in an alarm that was already sent. False if there is nothing to do."""
        waiting = self._queue.next_edit(chat_id)
        if waiting is None:
            return False
        row_id, alarm_id, text, message_id = waiting
        text, buttons = self._with_answers(alarm_id, text, chat_id)
        try:
            self._telegram.edit_text(chat_id, message_id, self._label + text, buttons)
        except Unreachable as e:
            self._make_photos_wait("update a message", e)
            return True
        except Refused as e:
            if e.retry_after_s is not None:
                self._make_wait(chat_id, e.retry_after_s, e)
                return True
            # Deleted by the user, or it already looks like this.
            log.info("didn't update a message to user %d: %s", chat_id, e)
        else:
            self._photo_failures = 0
        self._queue.mark_sent(row_id, message_id)
        return True

    def _send_photo(self, chat_id: int) -> None:
        waiting = self._queue.next_photo(chat_id)
        if waiting is None:
            return
        row_id, alarm_id, reply_to = waiting
        try:
            jpeg = self._shared.snapshot_path(alarm_id).read_bytes()
            message_id = self._telegram.send_photo(chat_id, jpeg, reply_to)
        except Unreachable as e:
            self._make_photos_wait("send a photo", e)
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

    def _make_photos_wait(self, what: str, why: Unreachable) -> None:
        # Only photos and edits wait. A new alarm's text is small and may still get through.
        wait = _wait(PHOTO_WAITS_S, self._photo_failures)
        self._photo_failures += 1
        self._photos_wait_until = self._monotonic() + wait
        log.warning("couldn't %s (%s). Trying again in %d s", what, why, wait)

    def _must_wait(self, chat_id: int) -> bool:
        return self._monotonic() < self._chat_waits_until.get(chat_id, float("-inf"))

    def _make_wait(self, chat_id: int, seconds: float, why: Refused) -> None:
        self._chat_waits_until[chat_id] = self._monotonic() + seconds
        log.error("Telegram refused a message to user %d: %s. Trying again in %d s", chat_id, why, seconds)


def _acknowledge_row(alarm_id: str) -> list[tuple[str, str]]:
    return [("✋ Acknowledge", f"{ACKNOWLEDGE}:{alarm_id}")]


def _wait(waits: Sequence[float], failures: int) -> float:
    return waits[min(failures, len(waits) - 1)]


# --------------------------------------------------------------------------- command line

def run(notifier: Notifier, listener: TapListener) -> None:
    """Do a step every second, and act on taps as soon as they come in."""
    while True:
        notifier.step()
        next_step_at = time.monotonic() + TICK_S
        while (left := next_step_at - time.monotonic()) > 0:
            try:
                tap = listener.taps.get(timeout=left)
            except Empty:
                break
            if isinstance(tap, BadToken):
                raise tap
            notifier.handle_tap(tap)
            listener.taps.task_done()


def main() -> None:
    parser = argparse.ArgumentParser(description="Send alarms to Telegram.")
    parser.add_argument("--fake", action="store_true", help="follow the fake detector, and mark messages as TEST")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    try:
        settings, secrets = load_settings(), load_secrets()
    except SettingsError as e:
        raise SystemExit(str(e)) from None
    shared, data_dir, label = settings.shared_files(), settings.data_dir, ""
    if args.fake:
        shared, data_dir, label = SharedFiles(FAKE_DATA_DIR, FAKE_LIVE_DIR), FAKE_DATA_DIR, "🧪 TEST\n"

    try:
        queue = Queue(data_dir / "notifier.sqlite3")
    except sqlite3.OperationalError as e:
        raise SystemExit(f"Can't open the queue in {data_dir}: {e}. Is another notifier running?") from None

    telegram = Telegram(secrets.bot_token)
    notifier = Notifier(shared, queue, telegram, secrets.allowed_user_ids, label=label)
    log.info("watching %s", data_dir)
    try:
        try:
            log.info("connected to Telegram as @%s", telegram.get_name())
        except BadToken:
            raise
        except TelegramError as e:
            log.warning("can't reach Telegram yet (%s). Alarms wait in the queue until it works", e)
        listener = TapListener(Telegram(secrets.bot_token))  # its own connection, as it has its own thread
        listener.start()
        run(notifier, listener)
    except BadToken as e:
        raise SystemExit(f"Telegram doesn't accept the bot token ({e}). Put the current one from @BotFather "
                         "in secrets.toml. Unsent alarms stay in the queue.") from None
    except KeyboardInterrupt:
        print("\nstopped. Unsent alarms stay in the queue")
    finally:
        queue.close()


if __name__ == "__main__":
    main()
