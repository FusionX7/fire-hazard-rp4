"""Sounds the siren during an alarm, and lets people silence it.

    uv run python -m fire_hazard_cnn.siren          # follow the real detector
    uv run python -m fire_hazard_cnn.siren --fake   # follow the fake one

There is no real siren yet, only one that writes what it would do. To switch it
from another terminal, as Home and Telegram will:

    uv run python -m fire_hazard_cnn.siren --fake --send off

It sounds    during an alarm, or when someone switches it on by hand
It stops     at the all-clear, or when someone switches it off

Switching it off silences only the alarm going on now. The next alarm sounds
again, and so does this one if it started with smoke and fire appears.

When in doubt, it sounds. If the detector dies during an alarm, the siren goes
on until someone silences it, or until the detector is back and sees that it is
over. And if this program restarts during an alarm, it doesn't remember that it
was silenced: a siren that sounds twice is better than one that stays silent
for a new fire.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from collections.abc import Callable
from typing import Protocol

from fire_hazard_cnn.contract import Request, SharedFiles, SirenStatus
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR, SettingsError, load_settings

log = logging.getLogger(__name__)

STEP_S = 0.25  # how quickly it reacts
REPORT_EVERY_S = 1.0
# After a restart the detector needs a moment before it sees the fire again.
ALL_CLEAR_AFTER_S = 5.0


class Speaker(Protocol):
    def sound(self, on: bool) -> None:
        """Called several times a second with what should be heard now.

        So a speaker that stopped by itself gets started again. Raises an error if it can't.
        """


class SimulatedSpeaker:
    """Makes no sound, but says what a real one would do."""

    def __init__(self, say: Callable[[str], None] = log.warning) -> None:
        self.is_on = False
        self._say = say

    def sound(self, on: bool) -> None:
        if on != self.is_on:
            self.is_on = on
            self._say("🔊 SIREN ON (simulated)" if on else "🔇 siren off (simulated)")


class Siren:
    def __init__(self, shared: SharedFiles, speaker: Speaker,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        self._shared = shared
        self._speaker = speaker
        self._monotonic = monotonic
        self._alarm_id: str | None = None  # the alarm going on now
        self._fire_seen = False  # in this alarm, not only smoke
        self._silenced = False  # this alarm
        self._by_hand = False
        self._no_alarm_since: float | None = None
        self._speaker_problem = ""
        self._reported: tuple | None = None
        self._reported_at = float("-inf")

    def step(self) -> None:
        self._follow_alarm()
        for request in self._shared.take_requests("siren"):
            self._obey(request)
        self._sound_and_report()

    def _follow_alarm(self) -> None:
        state = self._shared.read_state()
        if not self._shared.is_fresh(state):
            self._no_alarm_since = None  # the detector isn't running, so nothing changes
            return
        if state.alarm_on:
            self._no_alarm_since = None
            if state.alarm_id != self._alarm_id:
                self._alarm_id, self._fire_seen, self._silenced = state.alarm_id, False, False
                log.info("alarm %s: %s", state.alarm_id, " and ".join(state.kinds))
            if "fire" in state.kinds and not self._fire_seen:
                self._fire_seen = True
                self._silenced = False  # whoever silenced some smoke didn't know about this
            return
        if self._alarm_id is None or not state.camera_ok:
            self._no_alarm_since = None  # without a camera, "no alarm" means nothing
            return
        now = self._monotonic()
        if self._no_alarm_since is None:
            self._no_alarm_since = now
        if now - self._no_alarm_since >= ALL_CLEAR_AFTER_S:
            log.info("all clear")
            self._alarm_id, self._silenced = None, False

    def _obey(self, request: Request) -> None:
        log.info("switched %s by %s", "on" if request.on else "off", request.by)
        if not request.on:
            self._by_hand = False
            self._silenced = self._alarm_id is not None
        elif self._alarm_id is not None:
            self._silenced = False  # then it stops at the all-clear, like any alarm
        else:
            self._by_hand = True

    def _wanted(self) -> tuple[bool, str | None]:
        """Whether it should sound now, and why. The reasons are those of siren.json."""
        if self._alarm_id is not None and not self._silenced:
            return True, "alarm"
        if self._by_hand:
            return True, "switch"
        return False, "silenced" if self._silenced else None

    def _sound_and_report(self) -> None:
        on, reason = self._wanted()
        try:
            self._speaker.sound(on)
            sounding, self._speaker_problem = on, ""
        except Exception as e:  # keep trying: this runs again in a moment
            sounding = False
            if str(e) != self._speaker_problem:
                log.exception("the siren doesn't work")
                self._speaker_problem = str(e)

        now = self._monotonic()
        if (sounding, reason) == self._reported and now - self._reported_at < REPORT_EVERY_S:
            return
        self._reported, self._reported_at = (sounding, reason), now
        try:
            self._shared.write_siren(SirenStatus(sounding=sounding, reason=reason))
        except OSError:
            log.exception("couldn't save the siren's status")

    def close(self) -> None:
        """Nobody can silence a siren whose program has stopped, so it stops too."""
        self._speaker.sound(False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sound the siren during an alarm.")
    parser.add_argument("--fake", action="store_true", help="follow the fake detector")
    parser.add_argument("--send", choices=["on", "off"], help="switch a siren that is already running, then stop")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    if args.fake:
        shared = SharedFiles(FAKE_DATA_DIR, FAKE_LIVE_DIR)
    else:
        try:
            shared = load_settings().shared_files()
        except SettingsError as e:
            raise SystemExit(str(e)) from None

    running = shared.is_fresh(shared.read_siren(), max_age_s=3 * REPORT_EVERY_S)
    if args.send:
        if not running:
            raise SystemExit("The siren program isn't running")
        shared.send_request("siren", on=args.send == "on", by="the terminal")
        return
    if running:
        raise SystemExit("The siren program is already running, or stopped a moment ago. Try again in 3 seconds.")

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    siren = Siren(shared, SimulatedSpeaker())
    log.info("following %s", shared.state_path)
    try:
        while True:
            siren.step()
            time.sleep(STEP_S)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        siren.close()


if __name__ == "__main__":
    main()
