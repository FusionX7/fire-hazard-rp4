"""Sounds the siren during an alarm, and lets people silence it.

    uv run python -m fire_hazard_cnn.siren          # follow the real detector
    uv run python -m fire_hazard_cnn.siren --fake   # follow the fake one

It switches the GPIO pin that .env names. Without one, or on a Mac, it only writes
what it would do. To switch it from another terminal, as Home and Telegram will:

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

from fire_hazard_cnn.contract import Request, SharedFiles, SirenStatus
from fire_hazard_cnn.gpio import Output, open_output
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR, SettingsError, load_pins, load_settings

log = logging.getLogger(__name__)

STEP_S = 0.25  # how quickly it reacts
REPORT_EVERY_S = 1.0
# After a restart the detector needs a moment before it sees the fire again.
ALL_CLEAR_AFTER_S = 5.0


class Siren:
    def __init__(self, shared: SharedFiles, output: Output,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        self._shared = shared
        self._output = output
        self._monotonic = monotonic
        self._alarm_id: str | None = None  # the alarm going on now
        self._fire_seen = False  # in this alarm, not only smoke
        self._silenced = False  # this alarm
        self._silenced_by: str | None = None
        self._by_hand = False
        self._no_alarm_since: float | None = None
        self._output_problem = ""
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
            if self._alarm_id is not None and not self._silenced:
                self._silenced, self._silenced_by = True, request.by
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
            self._output.set(on)  # every time, in case something else switched it
            sounding, self._output_problem = on, ""
        except Exception as e:  # keep trying: this runs again in a moment
            sounding = False
            if str(e) != self._output_problem:
                log.exception("the siren doesn't work")
                self._output_problem = str(e)

        now = self._monotonic()
        silenced_by = self._silenced_by if reason == "silenced" else None
        news = (sounding, reason, silenced_by)
        if news == self._reported and now - self._reported_at < REPORT_EVERY_S:
            return
        self._reported, self._reported_at = news, now
        try:
            self._shared.write_siren(SirenStatus(sounding=sounding, reason=reason, silenced_by=silenced_by))
        except OSError:
            log.exception("couldn't save the siren's status")

    def close(self) -> None:
        """Nobody can silence a siren whose program has stopped, so it stops too."""
        self._output.close()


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
    try:
        output = open_output("siren", load_pins().siren)
    except (SettingsError, OSError) as e:
        raise SystemExit(str(e)) from None
    siren = Siren(shared, output)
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
