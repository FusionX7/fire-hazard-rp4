"""Opens the water valve when a person asks for it, and makes sure that it closes again.

    uv run python -m fire_hazard_cnn.water                       # follow real requests
    uv run python -m fire_hazard_cnn.water --fake                # try it out
    uv run python -m fire_hazard_cnn.water --fake --send open    # from another terminal
    uv run python -m fire_hazard_cnn.water --fake --send close

It switches the GPIO pin that .env names. Without one, on a Mac, or with --fake,
it only writes what it would do.

This program doesn't read what the detector sees, on purpose: the camera is
sometimes wrong, so only a person may open the water.

It closes
    30 seconds after it opened, whatever happens. Asking again while it is open
        doesn't add time. Once it has closed, it can be opened again
    at once when someone asks, however old that request is. A request to open is
        ignored after 5 seconds, so a delayed one can't surprise anybody
    when this program ends or fails, and again when it starts. deploy/fire-water.service
        starts it again a second after a crash, and also when it hangs

Software can fail in ways that no program can catch. So the valve also needs a
hardware timer, and a tap to close it by hand.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import socket
import sys
import time
from collections.abc import Callable

from fire_hazard_cnn.contract import Request, SharedFiles, WaterStatus
from fire_hazard_cnn.gpio import Output, open_output
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR, SettingsError, load_pins, load_settings

log = logging.getLogger(__name__)

MAX_OPEN_S = 30.0
STEP_S = 0.1  # how quickly it reacts
REPORT_EVERY_S = 1.0


class Water:
    def __init__(self, shared: SharedFiles, valve: Output, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._shared = shared
        self._valve = valve
        self._monotonic = monotonic
        self._close_at: float | None = None  # None while it should be closed
        self._opened_by: str | None = None
        self._is_open = False  # what the valve really does, as far as we know
        self._open_problem = ""  # why the last request to open failed. Shown until the next request
        self._close_problem = ""
        self._reported: tuple | None = None
        self._reported_at = float("-inf")

    def step(self) -> None:
        # The time limit comes first, and nothing after it can prevent it.
        if self._close_at is not None and self._monotonic() >= self._close_at:
            log.info("closing: the time is up")
            self._close_at = None
        try:
            requests = self._shared.take_requests("water")
        except OSError:
            log.exception("can't read the requests, so the water stays closed")
            self._close_at, requests = None, []  # nobody could stop it now
        for request in requests:
            self._obey(request)
        self._switch()
        self._report()

    def _obey(self, request: Request) -> None:
        log.info("asked to %s by %s", "open" if request.on else "close", request.by)
        self._open_problem = ""
        if not request.on:
            self._close_at = None
        elif self._close_at is None:
            self._close_at = self._monotonic() + MAX_OPEN_S
            self._opened_by = request.by

    def _switch(self) -> None:
        """Make the valve do what it should. Every time, in case something else switched it."""
        if self._close_at is not None:
            try:
                self._valve.set(True)
                self._is_open = True
                return
            except Exception as e:  # don't try again by itself: a person decides
                log.exception("the water didn't open")
                self._open_problem = f"The water didn't open: {e}"
                self._close_at = None
        try:
            self._valve.set(False)
            self._is_open, self._close_problem = False, ""
        except Exception as e:  # do try again, at every step
            self._is_open = True  # maybe not, but better to check for nothing than to have a flood
            if not self._close_problem:
                log.exception("THE WATER DOESN'T CLOSE")
            self._close_problem = f"The water may still be running. Close the tap by hand! ({e})"

    def _report(self) -> None:
        now = self._monotonic()
        status = WaterStatus(
            is_open=self._is_open,
            opened_by=self._opened_by if self._is_open else None,
            seconds_left=math.ceil(self._close_at - now) if self._close_at is not None else None,
            fault=self._close_problem or self._open_problem or None,
        )
        news = (status.is_open, status.opened_by, status.fault)
        if news == self._reported and now - self._reported_at < REPORT_EVERY_S:
            return
        self._reported, self._reported_at = news, now
        try:
            self._shared.write_water(status)
        except OSError:
            log.exception("couldn't save the water's status")

    def close(self) -> None:
        """Close the valve and let go of its pin."""
        self._valve.close()


def tell_systemd(message: str) -> None:
    """Under systemd: say that this program still works. It is restarted when that stops."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.connect("\0" + address[1:] if address.startswith("@") else address)
        s.sendall(message.encode())


def main() -> None:
    parser = argparse.ArgumentParser(description="Open and close the water when someone asks.")
    parser.add_argument("--fake", action="store_true", help="try it out: never opens a real valve")
    parser.add_argument("--send", choices=["open", "close"], help="ask a program that is already running, then stop")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    if args.fake:
        shared = SharedFiles(FAKE_DATA_DIR, FAKE_LIVE_DIR)
    else:
        try:
            shared = load_settings().shared_files()
        except SettingsError as e:
            raise SystemExit(str(e)) from None

    if args.send:
        # A request to close is always sent: it counts even if the program is only just starting.
        if args.send == "open" and not shared.is_fresh(shared.read_water(), max_age_s=3 * REPORT_EVERY_S):
            raise SystemExit("The water program isn't running")
        shared.send_request("water", on=args.send == "open", by="the terminal")
        return

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        # Trying it out must never open a real valve, also not on a Pi that has one.
        valve = open_output("water", None if args.fake else load_pins().water)
    except (SettingsError, OSError) as e:
        raise SystemExit(str(e)) from None
    water = Water(shared, valve)
    log.info("waiting for requests in %s", shared.requests_dir)
    try:
        tell_systemd("READY=1")
        while True:
            water.step()
            tell_systemd("WATCHDOG=1")
            time.sleep(STEP_S)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        water.close()


if __name__ == "__main__":
    main()
