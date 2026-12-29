"""Waits for button taps from Telegram, in the background.

Telegram holds each request open until something happens, so taps arrive at
once. That wait would hold up the alarms, which is why it has its own thread.
The thread only collects taps, and the notifier acts on them. The exception is
``at_once``: "Stop water" can't wait until the notifier has finished sending a photo.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from queue import Queue

from fire_hazard_cnn.telegram import BadToken, Refused, Tap, Telegram, Unreachable

log = logging.getLogger(__name__)

UNREACHABLE_WAIT_S = 5.0
REFUSED_WAIT_S = 30.0


class TapListener(threading.Thread):
    def __init__(self, telegram: Telegram, sleep: Callable[[float], None] = time.sleep,
                 at_once: Callable[[Tap], None] = lambda tap: None) -> None:
        super().__init__(name="tap-listener", daemon=True)
        self._telegram = telegram
        self._sleep = sleep
        self._at_once = at_once  # runs in this thread, before the notifier gets the tap
        self.taps: Queue[Tap | BadToken] = Queue()  # call task_done() after acting on one

    def run(self) -> None:
        offset = None
        while True:
            try:
                offset, taps = self._telegram.wait_for_taps(offset)
            except BadToken as e:
                self.taps.put(e)  # the main program stops on this
                return
            except Unreachable:
                self._sleep(UNREACHABLE_WAIT_S)  # the notifier already logs that it is offline
                continue
            except Refused as e:
                # Telegram gives taps to one program only, so two notifiers would each miss some.
                log.error("can't receive button taps: %s. Is another notifier using this bot, "
                          "such as one on the Pi?", e)
                self._sleep(e.retry_after_s or REFUSED_WAIT_S)
                continue
            except Exception:
                log.exception("can't receive button taps")  # but keep trying: a dead thread is easy to miss
                self._sleep(REFUSED_WAIT_S)
                continue
            for tap in taps:
                try:
                    self._at_once(tap)
                except Exception:  # the notifier gets the tap as well, and tells people if it fails
                    log.exception("couldn't act on a tap at once")
                self.taps.put(tap)
            # Asking again tells Telegram to forget these taps, so first wait until
            # they are dealt with. If we crash before that, they come again.
            self.taps.join()
