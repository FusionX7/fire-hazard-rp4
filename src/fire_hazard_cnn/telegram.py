"""The few Telegram calls the notifier needs.

Errors come in three kinds, because each needs a different answer:
    Unreachable  no internet, or Telegram is having problems  -> try again soon
    Refused      Telegram said no for this chat               -> try this chat later, others now
    BadToken     the bot token is wrong or was revoked        -> stop, a person must fix it
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import requests

API_URL = "https://api.telegram.org"
TIMEOUT_S = (5, 10)  # to connect, and to wait for the answer
TAP_WAIT_S = 25  # how long Telegram holds a request open while nobody taps anything

Buttons = Sequence[Sequence[tuple[str, str]]]  # rows of (what it says, what we get back when it is tapped)

# At its most detailed level this library logs web addresses, and ours hold the token.
logging.getLogger("urllib3").setLevel(logging.INFO)


class TelegramError(Exception):
    """No message of these errors ever holds the token."""


class Unreachable(TelegramError):
    pass


class BadToken(TelegramError):
    pass


class Refused(TelegramError):
    def __init__(self, description: str, retry_after_s: float | None) -> None:
        super().__init__(description)
        self.retry_after_s = retry_after_s  # set when we sent too many messages


@dataclass(frozen=True)
class Tap:
    """Someone tapped a button."""

    id: str
    user_id: int
    name: str
    data: str  # from the button


def _keyboard(buttons: Buttons) -> dict:
    return {"inline_keyboard": [[{"text": text, "callback_data": data} for text, data in row] for row in buttons]}


def _reply(message_id: int) -> dict:
    # It still goes out if the message it answers was deleted.
    return {"message_id": message_id, "allow_sending_without_reply": True}


class Telegram:
    def __init__(self, token: str, api_url: str = API_URL) -> None:
        self._url = f"{api_url}/bot{token}"
        self._session = requests.Session()

    def get_name(self) -> str:
        """The bot's username. Also shows that the token works."""
        return self._call("getMe")["username"]

    def send_text(self, chat_id: int, text: str, reply_to: int | None = None, silent: bool = False,
                  buttons: Buttons = ()) -> int:
        """Send a message and return its number in that chat."""
        extra = {}
        if reply_to is not None:
            extra["reply_parameters"] = _reply(reply_to)
        if buttons:
            extra["reply_markup"] = _keyboard(buttons)
        return self._call("sendMessage", chat_id=chat_id, text=text, disable_notification=silent, **extra)["message_id"]

    def edit_text(self, chat_id: int, message_id: int, text: str, buttons: Buttons) -> None:
        self._call("editMessageText", chat_id=chat_id, message_id=message_id, text=text,
                   reply_markup=_keyboard(buttons))

    def answer_tap(self, tap_id: str, text: str, alert: bool = False) -> None:
        """Show a short note on the screen of whoever tapped. An alert stays until they close it."""
        self._call("answerCallbackQuery", callback_query_id=tap_id, text=text, show_alert=alert)

    def wait_for_taps(self, offset: int | None) -> tuple[int | None, list[Tap]]:
        """Wait until someone taps a button, or for TAP_WAIT_S.

        Pass the returned number to the next call. That confirms these taps, and
        Telegram won't send them again.
        """
        start = {} if offset is None else {"offset": offset}
        updates = self._call("getUpdates", wait_s=TAP_WAIT_S, timeout=TAP_WAIT_S,
                             allowed_updates=["callback_query"], **start)
        taps = []
        for update in updates:
            offset = update["update_id"] + 1
            tap = update.get("callback_query")
            if tap and "data" in tap:  # messages to the bot can still turn up here, and are skipped
                name = " ".join(str(tap["from"].get("first_name", "")).split())[:40] or "someone"
                taps.append(Tap(id=tap["id"], user_id=tap["from"]["id"], name=name, data=tap["data"]))
        return offset, taps

    def send_photo(self, chat_id: int, jpeg: bytes, reply_to: int) -> int:
        """Send a photo as a reply, without a sound, and return its number in that chat."""
        return self._call("sendPhoto", photo=jpeg, chat_id=chat_id, disable_notification=True,
                          reply_parameters=_reply(reply_to))["message_id"]

    def _call(self, method: str, photo: bytes | None = None, wait_s: float = 0, **params: Any) -> Any:
        if photo is None:
            body = {"json": params}
        else:  # a file can't travel as JSON, so it goes as a form, with JSON inside the fields
            body = {"data": {key: json.dumps(value) for key, value in params.items()},
                    "files": {"photo": ("photo.jpg", photo, "image/jpeg")}}
        connect_s, answer_s = TIMEOUT_S
        try:
            response = self._session.post(f"{self._url}/{method}", timeout=(connect_s, answer_s + wait_s), **body)
        except requests.RequestException as e:
            # The original error names the web address, and so the token. "from None" drops it.
            raise Unreachable(type(e).__name__) from None
        try:
            answer = response.json()
            if answer["ok"] is True:
                return answer["result"]
            code, description = int(answer["error_code"]), str(answer["description"])
        except (ValueError, KeyError, TypeError):
            # Not Telegram's format. Often a Wi-Fi login page, or a router's error page.
            raise Unreachable(f"unexpected answer, HTTP {response.status_code}") from None
        if code in (401, 404):
            raise BadToken(description)
        if code >= 500:
            raise Unreachable(f"Telegram error {code}")
        retry_after = (answer.get("parameters") or {}).get("retry_after")
        raise Refused(f"{description} ({code})", retry_after)
