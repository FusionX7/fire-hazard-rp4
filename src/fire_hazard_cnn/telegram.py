"""The few Telegram calls the notifier needs.

Errors come in three kinds, because each needs a different answer:
    Unreachable  no internet, or Telegram is having problems  -> try again soon
    Refused      Telegram said no for this chat               -> try this chat later, others now
    BadToken     the bot token is wrong or was revoked        -> stop, a person must fix it
"""

from __future__ import annotations

import json
import logging
from typing import Any

import requests

API_URL = "https://api.telegram.org"
TIMEOUT_S = (5, 10)  # to connect, and to wait for the answer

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

    def send_text(self, chat_id: int, text: str, reply_to: int | None = None, silent: bool = False) -> int:
        """Send a message and return its number in that chat."""
        reply = {} if reply_to is None else {"reply_parameters": _reply(reply_to)}
        return self._call("sendMessage", chat_id=chat_id, text=text, disable_notification=silent, **reply)["message_id"]

    def send_photo(self, chat_id: int, jpeg: bytes, reply_to: int) -> int:
        """Send a photo as a reply, without a sound, and return its number in that chat."""
        return self._call("sendPhoto", photo=jpeg, chat_id=chat_id, disable_notification=True,
                          reply_parameters=_reply(reply_to))["message_id"]

    def _call(self, method: str, photo: bytes | None = None, **params: Any) -> dict:
        if photo is None:
            body = {"json": params}
        else:  # a file can't travel as JSON, so it goes as a form, with JSON inside the fields
            body = {"data": {key: json.dumps(value) for key, value in params.items()},
                    "files": {"photo": ("photo.jpg", photo, "image/jpeg")}}
        try:
            response = self._session.post(f"{self._url}/{method}", timeout=TIMEOUT_S, **body)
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
