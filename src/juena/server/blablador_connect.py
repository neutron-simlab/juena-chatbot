"""Short-lived, session-bound Blablador key requests for the single API worker."""

import asyncio
from dataclasses import dataclass, field
import re
from time import monotonic
from uuid import UUID

from cryptography.fernet import Fernet
from fastapi import HTTPException
import httpx

from juena.core.config import global_config
from juena_core.server.identity import hash_session_token

API_ENDPOINT = "https://api.blablador.fz-juelich.de/v1"
_GENERATOR = "https://token.blablador.fz-juelich.de"
_REQUESTS = _GENERATOR + "/api/v1/key-requests"


@dataclass(repr=False)
class KeyRequest:
    session_hash: str
    user_code: str
    request_id: str
    deadline: float
    interval: int
    next_poll: float
    encrypted_key: bytes | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def collect(self) -> str:
        """Collect at most once. Keep the key encrypted while validation is retried."""
        if monotonic() < self.next_poll:
            return "checking" if self.encrypted_key else "pending"
        # All users share the server's IP and the default 120 polls/minute.
        delay = max(self.interval, (len(_pending) + 1) // 2)
        self.next_poll = monotonic() + delay
        if self.encrypted_key:
            return "approved"
        try:
            async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
                response = await client.post(_REQUESTS + "/poll", json={"request_id": self.request_id})
            if response.status_code == 429:
                retry = response.headers.get("Retry-After", "")
                self.interval = min(60, self.interval * 2)
                self.next_poll = monotonic() + max(delay, self.interval, int(retry) if retry.isdecimal() else 0)
                return "pending"
            if response.is_client_error or response.is_redirect:
                raise HTTPException(502, "Blablador refused the connection. Please reconnect.")
            response.raise_for_status()
            body = response.json()
            status = body["status"]
            if status in ("pending", "denied", "expired"):
                return status
            if status == "approved" and re.fullmatch(r"[!-~]{1,4096}", body["token"]):
                self.encrypted_key = Fernet(global_config.JUENA_SECRET_KEY).encrypt(body["token"].encode())
                return status
        except httpx.HTTPError:
            self.next_poll = monotonic() + max(5, delay)
            return "pending"
        except (ValueError, KeyError, TypeError):
            pass
        raise HTTPException(502, "Blablador returned an invalid approval. Please reconnect.")

    def key(self) -> str:
        """Decrypt only for the existing validation and save path."""
        assert self.encrypted_key is not None
        return Fernet(global_config.JUENA_SECRET_KEY).decrypt(self.encrypted_key).decode()

    def retry_validation(self) -> None:
        """Pace retries independently of the generator's one-time delivery."""
        self.next_poll = monotonic() + max(5, self.interval)


_pending: dict[UUID, KeyRequest] = {}


def current(user_id: UUID, session_token: str, user_code: str) -> KeyRequest | None:
    """A later sign-in or a different tab's replacement cannot claim this approval."""
    item = _pending.get(user_id)
    if (item and item.user_code == user_code and item.session_hash == hash_session_token(session_token)
            and monotonic() < item.deadline):
        return item
    return None


def discard(user_id: UUID, code: str | None = None) -> None:
    """A timer for an earlier request must never remove its replacement."""
    if code is None or (user_id in _pending and _pending[user_id].user_code == code):
        _pending.pop(user_id, None)


async def start(user_id: UUID, session_token: str) -> dict:
    """Ask the official generator for a personal key without forwarding JüNA credentials."""
    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.post(_REQUESTS, json={
                "name": "JüNA Chatbot", "description": "Personal key stored encrypted in your JüNA profile.",
                "days": 365,
            })
        if response.status_code == 429:
            raise HTTPException(429, "Too many connection requests. Try again in a minute.")
        response.raise_for_status()
        body = response.json()
        code, secret = body["user_code"], body["request_id"]
        interval, lifetime = body["interval"], body["expires_in"]
        url = f"{_GENERATOR}/key-requests/{code}"
        if (not re.fullmatch(r"[A-Z2-9]{4}-[A-Z2-9]{4}", code) or body["approve_url"] != url
                or not isinstance(secret, str) or not secret
                or type(interval) is not int or type(lifetime) is not int or not 1 <= interval < lifetime <= 600):
            raise ValueError
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise HTTPException(502, "Cannot connect to Blablador. Try again or enter a key in My profile.") from None
    started = monotonic()
    _pending[user_id] = KeyRequest(hash_session_token(session_token), code, secret,
                                   started + lifetime, interval, started + interval)
    asyncio.get_running_loop().call_later(lifetime, discard, user_id, code)
    return {"user_code": code, "approve_url": url}
