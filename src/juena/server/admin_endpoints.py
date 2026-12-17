"""What the administration page reads and changes: mail settings and announcements.

The addresses start with ``/auth/`` because every gateway already sends that
part to the API. A new prefix would have to be added to each of them by hand.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy.ext.asyncio import AsyncSession

from juena.server import mail
from juena.server.auth.admin import require_admin
from juena.server.database.models import MailSettings
from juena_core.log import security_event
from juena_core.server.database.connection import get_db_session
from juena_core.server.identity import Principal

router = APIRouter(prefix="/auth/admin", tags=["administration"], dependencies=[Depends(require_admin)])


def _sender(address: str) -> str:
    if not mail.ADDRESS.fullmatch(address) or not address.endswith(f"@{mail.SENDER_DOMAIN}"):
        raise ValueError(f"must be an address that ends in @{mail.SENDER_DOMAIN}")
    return address


def _recipients(text: str) -> str:
    addresses = mail.split_addresses(text)
    if not addresses or not all(mail.ADDRESS.fullmatch(address) for address in addresses):
        raise ValueError("must be one or more email addresses separated by commas")
    return ", ".join(addresses)


class MailSettingsInput(BaseModel):
    """The mail settings an administrator saves; see ``MailSettings`` for each field."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    server: str = Field(pattern=r"^[A-Za-z0-9.-]+$", max_length=253)
    port: int = Field(ge=1, le=65535)
    sender: Annotated[str, AfterValidator(_sender)]
    alert_recipients: Annotated[str, AfterValidator(_recipients)]
    notify_new_users: bool
    notify_problems: bool


Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\r\n]+$")]


class Announcement(BaseModel):
    """One email to every user."""

    model_config = ConfigDict(extra="forbid")
    subject: Line
    text: str = Field(min_length=1, max_length=20_000, pattern=r"\S")


async def _saved_settings(session: AsyncSession) -> MailSettings:
    settings = await mail.mail_settings(session)
    if settings is None:
        raise HTTPException(409, "Save the mail settings first.")
    return settings


async def _answer(session: AsyncSession) -> dict:
    settings = await mail.mail_settings(session)
    return {
        "configured": settings is not None,
        "server": settings.server if settings else mail.DEFAULT_SERVER,
        "port": settings.port if settings else mail.DEFAULT_PORT,
        "sender": settings.sender if settings else "",
        "alert_recipients": settings.alert_recipients if settings else "",
        "notify_new_users": settings.notify_new_users if settings else True,
        "notify_problems": settings.notify_problems if settings else True,
        "user_count": len(await mail.user_addresses(session)),
    }


@router.get("/mail")
async def get_mail(session: AsyncSession = Depends(get_db_session)) -> dict:
    """Return the mail settings, or the suggested ones while none are saved.

    Args:
        session: Database session.

    Returns:
        The settings, whether they are saved, and how many users an
        announcement would reach.
    """
    return await _answer(session)


@router.put("/mail")
async def save_mail(
    payload: MailSettingsInput,
    admin: Principal = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Save the mail settings.

    Args:
        payload: The new settings.
        admin: The administrator.
        session: Database session.

    Returns:
        The same as :func:`get_mail`.
    """
    # merge() changes the one row or creates it, and leaves `problems_sent_at` alone.
    await session.merge(MailSettings(id=1, **payload.model_dump()))
    await session.commit()
    security_event("admin.mail_saved", user_id=admin.id)
    return await _answer(session)


@router.post("/mail/test")
async def send_test(session: AsyncSession = Depends(get_db_session)) -> dict:
    """Send a test email to the addresses that receive alerts.

    Args:
        session: Database session.

    Returns:
        The addresses that got the email, and the ones that did not.

    Raises:
        HTTPException: 409 before the settings are saved, 502 when the mail
            server cannot be reached or refuses the email.
    """
    settings = await _saved_settings(session)
    to = mail.split_addresses(settings.alert_recipients)
    return await _send(settings, to, "Test email from JüNA", "JüNA can send email. Alerts will arrive at this address.\n")


@router.post("/announcement")
async def announce(
    payload: Announcement,
    admin: Principal = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Send one email to every active user who has an address.

    Args:
        payload: The subject and the text.
        admin: The administrator.
        session: Database session.

    Returns:
        The addresses that got the email, and the ones that did not.

    Raises:
        HTTPException: 409 before the settings are saved or when no user has an
            address, 502 when the mail server cannot be reached or refuses it.
    """
    settings = await _saved_settings(session)
    to = await mail.user_addresses(session)
    if not to:
        raise HTTPException(409, "No user has an email address.")
    result = await _send(settings, to, payload.subject, payload.text, hide_recipients=True)
    security_event("admin.announcement_sent", user_id=admin.id,
                   sent=len(result["sent"]), failed=len(result["failed"]))
    return result


async def _send(settings: MailSettings, to: list[str], subject: str, text: str, *, hide_recipients: bool = False) -> dict:
    try:
        failed = await mail.send(settings, subject=subject, text=text, to=to, hide_recipients=hide_recipients)
    except mail.MailError as error:
        raise HTTPException(502, str(error)) from None
    return {"sent": [address for address in to if address not in failed], "failed": failed}
