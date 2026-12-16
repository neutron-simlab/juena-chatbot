"""Send email through the mail server an administrator chose.

The FZJ mail server accepts email from inside the network without a login on
port 25; its port 587 requires one, which JüNA does not support. The connection
is always encrypted.
"""

from __future__ import annotations

import asyncio
import re
import smtplib
import ssl
from collections.abc import Sequence
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import localtime, make_msgid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from juena.server.database.models import MailSettings
from juena_core.server.database.models import User

DEFAULT_SERVER = "mail.fz-juelich.de"
DEFAULT_PORT = 25
SENDER_DOMAIN = "fz-juelich.de"
#: What the browser's own email field accepts. ASCII only: the FZJ server
#: refuses other characters in an address.
ADDRESS = re.compile(
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*"
)
#: Every mail server must accept at least this many recipients per email.
RECIPIENTS_PER_EMAIL = 100
TIMEOUT_SECONDS = 20


class MailError(Exception):
    """The email could not be sent. The text says why and is safe to show to an administrator."""


async def mail_settings(session: AsyncSession) -> MailSettings | None:
    """Return the saved mail settings, or None while email is not set up.

    Args:
        session: Database session.
    """
    return await session.get(MailSettings, 1)


def split_addresses(text: str) -> list[str]:
    """Split addresses separated by commas, as the browser's email field sends them.

    Args:
        text: The addresses.

    Returns:
        The addresses without surrounding spaces; empty parts are dropped.
    """
    return [address for part in text.split(",") if (address := part.strip())]


async def user_addresses(session: AsyncSession) -> list[str]:
    """Return the email address of every active user, each once.

    IFFLogin does not give every user an address, and one that cannot be used
    is left out.

    Args:
        session: Database session.
    """
    rows = await session.scalars(select(User.email).where(User.is_active, User.email.is_not(None)))
    addresses = {address.strip().lower(): address.strip() for address in rows}
    return sorted(address for address in addresses.values() if ADDRESS.fullmatch(address))


async def send(
    settings: MailSettings, *, subject: str, text: str, to: Sequence[str], hide_recipients: bool = False
) -> list[str]:
    """Send one plain-text email.

    Args:
        settings: The mail server and the sender.
        subject: The subject, on one line.
        text: The email's text.
        to: The addresses to send to.
        hide_recipients: Keep the recipients secret from each other.

    Returns:
        The addresses that did not get the email; empty when all went well.

    Raises:
        MailError: Nobody got the email.
    """
    message = EmailMessage()
    message["From"] = Address("JüNA", addr_spec=settings.sender)
    message["To"] = "undisclosed-recipients:;" if hide_recipients else ", ".join(to)
    message["Subject"] = subject
    message["Date"] = localtime()
    message["Message-ID"] = make_msgid(domain=SENDER_DOMAIN)
    message["Auto-Submitted"] = "auto-generated"  # no out-of-office replies
    message.set_content(text)

    where = f"{settings.server}, port {settings.port}"
    try:
        # smtplib waits for the server, so it runs beside the event loop.
        failed = await asyncio.to_thread(_deliver, settings.server, settings.port, message, list(to))
    except smtplib.SMTPNotSupportedError:
        raise MailError(f"The mail server ({where}) does not offer an encrypted connection.") from None
    except ssl.SSLError:
        raise MailError(f"The certificate of the mail server ({where}) could not be verified.") from None
    except smtplib.SMTPResponseException as error:
        answer = error.smtp_error.decode(errors="replace") if isinstance(error.smtp_error, bytes) else error.smtp_error
        raise MailError(f"The mail server refused the email: {error.smtp_code} {answer}") from None
    except (smtplib.SMTPException, OSError):
        raise MailError(f"The mail server cannot be reached ({where}).") from None
    if len(failed) == len(to):
        raise MailError("The mail server refused every recipient address.")
    return failed


def _deliver(server: str, port: int, message: EmailMessage, recipients: list[str]) -> list[str]:
    """Hand the email to the server, in groups, and return the addresses that did not get it."""
    failed: list[str] = []
    with smtplib.SMTP(server, port, timeout=TIMEOUT_SECONDS) as smtp:
        smtp.starttls(context=ssl.create_default_context())
        for start in range(0, len(recipients), RECIPIENTS_PER_EMAIL):
            group = recipients[start:start + RECIPIENTS_PER_EMAIL]
            try:
                # Only the server sees `to_addrs`; the email shows its own "To".
                failed += smtp.send_message(message, to_addrs=group)
            except smtplib.SMTPRecipientsRefused:
                failed += group
            except (smtplib.SMTPException, OSError):
                if start == 0:
                    raise
                # Earlier groups have their email, so say who is missing instead.
                return failed + recipients[start:]
    return failed
