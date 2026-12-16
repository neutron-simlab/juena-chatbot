"""A local mail server for tests. It encrypts like the FZJ server and keeps what it receives."""

from __future__ import annotations

import subprocess
from email import message_from_bytes, policy
from email.message import EmailMessage
from pathlib import Path
from ssl import PROTOCOL_TLS_SERVER, SSLContext

from aiosmtpd.controller import Controller


class MailCatcher(Controller):
    """Start it with ``start()``; the emails are then in ``emails``.

    Attributes:
        emails: Each email with the addresses the server was told to deliver it to.
        refused: Addresses the server does not accept.
        certificate: Set ``SSL_CERT_FILE`` to this file, so a client trusts the server.
    """

    def __init__(self, folder: Path, port: int, *, encrypted: bool = True) -> None:
        """Prepare the server.

        Args:
            folder: Where to write the certificate.
            port: The port to listen on.
            encrypted: Offer STARTTLS, as the FZJ server does.
        """
        self.emails: list[tuple[EmailMessage, list[str]]] = []
        self.refused: set[str] = set()
        self.certificate = folder / "mail.crt"
        options = {}
        if encrypted:
            key = folder / "mail.key"
            subprocess.run([
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost",
                "-addext", "subjectAltName=DNS:localhost", "-keyout", str(key), "-out", str(self.certificate),
            ], check=True, capture_output=True)
            context = SSLContext(PROTOCOL_TLS_SERVER)
            context.load_cert_chain(self.certificate, key)
            options = {"tls_context": context, "require_starttls": True}
        super().__init__(self, hostname="localhost", port=port, **options)

    async def handle_RCPT(self, server, session, envelope, address, rcpt_options) -> str:
        """Accept or refuse one recipient."""
        if address in self.refused:
            return "550 5.1.1 User unknown"
        envelope.rcpt_tos.append(address)
        return "250 OK"

    async def handle_DATA(self, server, session, envelope) -> str:
        """Keep one email."""
        content = envelope.content.replace(b"\r\n", b"\n")  # mail travels with Windows line ends
        self.emails.append((message_from_bytes(content, policy=policy.default), list(envelope.rcpt_tos)))
        return "250 OK"
