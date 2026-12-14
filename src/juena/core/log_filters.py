"""Keep query strings out of uvicorn's request and WebSocket handshake lines.

Reading or downloading a file passes its name as ``?path=``, IFFLogin's logout
carries a SAML message, and a file name can identify a person or an
unpublished experiment. The gateway's access line leaves out the query too.
"""

import logging

__all__ = ["drop_query_strings"]

# How uvicorn writes a WebSocket handshake on uvicorn.error, accepted or refused.
_HANDSHAKE = '%s - "WebSocket %s"'


def _path_only(target: object) -> str:
    return str(target).partition("?")[0]


class _AccessPathOnly(logging.Filter):
    """``client - "METHOD target HTTP/version" status`` on uvicorn.access."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            record.args = (*args[:2], _path_only(args[2]), *args[3:])
        return True


class _HandshakePathOnly(logging.Filter):
    """``client - "WebSocket target" outcome`` on uvicorn.error."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if (isinstance(record.msg, str) and record.msg.startswith(_HANDSHAKE)
                and isinstance(args, tuple) and len(args) >= 2):
            record.args = (args[0], _path_only(args[1]), *args[2:])
        return True


def drop_query_strings() -> None:
    """Cut the query from uvicorn's access and handshake lines; safe to call again.

    The filters sit on the loggers themselves, which uvicorn's own logging
    setup leaves in place when a server starts.
    """

    for name, kind in (("uvicorn.access", _AccessPathOnly), ("uvicorn.error", _HandshakePathOnly)):
        logger = logging.getLogger(name)
        if not any(isinstance(item, kind) for item in logger.filters):
            logger.addFilter(kind())
