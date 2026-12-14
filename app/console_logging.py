"""Send the Streamlit process's console output through core's redacting handler.

Streamlit writes past core's format in two ways: when ``rich`` is installed,
as it is here, it prints an uncaught page exception, message included, straight
to stdout; and it gives every logger it creates a stderr handler of its own,
with propagation off. Either way an exception while saving an API key could be
written as is. Here Rich printing is off, and Streamlit's loggers, including
ones it creates later, propagate to the single root handler instead. The
server's WebSocket handshake lines then lose their query string, as the API's
access lines do.
"""

import logging
from functools import cache

import streamlit as st
from juena_core.log import configure_logging
from streamlit import logger as streamlit_logger

from juena.core.config import global_config
from juena.core.log_filters import drop_query_strings


def _propagate_to_root(logger: logging.Logger) -> None:
    """Replace Streamlit's console handler for ``logger`` with propagation."""

    handler = getattr(logger, "streamlit_console_handler", None)
    if handler is not None:
        logger.removeHandler(handler)
        del logger.streamlit_console_handler
    logger.propagate = True


@cache
def configure_console_logging() -> None:
    """Apply core's logging policy to this Streamlit process, once.

    Production writes exception classes and frames, never their messages.
    """

    st.set_option("logger.enableRich", False)
    # Before routing: from then on, uvicorn's WebSocket handshake lines, which
    # the server thread writes meanwhile, reach the root handler. Until the
    # first page run they are not written at all.
    drop_query_strings()
    # Streamlit calls this for each logger it creates and when its
    # configuration is reloaded.
    streamlit_logger.setup_formatter = _propagate_to_root
    for logger in list(logging.root.manager.loggerDict.values()):
        if isinstance(logger, logging.Logger) and hasattr(logger, "streamlit_console_handler"):
            _propagate_to_root(logger)
    configure_logging(
        global_config.LOG_LEVEL,
        exception_messages=global_config.ENVIRONMENT != "production",
    )
