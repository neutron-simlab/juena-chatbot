"""The JüNA FastAPI application: core's factory, plus what is JüNA's alone.

`juena_core.server.service.create_app` provides the routes, the streaming, the
startup and shutdown work, and the hook for signing users in. This module passes
in what core cannot know: SAML, background research, the Podman sandbox, and
the paragraph of prompt text that ends the list of staged input files.
"""

import warnings
from urllib.parse import urlsplit
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from langchain_core._api import LangChainBetaWarning

from juena_core.filesystem import get_filesystem
from juena_core.log import configure_logging, get_logger, silence
from juena_core.pdf import DoclingPdfConverter, PdfSettings
from juena_core.sandbox.approvals import SandboxResumeInput, register_sandbox_interrupt
from juena_core.sandbox.runtime import sandbox_lifespan
from juena_core.server.chat.pdf_conversion import PdfConversion
from juena_core.server.service import StreamPolicy, ThreadWorkspace, create_app

from juena.core.config import global_config
from juena.core.log_filters import drop_query_strings
from juena.core.personal_models import credential_error_message
from juena.research import runner as research_runner
from juena.server.admin_endpoints import router as admin_router
from juena.server.auth.endpoints import router as auth_router
from juena.server.auth.cors import SamlLogoutCORSMiddleware
from juena.server.chat_names import router as chat_names_router
from juena.server.credential_endpoints import router as credential_router, require_chat_credentials
from juena.server.evaluation_sharing import evaluation_sharing_lifespan, router as evaluation_router
from juena.server.auth.principal import session_principal
from juena.server.auth.saml import saml_lifespan
from juena.server.mail_alerts import mail_alerts_lifespan
from juena.server.page import router as page_router
from juena.server.tool_labels import JUENA_TOOL_LABELS
from juena.server.research.endpoints import router as research_router
from juena.server.tracing import langfuse_lifespan, start_langfuse
from juena.uploads import UPLOAD_POLICY

# Imported for its side effect: the module registers the agent. Import it here,
# not only in `main.py`: production runs `uvicorn juena.server.service:app`,
# which never runs `main.py`, and without the agent every run answers 404.
import juena.agents.juena_agent  # noqa: F401  register the JüNA supervisor

# Also for its side effect: a model class nobody imports is never created by
# `create_all`, and that fails at the first write rather than at startup.
import juena.server.database.models  # noqa: F401  add this app's tables

# After every import above, so each module's logger, PySAML2's included,
# already exists and comes under the shared redacting format and levels.
# Production writes exception classes and frames, never their messages.
configure_logging(
    global_config.LOG_LEVEL,
    exception_messages=global_config.ENVIRONMENT != "production",
)
# PySAML2 logs the NameID at INFO and whole assertions when verification
# fails. The auth endpoints log fixed reason codes instead.
silence("saml2")
# File names and SAML messages travel in query strings.
drop_query_strings()

warnings.filterwarnings("ignore", category=LangChainBetaWarning)
logger = get_logger(__name__)
logger.info("Service logging initialized")

# Registers both how the approval card is shown and how it is answered. Do it
# before the app is built: an unregistered kind can neither be shown nor answered.
register_sandbox_interrupt()

# Before the app is built: the first run must already carry the handler.
if global_config.LANGFUSE_TRACING:
    start_langfuse()


@asynccontextmanager
async def _optional_saml_lifespan() -> AsyncGenerator[None, None]:
    """Start the SAML SP unless the development bypass replaces it.

    Skipping it is what lets a local checkout run without SP certificates,
    `xmlsec1`, or network access to the FZJ IdP.
    """
    if global_config.AUTH_DEV_BYPASS:
        logger.warning(
            "AUTH_DEV_BYPASS is enabled: SAML is not configured and /auth/dev-login "
            "issues sessions without verifying identity. Development only."
        )
        yield
        return
    async with saml_lifespan():
        yield


def _development_routers() -> tuple:
    """Routes only a development API serves: what `juena eval-run` checks."""
    if not global_config.AUTH_DEV_BYPASS:
        return ()
    from juena.server.eval_endpoints import router as eval_router

    return (eval_router,)


# Docling without OCR, for PDF uploads; the models load on the first PDF.
PDF_SETTINGS = PdfSettings(
    max_pages=global_config.JUENA_PDF_MAX_PAGES,
    timeout_seconds=global_config.JUENA_PDF_TIMEOUT_SECONDS,
    artifacts_path=global_config.JUENA_PDF_MODELS_PATH,
)

app = create_app(
    principal=session_principal,
    invocation_guard=require_chat_credentials,
    invocation_error=credential_error_message,
    filesystem=get_filesystem(),
    upload_policy=UPLOAD_POLICY,
    pdf_conversion=PdfConversion(
        DoclingPdfConverter(PDF_SETTINGS),
        timeout_seconds=PDF_SETTINGS.timeout_seconds,
        max_waiting=global_config.JUENA_PDF_MAX_WAITING,
        queue_wait_seconds=global_config.JUENA_PDF_QUEUE_WAIT_SECONDS,
    ),
    run_controls=True,
    browser_origins=tuple(dict.fromkeys(
        f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"
        for url in (global_config.UI_PUBLIC_URL, global_config.JUENA_PUBLIC_URL)
    )),
    # Core refuses a browser request that changes something unless it comes
    # from the origins above. IFFLogin's page posts to these two from its own
    # site, and neither trusts the session cookie: each is authorized by the
    # SAML signature it carries.
    origin_exempt_paths=("/auth/acs", "/auth/sls"),
    # Core's clarification arm plus the sandbox approval arm; the union exists
    # because `/resume` must accept exactly the kinds this deployment raises.
    resume_input=SandboxResumeInput,
    workspace=ThreadWorkspace(analysis=global_config.SANDBOX_ENABLED),
    # Without the allowlist the sandbox's status events stop reaching the UI;
    # without the silent tool, `execute` stdout reaches the transcript whenever
    # tool payloads are switched on. The labels word this deployment's own
    # tools in the activity log.
    stream_policy=StreamPolicy(
        custom_event_types=frozenset({"sandbox_status"}),
        silent_tools=frozenset({
            "execute", "analyze_tiff", "inspect_data", "plot_data", "fit_data",
            "research_repository", "verify_call",
        }),
        tool_labels=JUENA_TOOL_LABELS,
    ),
    # Prepended to the supervisor's turn. The supervisor has neither `/repos`
    # nor Context7 and cannot read `/inputs` either, so the note says what to
    # put in an objective, not what to do.
    closing_note=(
        "Conversation files are shared under `/workspace`; uploads are in `/workspace/uploads`. "
        "Execution can read this chat’s eligible uploads under `/workspace/uploads`, within the "
        "analysis limits, and the files the user names with @. Name the paths a specialist needs "
        "in the objective you send it."
    ),
    title="juena",
    version="2.0.0",
    extra_routers=(auth_router, credential_router, evaluation_router, admin_router, research_router,
                   chat_names_router, page_router, *_development_routers()),
    # Entered in this order inside the database lifespan, and unwound in
    # reverse before it. Research starts last so recovery can build agents only
    # after their resources are ready; it stops before those resources close.
    # Langfuse enters before them so it flushes last, and the list of users
    # who share their chats is loaded right after it, before any run starts.
    # Mail alerts come before everything, so they can report that one of the
    # others did not start.
    extra_lifespans=(
        mail_alerts_lifespan,
        langfuse_lifespan,
        evaluation_sharing_lifespan,
        _optional_saml_lifespan,
        sandbox_lifespan,
        research_runner.lifespan,
    ),
)

app.add_middleware(SamlLogoutCORSMiddleware, idp_metadata_url=global_config.SAML_IDP_METADATA_URL)
