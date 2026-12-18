import os
from pathlib import Path
from typing import Dict
from dotenv import load_dotenv
from cryptography.fernet import Fernet
from juena.core.personal_models import blablador_key

import juena_core
from juena_core.filesystem import ConversationFilesystem, configure_filesystem
from juena_core.filesystem.storage import WorkspaceStore
from juena_core.sandbox.config import OpenSandboxSettings, SandboxRuntimeSettings, configure_sandbox

from juena.core.paths import repo_root


from juena_core.schema.llm_models import BlabladorModelName as _BlabladorModelName

# Keep the built-in default in step with the enum the UI filters against.
_BLABLADOR_DEFAULT_MODEL_ID = _BlabladorModelName.DEEPSEEK_V41_FLASH_HZDR.value


def _repo_data_dir(*parts: str) -> Path:
    """Build a path inside the repository-local data directory."""
    return repo_root() / "data" / Path(*parts)


# If JUENA_ENV_PATH is set (e.g. in Docker), use it; otherwise use <repo_root>/.env
# so that "cp env.example .env" in the repo root works without extra configuration.
path_env = os.getenv("JUENA_ENV_PATH")
if path_env is None or path_env == "":
    path_env = str(repo_root() / ".env")
# override=False so system environment variables win over the .env file.
load_dotenv(path_env, override=False)


class Config:
    """Essential configuration for JueNA, read from the environment and ``.env``.

    Each setting is described where it is defined.
    """

    OPENAI_API_KEY = None
    JUENA_SECRET_KEY = os.getenv("JUENA_SECRET_KEY", "")

    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")

    # Self-hosted Langfuse (deploy/langfuse/). Independent of LangSmith: with
    # both on, every run is traced to both, which only development allows. No
    # default URL on purpose -- the SDK's own default is Langfuse Cloud, and
    # chats must never go there by accident.
    LANGFUSE_TRACING = os.getenv("LANGFUSE_TRACING", "false").lower() == "true"
    LANGFUSE_BASE_URL = (os.getenv("LANGFUSE_BASE_URL") or "").strip() or None
    LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
    LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
    # Keys the pseudonyms that stand in for user ids in traces. Losing or
    # changing it starts new pseudonyms: a user's old traces no longer group
    # with new ones. Required in production; development makes one up per run.
    LANGFUSE_PSEUDONYM_KEY = os.getenv("LANGFUSE_PSEUDONYM_KEY", "")
    # The deployed revision, so traces can be compared across releases.
    JUENA_RELEASE = (os.getenv("JUENA_RELEASE") or "").strip() or None

    DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "blablador")
    FALLBACK_PROVIDER = os.getenv("FALLBACK_PROVIDER", "blablador")

    # Required by shared core settings, but this application offers Blablador only.
    OPENAI_DEFAULT_MODEL = ""
    OPENAI_AVAILABLE_MODELS = None

    # Blablador (OpenAI-compatible API)
    BLABLADOR_API_KEY = staticmethod(blablador_key)
    BLABLADOR_BASE_URL = os.getenv("BLABLADOR_BASE_URL", "https://api.blablador.fz-juelich.de/v1")
    BLABLADOR_DEFAULT_MODEL = os.getenv(
        "BLABLADOR_DEFAULT_MODEL",
        _BLABLADOR_DEFAULT_MODEL_ID,
    )
    BLABLADOR_EMBEDDING_MODEL = os.getenv(
        "BLABLADOR_EMBEDDING_MODEL", "alias-qwen3-8b-embeddings"
    )
    # Comma-separated. Unset, every model in the BlabladorModelName enum is offered.
    BLABLADOR_AVAILABLE_MODELS = os.getenv("BLABLADOR_AVAILABLE_MODELS")

    # An explicit DEFAULT_MODEL still wins, which is what keeps older .env files working.
    _default_model_explicit = os.getenv("DEFAULT_MODEL")
    DEFAULT_MODEL = _default_model_explicit or BLABLADOR_DEFAULT_MODEL

    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "10000"))
    TIMEOUT_SECONDS = int(os.getenv("TIMEOUT_SECONDS", "60"))
    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

    # Send full tool results to the UI instead of a one-line activity summary.
    # Off by default: payloads are large, the model has already consumed them,
    # and rendering them buries the answer. Useful when debugging tool output.
    STREAM_TOOL_PAYLOADS = os.getenv("STREAM_TOOL_PAYLOADS", "false").lower() == "true"

    # Context7 MCP (optional external library/framework documentation tools)
    CONTEXT7_MCP_URL = os.getenv("CONTEXT7_MCP_URL", "https://mcp.context7.com/mcp")
    CONTEXT7_TIMEOUT_SECONDS = int(os.getenv("CONTEXT7_TIMEOUT_SECONDS", "30"))

    # juena-rag, the shared retrieval service, and the only search backend: the
    # repository tools search pgvector over HTTP. Required: unset,
    # `build_search_index()` refuses to start rather than serve from nothing.
    JUENA_RAG_URL = os.getenv("JUENA_RAG_URL", "").strip() or None

    # The API admits foreground analyses and talks to a private OpenSandbox service.
    SANDBOX_ENABLED = os.getenv("SANDBOX_ENABLED", "false").lower() == "true"
    # Development can show the starter for UI review without claiming that a
    # command can run. The click is intercepted until SANDBOX_ENABLED is true.
    SANDBOX_STARTER_PREVIEW = (
        os.getenv(
            "SANDBOX_STARTER_PREVIEW",
            "true"
            if os.getenv("ENVIRONMENT", "development").lower() != "production"
            else "false",
        ).lower()
        == "true"
    )
    SANDBOX_IDENTITY_SECRET = os.getenv("SANDBOX_IDENTITY_SECRET")
    SANDBOX_WORKSPACE_ROOT = Path(
        os.getenv("SANDBOX_WORKSPACE_ROOT", str(_repo_data_dir("sandbox-workspaces")))
    )
    # Global admission limit across API processes.
    SANDBOX_CONCURRENCY = int(os.getenv("SANDBOX_CONCURRENCY", "1"))
    OPENSANDBOX_DOMAIN = os.getenv("OPENSANDBOX_DOMAIN", "")
    OPENSANDBOX_API_KEY = os.getenv("OPENSANDBOX_API_KEY", "")
    OPENSANDBOX_IMAGE = os.getenv("OPENSANDBOX_IMAGE", "")
    OPENSANDBOX_STAGING_ROOT = Path(os.getenv("OPENSANDBOX_STAGING_ROOT", "/sandbox-selected"))
    OPENSANDBOX_HOST_STAGING_ROOT = Path(os.getenv("OPENSANDBOX_HOST_STAGING_ROOT", "/var/lib/juena-opensandbox/runtime/selected"))
    OPENSANDBOX_PROTOCOL = os.getenv("OPENSANDBOX_PROTOCOL", "http")
    SANDBOX_EXECUTION_TIMEOUT_SECONDS = int(
        os.getenv("SANDBOX_EXECUTION_TIMEOUT_SECONDS", "600")
    )
    SANDBOX_MAX_OUTPUT_BYTES = int(os.getenv("SANDBOX_MAX_OUTPUT_BYTES", "100000"))
    # CPU and memory are requested for each workload. The installation reserves
    # the storage budget and the API verifies it before running a command.
    SANDBOX_CPU_LIMIT = os.getenv("SANDBOX_CPU_LIMIT", "2")
    SANDBOX_MEMORY_LIMIT = os.getenv("SANDBOX_MEMORY_LIMIT", "4g")
    SANDBOX_WORKSPACE_LIMIT_BYTES = int(
        os.getenv("SANDBOX_WORKSPACE_LIMIT_BYTES", str(5 * 1024**3))
    )
    SANDBOX_IDLE_TTL_SECONDS = int(
        os.getenv("SANDBOX_IDLE_TTL_SECONDS", str(24 * 3600))
    )
    SANDBOX_ARTIFACT_ROOT = Path(
        os.getenv("SANDBOX_ARTIFACT_ROOT", str(_repo_data_dir("artifacts")))
    )
    SANDBOX_AUDIT_FILE = Path(
        os.getenv("SANDBOX_AUDIT_FILE", str(_repo_data_dir("audit", "sandbox.jsonl")))
    )

    # PDF uploads are converted to Markdown with Docling before the turn starts.
    # One conversion runs at a time and JUENA_PDF_MAX_WAITING more may wait,
    # each at most JUENA_PDF_QUEUE_WAIT_SECONDS (unset: about one conversion).
    # JUENA_PDF_MODELS_PATH holds Docling's models; unset, they are downloaded
    # from Hugging Face on first use, which an intranet server cannot do.
    JUENA_PDF_MAX_PAGES = int(os.getenv("JUENA_PDF_MAX_PAGES", "100"))
    JUENA_PDF_TIMEOUT_SECONDS = float(os.getenv("JUENA_PDF_TIMEOUT_SECONDS", "120"))
    JUENA_PDF_QUEUE_WAIT_SECONDS = (
        float(os.environ["JUENA_PDF_QUEUE_WAIT_SECONDS"])
        if os.getenv("JUENA_PDF_QUEUE_WAIT_SECONDS", "").strip() else None
    )
    JUENA_PDF_MAX_WAITING = int(os.getenv("JUENA_PDF_MAX_WAITING", "2"))
    JUENA_PDF_MODELS_PATH = (
        Path(os.environ["JUENA_PDF_MODELS_PATH"])
        if os.getenv("JUENA_PDF_MODELS_PATH", "").strip() else None
    )

    SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
    SERVER_PORT = int(os.getenv("SERVER_PORT", "8080"))
    UI_PORT = int(os.getenv("UI_PORT", "9501"))

    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    # Exactly these two names. Development is the permissive mode: it allows
    # the sign-in bypass, drops the HTTPS requirement and makes up a SAML key.
    # A misspelt `production` must stop the process, not quietly weaken it.
    if ENVIRONMENT not in ("development", "production"):
        raise RuntimeError(
            f"ENVIRONMENT must be 'development' or 'production', not {ENVIRONMENT!r}."
        )
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    _development = ENVIRONMENT.lower() != "production"

    # Streamlit talks to FastAPI over this server-side URL. Browsers must never
    # be sent here because production commonly uses private Compose DNS.
    JUENA_API_INTERNAL_URL = os.getenv(
        "JUENA_API_INTERNAL_URL",
        "http://localhost:8080",
    )
    # Browser-facing origin used to construct authentication links. Production
    # deliberately has no localhost default and is validated at startup.
    JUENA_PUBLIC_URL = os.getenv(
        "JUENA_PUBLIC_URL",
        "http://localhost:8080" if _development else None,
    )
    # Browser-facing origin of the UI. Needed in development, where FastAPI and
    # Streamlit run on separate localhost ports. A production gateway serves
    # both from JUENA_PUBLIC_URL, so this defaults to that origin.
    UI_PUBLIC_URL = os.getenv(
        "UI_PUBLIC_URL",
        "http://localhost:9501" if _development else JUENA_PUBLIC_URL,
    )

    # Application log directory (for date-based log files)
    LOG_DIR = os.getenv("LOG_DIR", "/tmp/logs")

    # Postgres is required by the authenticated production service. Imports and
    # unit tests remain possible without it; the FastAPI lifespan fails clearly.
    DATABASE_URL = os.getenv("DATABASE_URL")
    # Upper bound for the psycopg pool shared by the LangGraph checkpointer
    # and Store. SQLAlchemy manages its own pool for the application tables.
    DATABASE_POOL_MAX_SIZE = int(os.getenv("DATABASE_POOL_MAX_SIZE", "20"))

    # SAML service-provider settings.
    SAML_IDP_METADATA_URL = os.getenv(
        "SAML_IDP_METADATA_URL",
        "https://ifflogin.fz-juelich.de/saml/idp.xml",
    )
    SAML_IDP_METADATA_CERT_FILE = os.getenv("SAML_IDP_METADATA_CERT_FILE", "")
    SAML_METADATA_REFRESH_SECONDS = int(os.getenv("SAML_METADATA_REFRESH_SECONDS", "21600"))
    SAML_ORGANIZATION_NAME = os.getenv("SAML_ORGANIZATION_NAME", "")
    SAML_ORGANIZATION_URL = os.getenv("SAML_ORGANIZATION_URL", "")
    SAML_CONTACT_NAME = os.getenv("SAML_CONTACT_NAME", "")
    SAML_CONTACT_EMAIL = os.getenv("SAML_CONTACT_EMAIL", "")
    SAML_SP_ENTITY_ID = os.getenv(
        "SAML_SP_ENTITY_ID",
        "http://localhost:8080/auth/metadata" if _development else None,
    )
    SAML_SP_ACS_URL = os.getenv(
        "SAML_SP_ACS_URL",
        "http://localhost:8080/auth/acs" if _development else None,
    )
    SAML_SP_SLS_URL = os.getenv(
        "SAML_SP_SLS_URL",
        "http://localhost:8080/auth/sls" if _development else None,
    )
    SAML_SP_CERT_FILE = os.getenv(
        "SAML_SP_CERT_FILE",
        str(_repo_data_dir("saml", "sp.crt")) if _development else None,
    )
    SAML_SP_KEY_FILE = os.getenv(
        "SAML_SP_KEY_FILE",
        str(_repo_data_dir("saml", "sp.key")) if _development else None,
    )
    XMLSEC_BINARY = os.getenv("XMLSEC_BINARY", "/usr/bin/xmlsec1")

    # Development-only sign-in bypass, for running without an SP registered
    # with the FZJ IdP. Refused outright outside development: the process will
    # not start rather than silently exposing an unauthenticated login route.
    # See deploy/sign-in/SAML-IFFLOGIN.md.
    _auth_dev_bypass = os.getenv("AUTH_DEV_BYPASS", "false").lower() == "true"
    if _auth_dev_bypass and not _development:
        raise RuntimeError(
            "AUTH_DEV_BYPASS cannot be enabled when ENVIRONMENT is production. "
            "It issues sessions without verifying any identity."
        )
    AUTH_DEV_BYPASS = _auth_dev_bypass
    # Off only for `juena eval-serve`: a foreground benchmark must neither run
    # the research queued in the development database nor queue any.
    BACKGROUND_RESEARCH = os.getenv("BACKGROUND_RESEARCH", "true").lower() == "true"
    SESSION_COOKIE_SECURE = (
        os.getenv(
            "SESSION_COOKIE_SECURE",
            "false" if _development else "true",
        ).lower()
        == "true"
    )
    SESSION_TTL_HOURS = int(os.getenv("SESSION_TTL_HOURS", "8"))

    @classmethod
    def _check_provider_available(cls, provider_name: str) -> bool:
        """
        Check if a provider is available based on config attributes.

        This is used during initialization before the registry is available.
        """
        return provider_name.lower() == "blablador" and bool(cls.BLABLADOR_BASE_URL)

    @classmethod
    def get_available_providers(cls) -> Dict[str, bool]:
        """Map each supported provider to whether it is available.

        Personal readiness is checked by the API. Uses direct config checks to
        avoid circular imports during initialization.

        Returns:
            Provider name to availability.
        """
        from juena_core.schema.llm_models import Provider

        return {p.value: cls._check_provider_available(p.value) for p in Provider}

    @classmethod
    def validate_required(cls):
        """Validate that required environment variables are set.

        Raises:
            ValueError: One or more settings are missing or unsafe; the message
                lists every problem found.
        """
        errors = []

        try:
            Fernet(cls.JUENA_SECRET_KEY)
        except (ValueError, TypeError):
            errors.append("JUENA_SECRET_KEY must be a persistent Fernet key for personal credentials")
        if cls.DEFAULT_PROVIDER.lower() != "blablador":
            errors.append("DEFAULT_PROVIDER must be blablador; users add personal keys in My profile")
        if cls.FALLBACK_PROVIDER and cls.FALLBACK_PROVIDER.lower() != "blablador":
            errors.append("FALLBACK_PROVIDER must be blablador or empty")
        from urllib.parse import urlsplit
        for name in ("BLABLADOR_BASE_URL", "CONTEXT7_MCP_URL"):
            url = urlsplit(getattr(cls, name) or "")
            if url.scheme != "https" or not url.netloc or url.username or url.query or url.fragment:
                errors.append(f"{name} must be an HTTPS service URL without credentials, query or fragment")

        if cls.LANGSMITH_TRACING and not cls.LANGSMITH_API_KEY:
            errors.append(
                "LANGSMITH_API_KEY is required when LANGSMITH_TRACING is enabled"
            )
        if cls.LANGSMITH_TRACING and not cls._development:
            errors.append(
                "LANGSMITH_TRACING must be false in production: LangSmith would "
                "receive every conversation's full text"
            )

        if cls.LANGFUSE_TRACING:
            for setting_name in (
                "LANGFUSE_BASE_URL",
                "LANGFUSE_PUBLIC_KEY",
                "LANGFUSE_SECRET_KEY",
            ):
                if not getattr(cls, setting_name):
                    errors.append(
                        f"{setting_name} is required when LANGFUSE_TRACING is enabled"
                    )
            if not cls._development and len(cls.LANGFUSE_PSEUDONYM_KEY) < 32:
                errors.append(
                    "LANGFUSE_PSEUDONYM_KEY must contain at least 32 characters when "
                    "LANGFUSE_TRACING is enabled in production"
                )
            # The SDK has its own off switch. Left at false it would silently
            # drop every trace while startup reported Langfuse as enabled.
            if os.getenv("LANGFUSE_TRACING_ENABLED", "").strip().lower() == "false":
                errors.append(
                    "LANGFUSE_TRACING_ENABLED=false conflicts with "
                    "LANGFUSE_TRACING=true; remove LANGFUSE_TRACING_ENABLED"
                )

        if not cls.SANDBOX_IDENTITY_SECRET or len(cls.SANDBOX_IDENTITY_SECRET) < 32:
            errors.append("SANDBOX_IDENTITY_SECRET must contain at least 32 characters for the conversation filesystem, even when execution is disabled")

        if cls.SANDBOX_ENABLED:
            if not cls.DATABASE_URL:
                errors.append("DATABASE_URL is required when SANDBOX_ENABLED is true")
            if cls.SANDBOX_CONCURRENCY < 1:
                errors.append("SANDBOX_CONCURRENCY must be at least 1")
            if cls.SANDBOX_EXECUTION_TIMEOUT_SECONDS <= 0:
                errors.append("SANDBOX_EXECUTION_TIMEOUT_SECONDS must be positive")
            if cls.SANDBOX_MAX_OUTPUT_BYTES <= 0:
                errors.append("SANDBOX_MAX_OUTPUT_BYTES must be positive")
            if cls.SANDBOX_WORKSPACE_LIMIT_BYTES <= 0:
                errors.append("SANDBOX_WORKSPACE_LIMIT_BYTES must be positive")
            if cls.SANDBOX_IDLE_TTL_SECONDS <= 0:
                errors.append("SANDBOX_IDLE_TTL_SECONDS must be positive")
            try:
                if float(cls.SANDBOX_CPU_LIMIT) <= 0:
                    raise ValueError
            except ValueError:
                errors.append("SANDBOX_CPU_LIMIT must be a positive number")
            if not cls.SANDBOX_MEMORY_LIMIT.strip():
                errors.append("SANDBOX_MEMORY_LIMIT must not be empty")

        if (
            not cls._development
            and cls.SANDBOX_STARTER_PREVIEW
            and not cls.SANDBOX_ENABLED
        ):
            errors.append(
                "SANDBOX_STARTER_PREVIEW cannot be enabled in production without SANDBOX_ENABLED"
            )

        if not cls._development:
            if not cls.SAML_IDP_METADATA_CERT_FILE:
                errors.append("SAML_IDP_METADATA_CERT_FILE is required in production")
            if not cls.SAML_IDP_METADATA_URL.lower().startswith("https://"):
                errors.append("SAML_IDP_METADATA_URL must use HTTPS in production")
            if not cls.JUENA_PUBLIC_URL:
                errors.append("JUENA_PUBLIC_URL is required in production")
            elif not cls.JUENA_PUBLIC_URL.lower().startswith("https://"):
                errors.append("JUENA_PUBLIC_URL must use HTTPS in production")
            if not cls.UI_PUBLIC_URL:
                errors.append("UI_PUBLIC_URL is required in production")
            elif not cls.UI_PUBLIC_URL.lower().startswith("https://"):
                errors.append("UI_PUBLIC_URL must use HTTPS in production")
            for setting_name in (
                "SAML_SP_ENTITY_ID",
                "SAML_SP_ACS_URL",
                "SAML_SP_SLS_URL",
            ):
                value = getattr(cls, setting_name)
                if not value:
                    errors.append(f"{setting_name} is required in production")
                elif (
                    not value.lower().startswith("https://")
                    or "localhost" in value.lower()
                ):
                    errors.append(
                        f"{setting_name} must use a public HTTPS URL in production"
                    )
            if not cls.SESSION_COOKIE_SECURE:
                errors.append("SESSION_COOKIE_SECURE must be true in production")

        if errors:
            raise ValueError(
                f"Missing required environment variables: {', '.join(errors)}"
            )

    @classmethod
    def setup_langsmith(cls):
        """Make LANGSMITH_TRACING the one switch that decides LangSmith tracing.

        The langsmith library reads `LANGSMITH_TRACING_V2` (then the legacy
        `LANGCHAIN_TRACING_V2`) before `LANGSMITH_TRACING`, so a stray `_V2`
        left in the environment would keep tracing on while startup printed
        "disabled". Writing `LANGSMITH_TRACING_V2` in both branches settles it.

        Returns:
            Whether LangSmith tracing is on.
        """
        if cls.LANGSMITH_TRACING and cls.LANGSMITH_API_KEY:
            os.environ["LANGSMITH_TRACING_V2"] = "true"
            if cls.LANGSMITH_ENDPOINT:
                os.environ["LANGSMITH_ENDPOINT"] = cls.LANGSMITH_ENDPOINT
            os.environ["LANGSMITH_API_KEY"] = cls.LANGSMITH_API_KEY
            if cls.LANGSMITH_PROJECT:
                os.environ["LANGSMITH_PROJECT"] = cls.LANGSMITH_PROJECT
            return True
        os.environ["LANGSMITH_TRACING_V2"] = "false"
        return False

    @classmethod
    def initialize(cls):
        """Initialize configuration; call once at startup.

        Returns:
            The ``Config`` class itself.

        Raises:
            ValueError: A required setting is missing or unsafe.
        """
        cls.validate_required()
        langsmith_enabled = cls.setup_langsmith()

        available_providers = cls.get_available_providers()
        available_list = [
            p for p, available in available_providers.items() if available
        ]

        print(f"✅ Configuration initialized")
        print(f"✅ Environment: {cls.ENVIRONMENT}")
        print(f"✅ Default Provider: {cls.DEFAULT_PROVIDER}")
        print(
            f"✅ Available Providers: {', '.join(available_list) if available_list else 'None'}"
        )
        print(f"✅ LangSmith: {'enabled' if langsmith_enabled else 'disabled'}")
        print(f"✅ Langfuse: {'enabled' if cls.LANGFUSE_TRACING else 'disabled'}")
        print("✅ Persistence: Postgres (required at service startup)")

        return cls


global_config = Config.initialize()


def _active_execution_workspaces() -> set[str]:
    if not Config.SANDBOX_ENABLED:
        return set()
    from juena_core.sandbox.opensandbox_run import active_workspaces
    return active_workspaces()


def _configure_core() -> None:
    """Hand the validated values to juena_core, once, at import time.

    Validation checks operator configuration. Personal model credentials are
    resolved only when a signed-in user makes a request.

    `Config` keeps its `os.getenv` calls and its `validate_required()`, which
    knows about SAML, production HTTPS and this deployment's sandbox. Core is
    handed a frozen settings object instead of reading the environment itself.
    """

    juena_core.configure(
        juena_core.CoreSettings(
            OPENAI_API_KEY=Config.OPENAI_API_KEY,
            BLABLADOR_API_KEY=Config.BLABLADOR_API_KEY,
            BLABLADOR_BASE_URL=Config.BLABLADOR_BASE_URL,
            MAX_TOKENS=Config.MAX_TOKENS,
            TIMEOUT_SECONDS=Config.TIMEOUT_SECONDS,
            MAX_RETRIES=Config.MAX_RETRIES,
            DEFAULT_PROVIDER=Config.DEFAULT_PROVIDER,
            DEFAULT_MODEL=Config.DEFAULT_MODEL,
            OPENAI_AVAILABLE_MODELS=Config.OPENAI_AVAILABLE_MODELS,
            BLABLADOR_AVAILABLE_MODELS=Config.BLABLADOR_AVAILABLE_MODELS,
            OPENAI_DEFAULT_MODEL=Config.OPENAI_DEFAULT_MODEL,
            BLABLADOR_DEFAULT_MODEL=Config.BLABLADOR_DEFAULT_MODEL,
            STREAM_TOOL_PAYLOADS=Config.STREAM_TOOL_PAYLOADS,
            DATABASE_URL=Config.DATABASE_URL,
            DATABASE_POOL_MAX_SIZE=Config.DATABASE_POOL_MAX_SIZE,
            SESSION_TTL_HOURS=Config.SESSION_TTL_HOURS,
            FALLBACK_PROVIDER=Config.FALLBACK_PROVIDER,
            # Core names this after what it times, not after where it runs:
            # a specialist's execution tool, whichever backend serves it.
            EXECUTE_TIMEOUT_SECONDS=Config.SANDBOX_EXECUTION_TIMEOUT_SECONDS,
            ARTIFACT_ROOT=Config.SANDBOX_ARTIFACT_ROOT,
            AUDIT_FILE=Config.SANDBOX_AUDIT_FILE,
            LOG_LEVEL=Config.LOG_LEVEL,
            # The API binds SERVER_HOST and Compose publishes 8080. Core uses
            # these to refuse a fixed, unauthenticated principal on a reachable
            # API; this application signs every user in through SAML instead.
            BIND_HOST=Config.SERVER_HOST,
            API_PUBLISHED=True,
        )
    )

    # Conversations retain their workspace even when analysis is disabled.
    # Enabling OpenSandbox also registers its admission and recovery table.
    configure_filesystem(ConversationFilesystem(
        WorkspaceStore(Config.SANDBOX_WORKSPACE_ROOT,
                       limit_bytes=Config.SANDBOX_WORKSPACE_LIMIT_BYTES,
                       idle_ttl_seconds=Config.SANDBOX_IDLE_TTL_SECONDS),
        identity_secret=Config.SANDBOX_IDENTITY_SECRET,
        active_workspaces=_active_execution_workspaces,
    ))
    configure_sandbox(
        SandboxRuntimeSettings(
            enabled=Config.SANDBOX_ENABLED,
            opensandbox=OpenSandboxSettings(
                domain=Config.OPENSANDBOX_DOMAIN, api_key=Config.OPENSANDBOX_API_KEY,
                image=Config.OPENSANDBOX_IMAGE, staging_root=Config.OPENSANDBOX_STAGING_ROOT,
                host_staging_root=Config.OPENSANDBOX_HOST_STAGING_ROOT, protocol=Config.OPENSANDBOX_PROTOCOL,
            ),
            identity_secret=Config.SANDBOX_IDENTITY_SECRET,
            workspace_root=Config.SANDBOX_WORKSPACE_ROOT,
            concurrency=Config.SANDBOX_CONCURRENCY,
            execution_timeout_seconds=Config.SANDBOX_EXECUTION_TIMEOUT_SECONDS,
            max_output_bytes=Config.SANDBOX_MAX_OUTPUT_BYTES,
            workspace_limit_bytes=Config.SANDBOX_WORKSPACE_LIMIT_BYTES,
            idle_ttl_seconds=Config.SANDBOX_IDLE_TTL_SECONDS,
            cpu_limit=Config.SANDBOX_CPU_LIMIT,
            memory_limit=Config.SANDBOX_MEMORY_LIMIT,
        )
    )


_configure_core()
