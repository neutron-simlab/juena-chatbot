"""The React page under ``/next/`` and the settings it reads from ``/ui-config``.

The page is a folder of finished files that ``npm run build`` writes to
``frontend/dist``. It runs in the browser, so it cannot import a setting from
Python the way the Streamlit page does; it asks ``/ui-config`` instead.
"""

from fastapi import APIRouter, Depends, Response

from juena_core.llms_providers import format_model_name, get_available_models, get_default_model
from juena_core.schema.upload_limits import CHAT_INPUT_MAX_CHARS

from juena.agents.levels import DEFAULT_LEVEL, SPECIALIST_LEVELS
from juena.core.config import global_config
from juena.core.paths import repo_root
from juena.starters import build_starter_prompts
from juena.uploads import UPLOAD_POLICY


def _ask_before_reusing(response: Response) -> None:
    """Let the browser keep a copy, but check with us before using it.

    Each build gives its files new names. A browser that reused an old
    ``index.html`` after an update would ask for files that are gone and show
    an empty page.
    """
    response.headers["Cache-Control"] = "no-cache"


router = APIRouter(tags=["page"], dependencies=[Depends(_ask_before_reusing)])

# A production start fails at once when the page was not built. In development
# the API also starts without it, and only /next/ answers with an error.
router.frontend(
    "/next",
    directory=repo_root() / "frontend" / "dist",
    check_dir=global_config.ENVIRONMENT == "production",
)


@router.get("/ui-config")
async def ui_config() -> dict:
    """Return the settings the page needs to draw itself.

    It answers before sign-in, so nothing private may be added here.

    Returns:
        How and at which address to sign in, the address of the Streamlit page, the models and
        thinking levels with their defaults, the suggestions for an empty chat,
        the upload limits, and whether code runs in a sandbox.
    """
    models = get_available_models("blablador")
    default_model = get_default_model("blablador")
    return {
        "development_sign_in": global_config.AUTH_DEV_BYPASS,
        "public_url": global_config.JUENA_PUBLIC_URL.rstrip("/"),
        "streamlit_url": global_config.UI_PUBLIC_URL,
        "models": [{"id": model, "name": format_model_name("blablador", model)} for model in models],
        "default_model": default_model if default_model in models else models[0],
        "levels": [{"id": level_id, "name": level.label} for level_id, level in SPECIALIST_LEVELS.items()],
        "default_level": DEFAULT_LEVEL,
        # Only suggestions that work here: one that runs code needs the sandbox.
        "starters": [
            {"label": starter.label, "prompt": starter.prompt}
            for starter in build_starter_prompts()
            if global_config.SANDBOX_ENABLED or not starter.requires_sandbox
        ],
        "max_message_chars": CHAT_INPUT_MAX_CHARS,
        "analysis": global_config.SANDBOX_ENABLED,
        "uploads": {
            "text_suffixes": sorted(UPLOAD_POLICY.text_suffixes),
            "binary_suffixes": sorted(UPLOAD_POLICY.binary_suffixes),
            "max_files": UPLOAD_POLICY.max_files,
            "max_text_bytes": UPLOAD_POLICY.max_text_bytes,
            "max_binary_bytes": UPLOAD_POLICY.max_binary_bytes,
            "max_total_bytes": UPLOAD_POLICY.max_total_bytes,
        },
    }
