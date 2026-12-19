"""The React page: its settings, its files, and the way to both."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

import app.composer as composer
from juena.core.config import global_config
from juena.server import page
from juena.server.auth import endpoints as auth_endpoints
from juena.server.service import app as api
from juena.uploads import UPLOAD_POLICY
from juena_core.llms_providers import format_model_name, get_available_models, get_default_model

ROOT = Path(__file__).resolve().parents[1]


def _browser(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://juena.example")


@pytest.mark.asyncio
async def test_the_page_gets_the_settings_streamlit_uses_without_a_sign_in() -> None:
    async with _browser(api) as browser:
        response = await browser.get("/ui-config")

    assert response.status_code == 200
    config = response.json()
    assert config["development_sign_in"] is global_config.AUTH_DEV_BYPASS
    assert config["public_url"] == global_config.JUENA_PUBLIC_URL.rstrip("/")
    assert config["streamlit_url"] == global_config.UI_PUBLIC_URL
    assert {level["id"]: level["name"] for level in config["levels"]} == composer.THINKING_LEVELS
    assert config["default_level"] == composer.DEFAULT_LEVEL
    assert [(model["id"], model["name"]) for model in config["models"]] == [
        (model, format_model_name("blablador", model)) for model in get_available_models("blablador")
    ]
    assert config["default_model"] == get_default_model("blablador")
    uploads = config["uploads"]
    assert {*uploads["text_suffixes"], *uploads["binary_suffixes"]} == UPLOAD_POLICY.suffixes
    assert uploads["max_total_bytes"] == UPLOAD_POLICY.max_total_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox", [True, False])
async def test_a_suggestion_that_runs_code_needs_the_sandbox(monkeypatch, sandbox: bool) -> None:
    """Streamlit's preview shows it anyway and then refuses; the page leaves it out."""
    monkeypatch.setattr(global_config, "SANDBOX_STARTER_PREVIEW", True)
    monkeypatch.setattr(global_config, "SANDBOX_ENABLED", sandbox)

    labels = [starter["label"] for starter in (await page.ui_config())["starters"]]

    assert ("Plot with Python" in labels) is sandbox


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox", [True, False])
async def test_the_page_knows_whether_a_named_file_reaches_the_analysis(monkeypatch, sandbox: bool) -> None:
    monkeypatch.setattr(global_config, "SANDBOX_ENABLED", sandbox)

    assert (await page.ui_config())["analysis"] is sandbox


@pytest.fixture
def built_page(tmp_path: Path, monkeypatch):
    """An application serving a small stand-in for ``npm run build``'s output."""
    assets = tmp_path / "frontend/dist/assets"
    assets.mkdir(parents=True)
    (assets / "index-abc.js").write_text("start()")
    (assets.parent / "index.html").write_text("<title>JüNA</title>")
    monkeypatch.setenv("JUENA_APP_ROOT", str(tmp_path))
    app = FastAPI()
    app.include_router(importlib.reload(page).router)
    yield app
    monkeypatch.undo()
    importlib.reload(page)


@pytest.mark.asyncio
async def test_the_page_is_served_and_checked_for_updates_before_reuse(built_page: FastAPI) -> None:
    async with _browser(built_page) as browser:
        assert (await browser.get("/next")).headers["location"] == "https://juena.example/next/"
        start = await browser.get("/next/")
        script = await browser.get("/next/assets/index-abc.js")
        again = await browser.get("/next/", headers={"If-None-Match": start.headers["etag"]})
        gone = await browser.get("/next/assets/index-old.js")

    assert "JüNA" in start.text
    assert script.headers["content-type"].startswith("text/javascript")
    assert {start.headers["cache-control"], script.headers["cache-control"]} == {"no-cache"}
    assert again.status_code == 304
    assert gone.status_code == 404


@pytest.mark.parametrize("config", ["deploy/server/nginx.conf", "deploy/shared-proxy/nginx.with-juena.conf"])
def test_both_gateways_show_the_page_at_the_home_address(config: str) -> None:
    text = (ROOT / config).read_text()
    page = re.search(r"location ~ (\S+) \{\s+rewrite \^ /next\$uri break;\s+proxy_pass http://\$(?:juena_)?backend:8080;", text)
    streamlit = re.search(r"location \^~ /classic/ \{\s+rewrite (\S+) \$1 break;\s+proxy_pass http://\$(?:juena_)?backend:9501;", text)

    for path in ("/", "/assets/index-abc.js", "/logo.png"):
        assert re.search(page[1], path), path
    for path in ("/chats", "/static/index.js", "/_stcore/health", "/classic/", "/next/"):
        assert not re.search(page[1], path), path
    assert re.search(streamlit[1], "/classic/_stcore/stream")[1] == "/_stcore/stream"
    assert re.search(r"location ~ \^/next\(/\|\$\) \{\s+return 302 /\$is_args\$args;", text)


@pytest.mark.parametrize("address", ["http://localhost:9501", "http://localhost:8080/next/"])
def test_a_sign_in_may_return_to_either_page(monkeypatch, address: str) -> None:
    monkeypatch.setattr(global_config, "UI_PUBLIC_URL", "http://localhost:9501")
    monkeypatch.setattr(global_config, "JUENA_PUBLIC_URL", "http://localhost:8080")

    assert auth_endpoints._safe_return_url(address) == address
