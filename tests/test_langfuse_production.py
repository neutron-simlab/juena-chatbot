"""Production Langfuse: its own Compose project, served on port 8443.

The launcher commands are tested in test_launcher_contracts.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "deploy/langfuse/production.compose.yml"
DEVELOPMENT = ROOT / "deploy/langfuse/docker-compose.yml"
GATEWAYS = ["deploy/nginx.conf", "deploy/shared-proxy/nginx.with-juena.conf"]


def _compose(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _services() -> dict:
    return _compose(PRODUCTION)["services"]


def test_production_shares_no_project_volume_or_network_with_development() -> None:
    """So no development command (`juena langfuse-reset`) can reach production."""

    production, development = _compose(PRODUCTION), _compose(DEVELOPMENT)

    assert production["name"] == "juena-langfuse-prod" != development["name"]
    volumes = {volume["name"] for volume in production["volumes"].values()}
    assert volumes and all(name.startswith("juena-langfuse-prod-") for name in volumes)
    assert not volumes & {volume["name"] for volume in development["volumes"].values()}
    assert production["networks"] == {"tracing": {"external": True, "name": "juena-tracing-prod"}}
    assert development["networks"]["tracing"]["name"] != "juena-tracing-prod"


def test_no_production_service_publishes_a_port() -> None:
    for name, service in _services().items():
        assert "ports" not in service, name


def test_every_secret_is_required_and_setup_writes_each_one() -> None:
    text = PRODUCTION.read_text(encoding="utf-8")
    references = re.findall(r"\$\{([A-Z0-9_]+)(:[?-][^}]*)?\}", text)
    assert references

    required = set()
    for name, modifier in references:
        if name == "LANGFUSE_AUTH_DISABLE_SIGNUP":
            assert modifier == ":-true", "sign-up must default to off"
        else:
            assert modifier.startswith(":?"), f"{name} must be required"
            required.add(name)
    written = set(re.findall(r"(?m)^(LANGFUSE_[A-Z0-9_]+)=", (ROOT / "juena").read_text(encoding="utf-8")))
    assert required <= written, required - written


def test_images_are_pinned_and_web_and_worker_name_one_release() -> None:
    services = _services()
    version = services["langfuse-web"]["image"].removeprefix("langfuse/langfuse:")

    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert services["langfuse-worker"]["image"] == f"langfuse/langfuse-worker:{version}"
    for name, service in services.items():
        assert "build" not in service, name
        assert "@sha256:" in service["image"] or re.search(r":\d+(\.\d+)+$", service["image"]), name


def test_sign_up_and_telemetry_are_off() -> None:
    web = _services()["langfuse-web"]["environment"]

    assert web["AUTH_DISABLE_SIGNUP"] == "${LANGFUSE_AUTH_DISABLE_SIGNUP:-true}"
    assert web["LANGFUSE_DISABLE_SIGNUP_ONBOARDING"] == "true"
    for name in ("langfuse-web", "langfuse-worker"):
        assert _services()[name]["environment"]["TELEMETRY_ENABLED"] == "false", name


def test_every_container_is_limited_and_writes_to_the_journal() -> None:
    for name, service in _services().items():
        assert re.fullmatch(r"\d+[mg]", str(service["mem_limit"])), name
        assert service["logging"] == {
            "driver": "journald",
            "options": {"tag": f"juena-{name if name.startswith('langfuse-') else 'langfuse-' + name}"},
        }, name


def test_clickhouse_logs_to_the_console_only() -> None:
    """Its own log files would sit in a volume that nothing prunes."""

    clickhouse = _services()["clickhouse"]
    mounts = [volume.split(":")[1] for volume in clickhouse["volumes"]]
    assert "/var/log/clickhouse-server" not in mounts

    logging = (ROOT / "deploy/langfuse/clickhouse/logging.xml").read_text(encoding="utf-8")
    assert "<console>1</console>" in logging
    assert '<log remove="remove"/>' in logging and '<errorlog remove="remove"/>' in logging


# --- port 8443 ----------------------------------------------------------------


def _server_blocks(config: str) -> list[str]:
    return re.split(r"(?m)^server \{", (ROOT / config).read_text(encoding="utf-8"))[1:]


@pytest.mark.parametrize("config", GATEWAYS)
def test_only_port_8443_reaches_langfuse_and_over_https(config: str) -> None:
    reaching = [block for block in _server_blocks(config) if "langfuse-web" in block]

    assert len(reaching) == 1, "one server, and neither JüNA's nor eLabFTW's, proxies to Langfuse"
    block = reaching[0]
    assert re.findall(r"(?m)^\s*listen (\S+)", block) in (["8443"], ["8443", "[::]:8443"])
    assert re.search(r"(?m)^\s*listen \S+ ssl;", block)
    assert re.search(r"(?m)^\s*proxy_pass http://\$langfuse:3000;", block)
    assert re.search(r"(?m)^\s*proxy_set_header X-Forwarded-For \$remote_addr;", block)
    # Logged like JüNA: no query string, referrer or agent; no request errors.
    assert re.search(r"(?m)^\s*access_log \S+ juena_access;", block)
    assert re.search(r"(?m)^\s*error_log /dev/null;", block)


@pytest.mark.parametrize("config", GATEWAYS)
def test_port_8443_uses_juenas_certificate_exactly_as_juena_does(config: str) -> None:
    """A key JüNA reads with a password would stop the whole gateway here without it."""

    blocks = _server_blocks(config)
    (juena,) = [block for block in blocks if ":9501" in block]
    (langfuse,) = [block for block in blocks if "langfuse-web" in block]
    tls = r"(?m)^\s*#?\s*(ssl_certificate|ssl_certificate_key|ssl_password_file) .*$"
    assert [m.group(0).strip() for m in re.finditer(tls, langfuse)] == \
        [m.group(0).strip() for m in re.finditer(tls, juena)]


def test_both_gateways_publish_port_8443_on_the_tracing_network() -> None:
    standalone = _compose(ROOT / "deploy/langfuse/gateway.compose.yml")
    shared = _compose(ROOT / "deploy/shared-proxy/compose.juena.yml")

    assert standalone["services"]["gateway"]["ports"] == ["${JUENA_HTTPS_BIND:-0.0.0.0}:8443:8443"]
    assert shared["services"]["edge"]["ports"] == ["8443:8443"]
    for overlay, service in ((standalone, "gateway"), (shared, "edge")):
        (network,) = [name for name in overlay["services"][service]["networks"]
                      if overlay["networks"].get(name, {}).get("external")]
        assert overlay["networks"][network]["name"] == "juena-tracing-prod"
