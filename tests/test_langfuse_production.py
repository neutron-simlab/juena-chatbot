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
GATEWAYS = ["deploy/server/nginx.conf", "deploy/shared-proxy/nginx.with-juena.conf"]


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
        assert modifier.startswith(":?"), f"{name} must be required"
        required.add(name)
    written = set(re.findall(r'"(LANGFUSE_[A-Z0-9_]+)":', (PRODUCTION.parent / "setup.py").read_text()))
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

    assert web["AUTH_DISABLE_SIGNUP"] == "true"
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


def test_clickhouse_keeps_only_the_query_log_and_for_30_days() -> None:
    """Several log tables hold query or error text; Langfuse reads only the query log."""

    import xml.etree.ElementTree as ET

    mounts = {volume.split(":")[1]: volume.split(":")[0] for volume in _services()["clickhouse"]["volumes"]}
    assert mounts["/etc/clickhouse-server/config.d/juena-system-logs.xml"] == "./clickhouse/system-logs.xml"
    tables = ET.parse(ROOT / "deploy/langfuse/clickhouse/system-logs.xml").getroot()
    assert tables.find("query_log/ttl").text == "event_date + INTERVAL 30 DAY DELETE"
    removed = {table.tag for table in tables if table.get("remove") == "1" and len(table) == 0}
    # Every other log table ClickHouse 25.12's default config.xml defines, and latency_log.
    assert removed == {
        "query_thread_log", "query_views_log", "query_metric_log", "part_log", "trace_log",
        "text_log", "metric_log", "latency_log", "error_log", "crash_log", "asynchronous_metric_log",
        "asynchronous_insert_log", "background_schedule_pool_log", "processors_profile_log",
        "opentelemetry_span_log", "instrumentation_trace_log", "iceberg_metadata_log",
        "delta_lake_metadata_log", "backup_log", "s3queue_log", "blob_storage_log",
        "aggregated_zookeeper_log", "zookeeper_connection_log"}
    assert len(tables) == len(removed) + 1


def test_daily_pruning_drops_only_the_log_tables_that_are_switched_off() -> None:
    """Other tables can live in ClickHouse's system database too; those stay."""

    import re
    import xml.etree.ElementTree as ET

    prune = (ROOT / "deploy/langfuse/prune.mjs").read_text(encoding="utf-8")
    listed = set(re.findall(r'"([a-z0-9_]+)"', re.search(r"const RETIRED_LOGS = \[(.*?)\];", prune, re.S).group(1)))
    tables = ET.parse(ROOT / "deploy/langfuse/clickhouse/system-logs.xml").getroot()
    assert listed == {table.tag for table in tables if table.get("remove") == "1"}
    assert "query_log" not in listed, "Langfuse reads the active query log"


# --- port 8443 ----------------------------------------------------------------


def _server_blocks(config: str) -> list[str]:
    text = (ROOT / config).read_text()
    mode = "standalone" if config == "deploy/server/nginx.conf" else "shared"
    assert f"include /etc/nginx/juena-langfuse/{mode}-server*.conf;" in text
    text += (PRODUCTION.parent / "gateway" / f"{mode}-server.conf").read_text()
    return re.split(r"(?m)^server \{", text)[1:]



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
    shared = _compose(ROOT / "deploy/shared-proxy/compose.langfuse.yml")

    assert standalone["services"]["gateway"]["ports"] == ["${JUENA_HTTPS_BIND:-0.0.0.0}:${LANGFUSE_UI_PORT:-8443}:8443"]
    assert shared["services"]["edge"]["ports"] == ["${LANGFUSE_UI_PORT:-8443}:8443"]
    for overlay, service in ((standalone, "gateway"), (shared, "edge")):
        (network,) = [name for name in overlay["services"][service]["networks"]
                      if overlay["networks"].get(name, {}).get("external")]
        assert overlay["networks"][network]["name"] == "juena-tracing-prod"


def test_gateway_separates_password_session_and_chat_cookies(tmp_path):
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to exercise the gateway JavaScript")
    module = tmp_path / "cookies.mjs"
    shutil.copyfile(PRODUCTION.parent / "gateway/cookies.js", module)
    script = """
        const {default: cookies} = await import(process.argv[1]);
        const request = {rawHeadersIn: [
            ["Cookie", "juena_session=a; __Secure-next-auth.session-token.0=b="],
            ["cookie", "__Host-next-auth.csrf-token=c; __Host-juena_login=d; __Secure-next-auth.session-token.1=e"],
        ]};
        console.log(JSON.stringify([cookies.juena(request), cookies.langfuse(request)]));
    """
    output = subprocess.check_output([node, "--input-type=module", "-e", script, module.as_uri()], text=True)
    assert json.loads(output) == ["juena_session=a; __Host-juena_login=d",
                                  "__Secure-next-auth.session-token.0=b=; __Host-next-auth.csrf-token=c; __Secure-next-auth.session-token.1=e"]
    for config in GATEWAYS:
        blocks = _server_blocks(config)
        assert any("juena-cookie*.conf" in block and ":9501" in block for block in blocks)
        assert any("proxy_set_header Cookie $langfuse_cookies;" in block and "langfuse-web" in block for block in blocks)
    assert "proxy_set_header Cookie $juena_cookies;" in (PRODUCTION.parent / "gateway/juena-cookie.conf").read_text()


def test_shared_langfuse_listener_rejects_other_tls_names():
    blocks = _server_blocks("deploy/shared-proxy/nginx.with-juena.conf")
    [default] = [block for block in blocks if "listen 8443 ssl default_server;" in block]
    assert "listen [::]:8443 ssl default_server;" in default
    assert "ssl_reject_handshake on;" in default
