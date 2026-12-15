"""Production Langfuse's retention, run against its own disposable stack.

Opt-in, needs Docker and takes several minutes: JUENA_LANGFUSE_RETENTION_STACK=1.

The test starts `deploy/langfuse/production.compose.yml` under its own Compose
project, with its own volumes, network, secrets and a random loopback port. It
refuses to start if any of those names is production's, and removes all of
them afterwards. It seeds old and recent traces, scores, index and accounting
rows and ClickHouse tables, runs the daily `prune.mjs` and checks the API, the
rows on disk and the original ClickHouse files.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
LANGFUSE = ROOT / "deploy/langfuse"
PRODUCTION = ("juena-langfuse-prod", "juena-tracing-prod")
stack_only = pytest.mark.skipif(os.getenv("JUENA_LANGFUSE_RETENTION_STACK") != "1",
                                reason="set JUENA_LANGFUSE_RETENTION_STACK=1 (Docker, several minutes)")


def refuse_production(config: dict) -> None:
    """Stop before the first write if the stack would use any production resource."""

    names = [config.get("name", ""),
             *(volume.get("name", "") for volume in config.get("volumes", {}).values()),
             *(network.get("name", "") for network in config.get("networks", {}).values())]
    found = [name for name in names if name.startswith(PRODUCTION)]
    if found:
        raise RuntimeError(f"refusing to use production resources: {found}")


def _run(command: list[str], stdin: str | None = None) -> str:
    result = subprocess.run(command, input=stdin, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@dataclass
class Stack:
    compose: list[str]
    api: httpx.Client

    def sql(self, query: str) -> str:
        return _run([*self.compose, "exec", "-T", "clickhouse", "clickhouse-client", "-q", query]).strip()

    def prune(self, *, days: int = 30, dry_run: bool = False) -> tuple[dict[str, str], str]:
        output = _run([*self.compose, "exec", "-T", "-e", f"PRUNE_DAYS={days}", "-e", f"PRUNE_DRY_RUN={str(dry_run).lower()}",
                       "langfuse-web", "node", "--input-type=module", "-"], (LANGFUSE / "prune.mjs").read_text())
        (summary,) = [line for line in output.splitlines() if line.startswith("prune.")]
        return dict(pair.split("=", 1) for pair in summary.split()[1:]), output


@contextlib.contextmanager
def disposable_stack(project: str, workdir: Path) -> Iterator[Stack]:
    """The production Compose file under `project`'s own names; removed afterwards."""

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    keys = {"public": f"pk-lf-{uuid.uuid4()}", "secret": f"sk-lf-{uuid.uuid4()}"}
    env_file = workdir / "langfuse.env"
    env_file.write_text("".join(f"{name}={value}\n" for name, value in {
        "LANGFUSE_NEXTAUTH_URL": f"https://localhost:{port}", "LANGFUSE_NEXTAUTH_SECRET": secrets.token_urlsafe(32),
        "LANGFUSE_SALT": secrets.token_urlsafe(32), "LANGFUSE_ENCRYPTION_KEY": secrets.token_hex(32),
        **{f"LANGFUSE_{store}_PASSWORD": secrets.token_hex(24) for store in ("POSTGRES", "CLICKHOUSE", "REDIS", "MINIO")},
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": keys["public"], "LANGFUSE_INIT_PROJECT_SECRET_KEY": keys["secret"],
        "LANGFUSE_INIT_USER_EMAIL": "retention-test@example.org", "LANGFUSE_INIT_USER_PASSWORD": secrets.token_urlsafe(18),
    }.items()))
    env_file.chmod(0o600)
    production = yaml.safe_load((LANGFUSE / "production.compose.yml").read_text())
    json_logs = {"logging": {"driver": "json-file"}}  # Docker Desktop has no journald.
    override = workdir / "override.yml"
    override.write_text(yaml.safe_dump({
        "services": {name: {**json_logs, **({"ports": [f"127.0.0.1:{port}:3000"]} if name == "langfuse-web" else {})}
                     for name in production["services"]},
        "volumes": {key: {"name": f"{project}-{key}"} for key in production["volumes"]},
        "networks": {"tracing": {"name": f"{project}-tracing"}},
    }))
    compose = ["docker", "compose", "-p", project, "-f", str(LANGFUSE / "production.compose.yml"),
               "-f", str(override), "--env-file", str(env_file)]
    config = json.loads(_run([*compose, "config", "--format", "json"]))
    refuse_production(config)

    network = config["networks"]["tracing"]["name"]
    _run(["docker", "network", "create", network])
    try:
        _run([*compose, "up", "-d", "--wait", "--wait-timeout", "600"])
        yield Stack(compose, httpx.Client(base_url=f"http://127.0.0.1:{port}/api/public", timeout=30,
                                          auth=(keys["public"], keys["secret"])))
    finally:
        subprocess.run([*compose, "down", "-v"], capture_output=True, check=False)
        subprocess.run(["docker", "network", "rm", network], capture_output=True, check=False)


def test_the_stack_refuses_production_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ours = {"name": "juena-retention-1", "volumes": {"clickhouse-data": {"name": "juena-retention-1-clickhouse-data"}},
            "networks": {"tracing": {"name": "juena-retention-1-tracing"}}}
    refuse_production(ours)
    with pytest.raises(RuntimeError, match="production"):
        refuse_production(yaml.safe_load((LANGFUSE / "production.compose.yml").read_text()))

    # A stack whose configuration names a production volume stops after
    # reading it: no network, no `up`, so nothing is ever written.
    commands: list[list[str]] = []

    def fake_run(command: list[str], stdin: str | None = None) -> str:
        commands.append(command)
        return json.dumps({**ours, "volumes": {"clickhouse-data": {"name": "juena-langfuse-prod-clickhouse"}}})
    monkeypatch.setattr(sys.modules[__name__], "_run", fake_run)
    with pytest.raises(RuntimeError, match="production"), disposable_stack("juena-retention-1", tmp_path):
        pass
    assert [command[-3:] for command in commands] == [["config", "--format", "json"]]


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    with disposable_stack(f"juena-retention-test-{uuid.uuid4().hex[:8]}", tmp_path_factory.mktemp("stack")) as running:
        yield running


def _until(condition, seconds: int) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(3)


def _ago(days: float) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)


def _seed_traces(stack: Stack, spans: list[dict]) -> None:
    response = stack.api.post("/otel/v1/traces", headers={"x-langfuse-ingestion-version": "4"}, json={"resourceSpans": [
        {"resource": {"attributes": []}, "scopeSpans": [{"scope": {"name": "langfuse-sdk"}, "spans": spans}]}]})
    assert response.status_code == 200, response.text


def _span(trace_id: str, text: str, days: float, parent: dict | None = None) -> dict:
    start = int(_ago(days).timestamp() * 1e9)
    span = {"traceId": trace_id, "spanId": secrets.token_hex(8), "name": "run", "kind": 1,
            "startTimeUnixNano": str(start), "endTimeUnixNano": str(start + 10**9),
            "attributes": [{"key": "langfuse.observation.input", "value": {"stringValue": text}}]}
    if parent:
        span["parentSpanId"] = parent["spanId"]
    return span


def _listed(stack: Stack) -> set[str]:
    return {item["traceId"] for item in stack.api.get("/v2/observations", params={
        "fromStartTime": _ago(500).isoformat(), "fields": "core", "limit": 1000}).json()["data"]}


def _trace_tables(stack: Stack) -> list[str]:
    return stack.sql("SELECT table FROM system.columns WHERE database = currentDatabase() AND name = 'trace_id'"
                     " AND table IN (SELECT name FROM system.tables WHERE database = currentDatabase()"
                     " AND engine LIKE '%MergeTree')").split()


def _nothing_due(stack: Stack) -> bool:
    left, _ = stack.prune(dry_run=True)
    return left["traces"] == left["scores"] == "0"


def _stored(stack: Stack, column: str, ids: list[str], tables: list[str]) -> int:
    """Rows in active parts, deleted-but-masked rows included."""

    wanted = ", ".join(f"'{value}'" for value in ids)
    return sum(int(stack.sql(f"SELECT count() FROM `{table}` WHERE {column} IN ({wanted})"
                             " SETTINGS apply_deleted_mask = 0")) for table in tables)


@stack_only
def test_prune_removes_old_data_from_the_api_and_then_from_disk(stack: Stack) -> None:
    traces = {name: secrets.token_hex(16) for name in ("old", "ancient", "spanning", "recent")}
    root = _span(traces["spanning"], "spanning question", 31)
    _seed_traces(stack, [_span(traces["old"], "old question", 40), _span(traces["ancient"], "ancient question", 400),
                         root, _span(traces["spanning"], "spanning answer", 1, root),
                         _span(traces["recent"], "recent question", 1)])
    scores = {"old_chat": (40, {"sessionId": "chat-old"}), "orphan": (40, {"traceId": secrets.token_hex(16)}),
              "old_on_trace": (40, {"traceId": traces["old"]}), "recent_chat": (1, {"sessionId": "chat-recent"})}
    score_ids = {name: str(uuid.uuid4()) for name in scores}
    for name, (days, subject) in scores.items():
        response = stack.api.post("/scores", json={"id": score_ids[name], "name": "outcome", "dataType": "CATEGORICAL",
                                                   "value": "cancelled", "timestamp": _ago(days).isoformat(), **subject})
        assert response.status_code == 200, response.text
    for days, label in ((40, "old"), (1, "recent")):
        moment = _ago(days).strftime("%Y-%m-%d %H:%M:%S")
        stack.sql("INSERT INTO blob_storage_file_log (id, project_id, entity_type, entity_id, event_id, bucket_name,"
                  " bucket_path, created_at, updated_at, event_ts, is_deleted) VALUES"
                  f" ('{label}', 'p', 'score', 'e', 'v', 'b', 'path', '{moment}', '{moment}', '{moment}', 0)")
        stack.sql("INSERT INTO billable_events (ingested_at, project_id, event_type, event_id, event_time, event_bytes,"
                  f" environment) VALUES ('{moment}', 'p', 'score', '{label}', '{moment}', 1, 'default')")
    # A log table an earlier configuration left, an unrelated table, and the
    # active query log, which Langfuse reads.
    stack.sql("CREATE TABLE system.trace_log_7 (x UInt8) ENGINE = MergeTree ORDER BY x")
    stack.sql("CREATE TABLE system.juena_unrelated (x UInt8) ENGINE = MergeTree ORDER BY x")
    stack.sql("SYSTEM FLUSH LOGS")

    def seeded() -> bool:
        found = {item["id"] for item in stack.api.get("/v3/scores", params={"limit": 100}).json()["data"]}
        return set(traces.values()) <= _listed(stack) and set(score_ids.values()) <= found
    _until(seeded, 60)

    old = [traces["old"], traces["ancient"], traces["spanning"]]
    tables = _trace_tables(stack)
    wanted = ", ".join(f"'{value}'" for value in old)
    # The ClickHouse directories that hold the old prompts now.
    originals = sorted({path for table in tables for path in stack.sql(
        f"SELECT path FROM system.parts WHERE database = currentDatabase() AND table = '{table}' AND active"
        f" AND name IN (SELECT DISTINCT _part FROM `{table}` WHERE trace_id IN ({wanted}))").split()})
    assert originals

    due, _ = stack.prune(dry_run=True)
    assert (due["traces"], due["scores"], due["log_tables"]) == ("3", "2", "1"), due
    _, output = stack.prune()
    # Requests, not results. All of it is older than the previous day's cutoff
    # too, as a backlog would be, so this first run also warns.
    assert "WARNING prune.overdue traces=3 scores=2 " in output, output
    assert "prune.submitted traces=3 scores=2 " in output, output
    _until(lambda: _nothing_due(stack), 600)  # Langfuse deletes single scores about 2 minutes apart.
    # Gone from the API, but Langfuse only masked the rows: the text is still on
    # disk, and in a partition that gets no new writes no merge removes it.
    assert _stored(stack, "trace_id", [traces["ancient"]], tables) > 0

    # The next daily run rewrites the masked parts.
    assert int(stack.prune()[0]["masked_tables"]) > 0
    _until(lambda: stack.sql("SELECT count() FROM system.mutations WHERE database = currentDatabase()"
                             " AND NOT is_done") == "0", 300)
    assert _stored(stack, "trace_id", old, tables) == 0
    assert _stored(stack, "id", [score_ids[name] for name in ("old_chat", "orphan", "old_on_trace")], ["scores"]) == 0
    assert _stored(stack, "id", [score_ids["recent_chat"]], ["scores"]) == 1
    assert stack.sql("SELECT groupArray(id) FROM blob_storage_file_log WHERE id IN ('old', 'recent')") == "['recent']"
    assert stack.sql("SELECT groupArray(event_id) FROM billable_events WHERE event_id IN ('old', 'recent')") == "['recent']"
    logs = stack.sql("SELECT name, engine_full LIKE '%TTL event_date + toIntervalDay(30)%' FROM system.tables"
                     " WHERE database = 'system' AND engine LIKE '%MergeTree' ORDER BY name FORMAT TSV").splitlines()
    assert logs == ["juena_unrelated\t0", "query_log\t1"], logs

    # ClickHouse deletes the replaced directories after `old_parts_lifetime` (8 minutes).
    def originals_gone() -> bool:
        return not _run([*stack.compose, "exec", "-T", "clickhouse", "sh", "-c",
                         'for p; do [ -e "$p" ] && echo "$p"; done; true', "sh", *originals]).strip()
    _until(originals_gone, 900)
    assert traces["recent"] in _listed(stack)


@stack_only
def test_deletion_that_falls_behind_is_reported(stack: Stack) -> None:
    stack.prune()
    _until(lambda: _nothing_due(stack), 600)  # Whatever an earlier test left.
    trace = secrets.token_hex(16)
    _seed_traces(stack, [_span(trace, "late question", 30.5)])
    _until(lambda: trace in _listed(stack), 60)

    _run([*stack.compose, "stop", "langfuse-worker"])
    try:
        submitted, output = stack.prune()
        assert submitted["traces"] == "1" and "prune.overdue" not in output, output
        # A day later, the next run finds it still readable.
        _, output = stack.prune(days=29, dry_run=True)
        assert "WARNING prune.overdue traces=1 scores=0" in output, output
    finally:
        _run([*stack.compose, "up", "-d", "--wait", "langfuse-worker"])
    _until(lambda: "prune.overdue" not in stack.prune(days=29, dry_run=True)[1], 300)
