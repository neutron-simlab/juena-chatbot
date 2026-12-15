"""Production Langfuse's retention, run against a real disposable stack.

Opt-in. Start `deploy/langfuse/production.compose.yml` as the Compose project
`juena-langfuse-prod` with a throwaway env file and the web port published, then:

    JUENA_LANGFUSE_PRUNE_ENV=/path/to/throwaway/langfuse.env
    JUENA_LANGFUSE_PRUNE_URL=http://127.0.0.1:<port>

It seeds traces that started 40 and 400 days ago (an old partition that gets no
new writes), one spanning the cutoff and a recent one; old and recent scores on a
chat only, an old score on an old trace and one on no existing trace; old and recent index and
accounting rows. It then runs the daily `prune.mjs` twice and checks what is
left, in the API and physically in ClickHouse.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = os.getenv("JUENA_LANGFUSE_PRUNE_ENV")
URL = os.getenv("JUENA_LANGFUSE_PRUNE_URL")
pytestmark = pytest.mark.skipif(
    not (ENV_FILE and URL), reason="set JUENA_LANGFUSE_PRUNE_ENV and _URL to a disposable production stack"
)
COMPOSE = ["docker", "compose", "-p", "juena-langfuse-prod"]


def _api() -> httpx.Client:
    env = dict(line.split("=", 1) for line in Path(ENV_FILE).read_text().splitlines() if "=" in line)
    return httpx.Client(base_url=f"{URL}/api/public", timeout=30,
                        auth=(env["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"], env["LANGFUSE_INIT_PROJECT_SECRET_KEY"]))


def _sql(query: str) -> str:
    return subprocess.run([*COMPOSE, "exec", "-T", "clickhouse", "clickhouse-client", "-q", query],
                          capture_output=True, text=True, check=True).stdout.strip()


def _prune(*, dry_run: bool) -> dict[str, str]:
    result = subprocess.run(
        [*COMPOSE, "exec", "-T", "-e", "PRUNE_DAYS=30", "-e", f"PRUNE_DRY_RUN={str(dry_run).lower()}",
         "langfuse-web", "node", "--input-type=module", "-"],
        input=(ROOT / "deploy/langfuse/prune.mjs").read_text(), capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return dict(pair.split("=", 1) for pair in result.stdout.split()[1:])


def _until(condition, seconds: int = 180) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(3)


def _ago(days: float) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)


def _span(trace_id: str, text: str, days: float, parent: dict | None = None) -> dict:
    start = int(_ago(days).timestamp() * 1e9)
    span = {"traceId": trace_id, "spanId": secrets.token_hex(8), "name": "run", "kind": 1,
            "startTimeUnixNano": str(start), "endTimeUnixNano": str(start + 10**9),
            "attributes": [{"key": "langfuse.observation.input", "value": {"stringValue": text}}]}
    if parent:
        span["parentSpanId"] = parent["spanId"]
    return span


def _stored(column: str, ids: list[str]) -> int:
    """Rows physically in any Langfuse table, deleted-but-masked rows included."""

    tables = _sql(f"SELECT table FROM system.columns WHERE database = currentDatabase() AND name = '{column}'"
                  " AND table IN (SELECT name FROM system.tables WHERE database = currentDatabase()"
                  " AND engine LIKE '%MergeTree')").split()
    wanted = ", ".join(f"'{value}'" for value in ids)
    return sum(int(_sql(f"SELECT count() FROM `{table}` WHERE {column} IN ({wanted})"
                        " SETTINGS apply_deleted_mask = 0")) for table in tables)


def test_prune_removes_old_data_from_the_api_and_from_disk() -> None:
    api = _api()
    traces = {name: secrets.token_hex(16) for name in ("old", "ancient", "spanning", "recent")}
    root = _span(traces["spanning"], "spanning question", 31)
    spans = [_span(traces["old"], "old question", 40), _span(traces["ancient"], "ancient question", 400),
             root, _span(traces["spanning"], "spanning answer", 1, root), _span(traces["recent"], "recent question", 1)]
    response = api.post("/otel/v1/traces", headers={"x-langfuse-ingestion-version": "4"}, json={"resourceSpans": [
        {"resource": {"attributes": []}, "scopeSpans": [{"scope": {"name": "langfuse-sdk"}, "spans": spans}]}]})
    assert response.status_code == 200, response.text

    scores = {"old_chat": (40, {"sessionId": "chat-old"}), "orphan": (40, {"traceId": secrets.token_hex(16)}),
              "old_on_trace": (40, {"traceId": traces["old"]}), "recent_chat": (1, {"sessionId": "chat-recent"})}
    score_ids = {name: str(uuid.uuid4()) for name in scores}
    for name, (days, subject) in scores.items():
        response = api.post("/scores", json={"id": score_ids[name], "name": "outcome", "dataType": "CATEGORICAL",
                                             "value": "cancelled", "timestamp": _ago(days).isoformat(), **subject})
        assert response.status_code == 200, response.text

    marker = uuid.uuid4().hex
    for days, label in ((40, "old"), (1, "recent")):
        moment = _ago(days).strftime("%Y-%m-%d %H:%M:%S")
        _sql("INSERT INTO blob_storage_file_log (id, project_id, entity_type, entity_id, event_id, bucket_name,"
             " bucket_path, created_at, updated_at, event_ts, is_deleted) VALUES"
             f" ('{label}-{marker}', 'p', 'score', 'e', 'v', 'b', 'path', '{moment}', '{moment}', '{moment}', 0)")
        _sql("INSERT INTO billable_events (ingested_at, project_id, event_type, event_id, event_time, event_bytes,"
             f" environment) VALUES ('{moment}', 'p', 'score', '{label}-{marker}', '{moment}', 1, 'default')")

    def seeded() -> bool:
        listed = {item["traceId"] for item in api.get("/v2/observations", params={
            "fromStartTime": _ago(500).isoformat(), "fields": "core", "limit": 1000}).json()["data"]}
        found = {item["id"] for item in api.get("/v3/scores", params={"limit": 100}).json()["data"]}
        return set(traces.values()) <= listed and set(score_ids.values()) <= found
    _until(seeded, 60)

    due = _prune(dry_run=True)
    # At least ours; an interrupted earlier run may have left more. The score on
    # an old trace is not counted: it goes with its trace.
    assert int(due["traces"]) >= 3 and int(due["scores"]) >= 2, due
    _prune(dry_run=False)
    def nothing_due() -> bool:
        left = _prune(dry_run=True)
        return left["traces"] == left["scores"] == "0"
    _until(nothing_due, 600)  # Langfuse deletes single scores about 2 minutes apart.
    # Gone from the API, but Langfuse only masked the rows: the text is still on
    # disk, and in a partition that gets no new writes no merge removes it.
    old = [traces["old"], traces["ancient"], traces["spanning"]]
    assert _stored("trace_id", [traces["ancient"]]) > 0

    # The next daily run rewrites the masked parts.
    assert int(_prune(dry_run=False)["masked_tables"]) > 0
    _until(lambda: _sql("SELECT count() FROM system.mutations WHERE database = currentDatabase() AND NOT is_done") == "0")
    assert _stored("trace_id", old) == 0
    assert _stored("id", [score_ids["old_chat"], score_ids["orphan"], score_ids["old_on_trace"]]) == 0
    assert _stored("trace_id", [traces["recent"]]) > 0
    assert _stored("id", [score_ids["recent_chat"]]) == 1
    assert _sql(f"SELECT groupArray(id) FROM blob_storage_file_log WHERE id LIKE '%-{marker}'") == f"['recent-{marker}']"
    assert _sql(f"SELECT groupArray(event_id) FROM billable_events WHERE event_id LIKE '%-{marker}'") == f"['recent-{marker}']"
    # Only the query log, which Langfuse reads and which expires itself.
    logs = _sql("SELECT name, engine_full LIKE '%TTL event_date + toIntervalDay(30)%' FROM system.tables"
                " WHERE database = 'system' AND engine LIKE '%MergeTree' FORMAT TSV").splitlines()
    assert logs in ([], ["query_log\t1"]), logs
