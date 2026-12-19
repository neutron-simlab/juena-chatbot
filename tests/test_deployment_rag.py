"""Bundled ingestion and database initialization contracts."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
import pytest

from juena.deployment import rag_ingest
from juena.deployment.rag_init import initialize
from juena.deployment.rag_migrate import migrate


def test_ingest_forwards_options_and_reports_partial_failure(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(rag_ingest, "load_repositories", lambda _: {"first": None, "second": None})

    def ingest(repo_id, **options):
        calls.append((repo_id, options))
        return int(repo_id == "first")

    monkeypatch.setattr(rag_ingest, "ingest_repository", ingest)
    assert rag_ingest.main(["--limit", "2", "--dry-run", "--cache-dir", str(tmp_path)]) == 1
    assert [call[0] for call in calls] == ["first", "second"]
    assert calls[0][1]["limit"] == 2 and calls[0][1]["dry_run"] is True
    assert calls[0][1]["cache_dir"] == tmp_path
    with pytest.raises(SystemExit) as exc:
        rag_ingest.main(["unknown"])
    assert exc.value.code == 2
    assert len(calls) == 2


@pytest.fixture
def corpus_dsn():
    dsn = os.getenv("JUENA_TEST_RAG_DSN")
    if not dsn:
        pytest.skip("JUENA_TEST_RAG_DSN required for disposable pgvector databases")
    name = "juena_deploy_test_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield make_conninfo(dsn, dbname=name, options="-c search_path=public")
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def test_initialization_preserves_populated_corpus_and_rejects_wrong_width(corpus_dsn):
    with psycopg.connect(corpus_dsn) as connection:
        initialize(connection, 8)
        connection.execute("INSERT INTO sources (source_id, category) VALUES ('test', 'code')")
        connection.execute("""
            INSERT INTO chunks (chunk_id, source_id, source_revision, chunk_index,
              category, text, content_hash, embedding, embedding_model, schema_version)
            VALUES ('chunk', 'test', 'revision', 0, 'code', 'preserve me', 'hash',
              '[1,1,1,1,1,1,1,1]', 'test-model', 1)
        """)
        connection.commit()
        initialize(connection, 8)
        with pytest.raises(RuntimeError, match="embedding width"):
            initialize(connection, 16)
        assert connection.execute("SELECT text FROM chunks").fetchall() == [("preserve me",)]


def test_definition_migration_is_explicit_and_checks_indexes(corpus_dsn):
    from juena_rag.store import schema

    with psycopg.connect(corpus_dsn) as connection:
        initialize(connection, 8)
        connection.execute("DROP TABLE definitions")
        connection.commit()
        with pytest.raises(RuntimeError, match="rag-migrate-definitions"):
            initialize(connection, 8)
        schema.migrate_definitions(connection)
        initialize(connection, 8)
        connection.execute("DROP INDEX definitions_name_idx")
        with pytest.raises(RuntimeError, match="definitions_name_idx"):
            initialize(connection, 8)


def test_migration_retries_from_the_indexed_commit_and_preserves_chunks(corpus_dsn, tmp_repo):
    revision = subprocess.check_output(
        ["git", "-C", str(tmp_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    (tmp_repo / "src/main.py").write_text("def unindexed(): pass\n")
    with psycopg.connect(corpus_dsn, autocommit=True) as connection:
        initialize(connection, 8)
        connection.execute("DROP TABLE definitions")
        connection.execute(
            "INSERT INTO sources (source_id, category, active_revision) VALUES "
            "('origin', 'code', %s), ('unavailable', 'code', %s)", (revision, revision)
        )
        connection.execute("""
            INSERT INTO chunks (chunk_id, source_id, source_revision, chunk_index, category,
              source_uri, language, text, content_hash, embedding, embedding_model, schema_version)
            VALUES ('chunk', 'origin', %s, 0, 'code', 'src/main.py', 'python', 'unchanged',
                    'hash', '[1,1,1,1,1,1,1,1]', 'test-model', 1)
        """, (revision,))
        before = connection.execute("SELECT * FROM chunks").fetchall()

        # A missing second clone must undo the first repository and the new table.
        with pytest.raises(ValueError, match="No local clone"):
            migrate(connection, tmp_repo.parent, 8)
        assert connection.execute("SELECT to_regclass('definitions')").fetchone() == (None,)
        connection.execute("DELETE FROM sources WHERE source_id = 'unavailable'")
        for _ in range(2):
            migrate(connection, tmp_repo.parent, 8)
            assert connection.execute("SELECT * FROM chunks").fetchall() == before
            assert connection.execute(
                "SELECT dotted, source_uri, source_revision FROM definitions"
            ).fetchall() == [("greet", "src/main.py", revision)]


def test_partial_schema_is_not_silently_repaired(corpus_dsn):
    with psycopg.connect(corpus_dsn) as connection:
        connection.execute("CREATE TABLE sources (source_id text)")
        connection.commit()
        with pytest.raises(RuntimeError, match="Partial RAG schema"):
            initialize(connection, 8)
        assert connection.execute("SELECT to_regclass('chunks')").fetchone() == (None,)


def test_concurrent_initializers_serialize(corpus_dsn):
    def run():
        with psycopg.connect(corpus_dsn) as connection:
            initialize(connection, 8)

    with ThreadPoolExecutor(max_workers=2) as executor:
        for future in [executor.submit(run), executor.submit(run)]:
            future.result()
