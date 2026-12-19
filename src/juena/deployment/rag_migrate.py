"""Build the definition index from the Git commits already used for search."""

import os
from pathlib import Path

import psycopg
from juena_rag.ingest.code.definitions import backfill_definitions
from juena_rag.store.schema import migrate_definitions

from juena.deployment.rag_init import SCHEMA_LOCK, initialize


def migrate(connection, cache_dir: Path, dimension: int) -> None:
    """Publish the complete index together. A missing clone rolls back the whole change."""
    with connection.transaction():
        # Wait for any other database setup to finish before inspecting the tables.
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (SCHEMA_LOCK,))
        if connection.execute("SELECT to_regclass('public.definitions')").fetchone() == (None,):
            migrate_definitions(connection)
        initialize(connection, dimension)

        # The database tells us which repositories have actually been indexed.
        repositories = connection.execute(
            "SELECT source_id FROM sources WHERE category = 'code' "
            "AND active_revision IS NOT NULL ORDER BY source_id"
        ).fetchall()
        for (repository,) in repositories:
            count = backfill_definitions(connection, repository, cache_dir)
            print(f"{repository}: {count} definitions")


def main() -> None:
    dimension = int(os.environ.get("BLABLADOR_EMBEDDING_DIMENSION", "4096"))
    with psycopg.connect(os.environ["JUENA_RAG_DSN"], options="-c search_path=public") as connection:
        migrate(connection, Path("/data/rag-repos"), dimension)
    print("Definition index committed. Existing chunks and embeddings preserved.")


if __name__ == "__main__":
    main()
