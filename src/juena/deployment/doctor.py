"""Read-only production capability checks. Never print credentials or raw errors.

The launcher pipes this file into the running image, so diagnostics also work
before deploying a new image.
"""

import json


def repository_report(manager, index) -> dict:
    """Report which repositories are configured, cloned and indexed.

    Args:
        manager: The configured repository clones.
        index: The juena-rag search client.

    Returns:
        The report. On failure it holds the exception's type, never its message.
    """
    report = {"configured": list(manager.repo_ids)}
    try:
        index.ping()
        report["reachable"] = True
        report["indexed"] = index.catalogue()
        report["cloned"] = [repo for repo in manager.repo_ids if manager.has_local_root(repo)]
        report["needs_ingestion"] = not any(row["chunks"] > 0 for row in report["indexed"])
    except Exception as exc:
        # HTTP/database exception messages may contain URLs with credentials.
        report["error_type"] = type(exc).__name__
    return report


def sandbox_report(config) -> dict:
    """Check admission storage, the authenticated provider, and the staging quota."""
    report = {"enabled": config.SANDBOX_ENABLED}
    if not config.SANDBOX_ENABLED:
        return report
    try:
        from opensandbox import SandboxManagerSync
        from opensandbox.models.sandboxes import SandboxFilter
        from juena_core.sandbox.opensandbox_run import active_workspaces, connection_config, storage_status
        report.update(provider="OpenSandbox", image=config.OPENSANDBOX_IMAGE,
                      slots=config.SANDBOX_CONCURRENCY, active=len(active_workspaces()))
        report["quota"] = storage_status(config.OPENSANDBOX_STAGING_ROOT, config.SANDBOX_WORKSPACE_LIMIT_BYTES)
        with SandboxManagerSync.create(connection_config()) as manager:
            manager.list_sandbox_infos(SandboxFilter(page_size=1))
        report["reachable"] = True
        if not report["quota"]["bounded"]:
            report["error_type"] = "UnboundedStorage"
    except Exception as exc:
        report["error_type"] = type(exc).__name__
    return report


def main() -> int:
    """Print the repository and sandbox reports as JSON.

    Returns:
        The exit code: 1 when either check failed, else 0.
    """
    from juena.core.config import global_config
    from juena.indexing.rag_index import RagVectorIndex
    from juena.indexing.repo_manager import RepoManager

    report = {
        "rag": repository_report(RepoManager(), RagVectorIndex(global_config.JUENA_RAG_URL, timeout=10)),
        "sandbox": sandbox_report(global_config),
    }
    print(json.dumps(report, indent=2))
    return int(bool(report["rag"].get("error_type") or report["sandbox"].get("error_type")))


if __name__ == "__main__":
    raise SystemExit(main())
