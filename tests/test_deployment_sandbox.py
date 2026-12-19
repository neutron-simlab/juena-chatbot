"""Host installation and reporting boundaries for OpenSandbox."""
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from juena.deployment.doctor import sandbox_report

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "deploy/sandbox/sandbox-production.sh"


def _shell(script):
    return subprocess.run(["bash", "-euo", "pipefail", "-c", script, "test", str(HELPER)],
                          text=True, capture_output=True)


def test_setup_rejects_non_root_before_any_host_changes():
    result = _shell('''
source "$1"
id() { echo 1000; }
die() { echo "$*" >&2; exit 1; }
setup_production_sandbox
''')
    assert result.returncode == 1
    assert "with sudo" in result.stderr


def test_network_hook_creates_bridge_on_host_docker(tmp_path):
    log = tmp_path / "engine"
    result = subprocess.run(["bash", "-eu", "-c", '''
export DOCKER_HOST=unix:///run/user/1000/podman/podman.sock DOCKER_CONTEXT=workload
export ENGINE_LOG="$2"
docker() {
    echo "$DOCKER_HOST ${DOCKER_CONTEXT-unset} $*" >> "$ENGINE_LOG"
    if [[ $2 == inspect ]]; then
        [[ $(wc -l < "$ENGINE_LOG") -gt 1 ]] || return 1
        echo '[{"Internal":true,"Driver":"bridge","Options":{"com.docker.network.bridge.name":"juena-analysis"},"IPAM":{"Config":[{"Gateway":"172.30.94.1"}]}}]'
    fi
}
nft() { if [[ $1 == -f ]]; then cat >/dev/null; fi; }
id() { echo 1000; }
(source "$1")
[[ $DOCKER_HOST == unix:///run/user/1000/podman/podman.sock && $DOCKER_CONTEXT == workload ]]
''', "test", str(ROOT / "deploy/opensandbox/network.sh"), str(log)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert len(calls) == 3 and "network create" in calls[1]
    assert all(call.startswith("unix:///var/run/docker.sock unset network ") for call in calls)
    setup = HELPER.read_text()
    assert "ExecStartPre=+$conf/network.sh" in setup
    assert "Environment=DOCKER_HOST=unix:///run/user/$uid_num/podman/podman.sock" in setup


def test_disabled_doctor_does_not_contact_provider():
    assert sandbox_report(SimpleNamespace(SANDBOX_ENABLED=False)) == {"enabled": False}


def test_doctor_reports_capacity_storage_and_authenticated_reachability(tmp_path):
    cfg = SimpleNamespace(SANDBOX_ENABLED=True, OPENSANDBOX_IMAGE="test-image", SANDBOX_CONCURRENCY=2,
                          OPENSANDBOX_STAGING_ROOT=tmp_path, SANDBOX_WORKSPACE_LIMIT_BYTES=1024)
    module = "juena_core.sandbox.opensandbox_run."
    with patch(module + "active_workspaces", return_value={"occupied"}), patch(module + "connection_config"), \
         patch(module + "storage_status", return_value={"bounded": False}), patch("opensandbox.SandboxManagerSync.create"):
        report = sandbox_report(cfg)
    assert report["image"] == "test-image" and report["slots"] == 2 and report["active"] == 1
    assert report["reachable"] and report["error_type"] == "UnboundedStorage"
