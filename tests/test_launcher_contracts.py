"""Contracts enforced by the development launcher itself."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_explicit_core_check_fails_when_checkout_is_missing(tmp_path: Path) -> None:
    """A missing checkout must not turn the import-direction check into a green run."""

    env = os.environ.copy()
    env["JUENA_CORE_REPO"] = str(tmp_path / "missing-core")

    result = subprocess.run(
        [str(ROOT / "juena"), "check-imports"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "cannot check the import direction" in result.stderr
    assert "pytest" not in result.stdout


def _launcher(tmp_path: Path):
    import shutil

    shutil.copy(ROOT / "juena", tmp_path / "juena")
    (tmp_path / ".env").write_text("LANGFUSE_TRACING=false\nSANDBOX_ENABLED=false\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("uv", "docker"):
        executable = bin_dir / command
        executable.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$COMMAND_LOG"\n')
        executable.chmod(0o755)
    env = os.environ.copy()
    env.update(PATH=f"{bin_dir}:{env['PATH']}", COMMAND_LOG=str(tmp_path / "commands"),
               JUENA_CORE_REPO=str(tmp_path / "missing-core"),
               JUENA_RAG_REPO=str(tmp_path / "missing-rag"),
               PROD_PROXY_MODE="auto", PROD_EDGE_DIR=str(tmp_path / "edge"))
    return env


def test_unit_suite_does_not_require_sibling_checkouts(tmp_path: Path) -> None:
    env = _launcher(tmp_path)
    result = subprocess.run([str(tmp_path / "juena"), "test", "-k", "example"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "pytest -q" in (tmp_path / "commands").read_text()


def test_ingest_uses_compose_and_preserves_flag_values(tmp_path: Path) -> None:
    env = _launcher(tmp_path)
    result = subprocess.run([str(tmp_path / "juena"), "repos-ingest", "jscatter",
                             "--limit", "2", "--dry-run"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = (tmp_path / "commands").read_text()
    assert "run --rm --build rag-ingest jscatter --limit 2 --dry-run" in commands
    assert "bootstrap" not in commands


def test_server_launcher_uses_only_server_environment(tmp_path: Path) -> None:
    env = _launcher(tmp_path)
    config = tmp_path / "server.env"
    config.write_text("POSTGRES_PASSWORD=test\nRAG_POSTGRES_PASSWORD=test\n")
    env["PROD_ENV_FILE"] = str(config)
    result = subprocess.run([str(tmp_path / "juena"), "prod-config", "--quiet"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = (tmp_path / "commands").read_text()
    assert f"--profile server --env-file {config} config --quiet" in commands
    assert "docker-compose.dev.yml" not in commands
    assert "network create" not in commands


def _production_launcher(tmp_path: Path, *, shared: bool = True):
    env = _launcher(tmp_path)
    helper = tmp_path / "deploy/sandbox-production.sh"
    helper.parent.mkdir()
    helper.write_text('''
production_sandbox_installed() { [ "${TEST_PROVIDER_INSTALLED:-false}" = true ]; }
production_sandbox_check() { echo provider-smoke >> "$COMMAND_LOG"; }
''')
    config = tmp_path / "server.env"
    config.write_text("POSTGRES_PASSWORD=test\nRAG_POSTGRES_PASSWORD=test\n")
    env["PROD_ENV_FILE"] = str(config)
    if shared:
        edge = tmp_path / "edge"
        edge.mkdir()
        for name in ("compose.yml", "compose.juena.yml", "nginx.with-juena.conf"):
            (edge / name).touch()
    (tmp_path / "bin/docker").write_text('''#!/bin/sh
printf '%s\n' "$*" >> "$COMMAND_LOG"
case "$*" in
  *'config --environment')
    printf 'ENVIRONMENT=production\nAUTH_DEV_BYPASS=%s\nJUENA_PUBLIC_URL=https://juena.example\nSANDBOX_ENABLED=%s\n' "${TEST_BYPASS:-false}" "${TEST_SANDBOX:-false}" ;;
  *'ps -q edge') echo test-edge ;;
  'inspect '*) printf '%s/compose.yml,%s/compose.metadata.yml\n' "$PROD_EDGE_DIR" "$PROD_EDGE_DIR" ;;
  *'up -d --build '*) exit "${TEST_APP_FAILURE:-0}" ;;
  *'run --rm --no-deps edge nginx -t') exit "${TEST_NGINX_FAILURE:-0}" ;;
esac
''')
    for name in ("curl", "sleep"):
        executable = tmp_path / "bin" / name
        executable.write_text('''#!/bin/sh
printf '%s %s\n' "${0##*/}" "$*" >> "$COMMAND_LOG"
case "${0##*/}" in curl) exit "${TEST_HTTPS_FAILURE:-0}" ;; esac
''')
        executable.chmod(0o755)
    return env


def _production_run(tmp_path: Path, env: dict, *args: str):
    result = subprocess.run([str(tmp_path / "juena"), *args], cwd="/",
                            env=env, capture_output=True, text=True)
    commands = (tmp_path / "commands").read_text()
    assert "docker-compose.dev.yml" not in commands
    assert ".sandbox" not in commands
    return result, commands.splitlines()


def test_shared_up_waits_for_app_before_activating_gateway(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path)
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode == 0, result.stderr
    app = next(i for i, line in enumerate(commands) if "up -d --build" in line)
    check = next(i for i, line in enumerate(commands) if "nginx -t" in line)
    gateway = next(i for i, line in enumerate(commands) if "up -d --no-deps" in line)
    assert app < check < gateway
    assert commands[app].endswith("--wait-timeout 900 juena-chatbot")
    assert ("-p juena-chatbot -f docker-compose.yml -f deploy/logging/compose.yml"
            " -f docker-compose.shared.yml") in commands[app]
    assert all("--profile server" not in line for line in commands)
    assert f"Deploying from {tmp_path}" in result.stdout
    assert any("https://juena.example/_stcore/health" in line for line in commands)


def test_failed_app_start_keeps_shared_gateway_unchanged(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path)
    env["TEST_APP_FAILURE"] = "1"
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode != 0
    assert not any("up -d --no-deps" in line for line in commands)
    assert "configuration was not changed" in result.stderr


def test_failed_nginx_preflight_keeps_shared_gateway_unchanged(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path)
    env["TEST_NGINX_FAILURE"] = "1"
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode != 0
    assert not any("up -d --no-deps" in line for line in commands)


def test_failed_https_restores_previous_gateway_configuration(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path)
    env["TEST_HTTPS_FAILURE"] = "1"
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode != 0
    changes = [line for line in commands if "up -d --no-deps" in line]
    assert len(changes) == 2
    assert "compose.juena.yml" in changes[0]
    assert "compose.metadata.yml" in changes[1]


def test_shared_down_preserves_independent_gateway_and_volumes(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path)
    result, commands = _production_run(tmp_path, env, "prod", "down")
    assert result.returncode == 0, result.stderr
    assert commands[-1].endswith(" down")
    assert "-p juena-chatbot" in commands[-1]
    assert not any("-p juena-edge" in line or "--volumes" in line for line in commands)


def test_standalone_up_keeps_legacy_command_working(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path, shared=False)
    result, commands = _production_run(tmp_path, env, "prod-up")
    assert result.returncode == 0, result.stderr
    assert any("--profile server" in line and "up -d --build" in line for line in commands)
    assert not any("-p juena-edge" in line for line in commands)


def test_explicit_standalone_ignores_an_existing_shared_gateway_directory(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path, shared=True)
    env["PROD_PROXY_MODE"] = "standalone"
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode == 0, result.stderr
    assert any("--profile server" in line and "up -d --build" in line for line in commands)
    assert not any("docker-compose.shared.yml" in line or "-p juena-edge" in line for line in commands)


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_prod_up_rejects_development_bypass(tmp_path: Path, shared: bool) -> None:
    env = _production_launcher(tmp_path, shared=shared)
    env["TEST_BYPASS"] = "true"
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode != 0
    assert not any("up -d" in line for line in commands)


def test_prod_config_is_quiet_by_default(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path)
    result, commands = _production_run(tmp_path, env, "prod", "config")
    assert result.returncode == 0, result.stderr
    assert commands[-1].endswith("config --quiet")


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_reset_chat_builds_before_deleting_and_redeploys(tmp_path: Path, shared: bool):
    env = _production_launcher(tmp_path, shared=shared)
    env["TEST_PROVIDER_INSTALLED"] = "true"
    result, commands = _production_run(tmp_path, env, "prod", "reset-chat", "--confirm")
    assert result.returncode == 0, result.stderr
    build = next(i for i, c in enumerate(commands) if c.endswith("build juena-chatbot"))
    stop = next(i for i, c in enumerate(commands) if c.endswith("stop juena-chatbot"))
    drop = next(i for i, c in enumerate(commands) if " dropdb " in c)
    create = next(i for i, c in enumerate(commands) if " createdb " in c)
    up = next(i for i, c in enumerate(commands) if "up -d --build" in c)
    assert build < stop < drop < create < up
    assert commands[drop].endswith("dropdb --username=juena --maintenance-db=postgres --if-exists --force juena")
    assert not any(" down" in c or "volume rm" in c or "exec -T rag-db" in c for c in commands)


def test_reset_chat_requires_explicit_confirmation(tmp_path: Path):
    env = _production_launcher(tmp_path)
    result = subprocess.run([str(tmp_path / "juena"), "prod", "reset-chat"],
                            env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "--confirm" in result.stderr
    assert not (tmp_path / "commands").exists()


def test_reset_preserves_open_sandbox_admissions(tmp_path: Path):
    env = _production_launcher(tmp_path)
    env.update(TEST_SANDBOX="true", TEST_PROVIDER_INSTALLED="true")
    docker = tmp_path / "bin/docker"
    docker.write_text(docker.read_text().replace('case "$*" in', 'case "$*" in *opensandbox_runs*) exit 1 ;;', 1))
    result, commands = _production_run(tmp_path, env, "prod", "reset-chat", "--confirm")
    assert result.returncode != 0 and "database preserved" in result.stderr
    assert any(line.endswith("start juena-chatbot") for line in commands)
    assert not any(" dropdb " in line for line in commands)


@pytest.mark.parametrize("failure", ["build juena-chatbot", "pg_isready", "dropdb"])
def test_reset_chat_stops_on_failure(tmp_path: Path, failure: str):
    env = _production_launcher(tmp_path)
    docker = tmp_path / "bin/docker"
    docker.write_text(docker.read_text().replace(
        'case "$*" in', f'case "$*" in *"{failure}"*) exit 1 ;;', 1))
    result, commands = _production_run(tmp_path, env, "prod", "reset-chat", "--confirm")
    assert result.returncode != 0
    assert not any(" createdb " in c or "up -d --build" in c for c in commands)
    if failure != "dropdb":
        assert not any("stop juena-chatbot" in c or " dropdb " in c for c in commands)


@pytest.mark.parametrize("setting", ["POSTGRES_HOST=external", "POSTGRES_DB=postgres", "AUTH_DEV_BYPASS=true"])
def test_reset_chat_rejects_unsafe_targets_before_mutating(tmp_path: Path, setting: str):
    env = _production_launcher(tmp_path)
    docker = tmp_path / "bin/docker"
    docker.write_text(docker.read_text().replace(
        "printf 'ENVIRONMENT=production", f"printf '{setting}\\nENVIRONMENT=production", 1))
    result, commands = _production_run(tmp_path, env, "prod", "reset-chat", "--confirm")
    assert result.returncode != 0
    assert not any("build juena-chatbot" in c or "stop juena-chatbot" in c or " dropdb " in c for c in commands)


def _profile_setup(tmp_path: Path, values: dict, *, shared: bool = True):
    import json

    env = _production_launcher(tmp_path, shared=shared)
    serialized = {name: value.replace("$", "$$") for name, value in values.items()}
    env["PROFILE_VALUES"] = json.dumps({"services": {"settings": {"environment": serialized}}})
    docker = tmp_path / "bin/docker"
    docker.write_text(docker.read_text().replace('case "$*" in', '''case "$*" in
  *'config --format json') cat > "$PROFILE_TEMPLATE"; printf '%s' "$PROFILE_VALUES"; exit 0 ;;
  *'config --quiet') exit "${TEST_CONFIG_FAILURE:-0}" ;;
''', 1))
    env["PROFILE_TEMPLATE"] = str(tmp_path / "settings-template.yml")
    config = Path(env["PROD_ENV_FILE"])
    original = "POSTGRES_PASSWORD=test\nBLABLADOR_API_KEY='fake-old-rag'\nTAVILY_API_KEY='fake-old-tool'\nSANDBOX_IDENTITY_SECRET=stable\n"
    config.write_text(original)
    return env, config, original


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_profile_setup_prepares_secrets_without_deploying_or_printing_them(tmp_path: Path, shared: bool):
    import base64

    env, config, original = _profile_setup(tmp_path, {"BLABLADOR_API_KEY": "fake-old-rag"}, shared=shared)
    result, commands = _production_run(tmp_path, env, "prod", "profile-setup")
    assert result.returncode == 0, result.stderr
    updated = config.read_text()
    assert "RAG_BLABLADOR_API_KEY='fake-old-rag'" in updated
    assert "\nBLABLADOR_API_KEY=" not in updated and "TAVILY_API_KEY=" not in updated
    assert "SANDBOX_IDENTITY_SECRET=stable" in updated
    secret = next(line.split("=", 1)[1].strip("'") for line in updated.splitlines() if line.startswith("JUENA_SECRET_KEY="))
    assert len(base64.urlsafe_b64decode(secret)) == 32
    assert secret not in result.stdout + result.stderr and "fake-old-rag" not in result.stdout + result.stderr
    backup, = tmp_path.glob("server.env.before-profile.*")
    assert backup.read_text() == original
    assert config.stat().st_mode & 0o777 == backup.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.glob("server.env.profile*"))
    assert not any(" up " in c or " stop " in c or "exec -T" in c for c in commands)
    assert any(("docker-compose.shared.yml" if shared else "--profile server") in c for c in commands)


def test_profile_setup_preserves_existing_secret_and_dedicated_rag_key_on_repeat(tmp_path: Path):
    values = {"JUENA_SECRET_KEY": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
              "RAG_BLABLADOR_API_KEY": "fake-dedicated-$token", "BLABLADOR_API_KEY": "fake-old-rag"}
    env, config, _ = _profile_setup(tmp_path, values)
    for _ in range(2):
        result, _ = _production_run(tmp_path, env, "prod", "profile-setup")
        assert result.returncode == 0, result.stderr
        assert f"JUENA_SECRET_KEY='{values['JUENA_SECRET_KEY']}'" in config.read_text()
        assert "RAG_BLABLADOR_API_KEY='fake-dedicated-$token'" in config.read_text()
        assert config.read_text().count("JUENA_SECRET_KEY=") == 1


@pytest.mark.parametrize("values", [{}, {"BLABLADOR_API_KEY": "fake", "JUENA_SECRET_KEY": "invalid"},
                                   {"BLABLADOR_API_KEY": "line\nbreak"}])
def test_profile_setup_refuses_missing_or_invalid_secrets_without_changing_file(tmp_path: Path, values: dict):
    env, config, original = _profile_setup(tmp_path, values)
    result, _ = _production_run(tmp_path, env, "prod", "profile-setup")
    assert result.returncode != 0
    assert config.read_text() == original
    assert not list(tmp_path.glob("server.env.profile*"))


def test_profile_setup_keeps_original_when_complete_compose_validation_fails(tmp_path: Path):
    env, config, original = _profile_setup(tmp_path, {"BLABLADOR_API_KEY": "fake-old-rag"})
    env["TEST_CONFIG_FAILURE"] = "1"
    result, _ = _production_run(tmp_path, env, "prod", "profile-setup")
    assert result.returncode != 0
    assert config.read_text() == original
    assert not list(tmp_path.glob("server.env.profile*"))


def test_local_profile_setup_migrates_only_local_env_without_deployment(tmp_path: Path):
    env, server, original = _profile_setup(tmp_path, {"BLABLADOR_API_KEY": "fake-old-rag"})
    local = tmp_path / ".env"
    local.write_text(original)
    result = subprocess.run([str(tmp_path / "juena"), "profile-setup"], cwd="/", env=env, capture_output=True, text=True)
    commands = (tmp_path / "commands").read_text().splitlines()
    assert result.returncode == 0, result.stderr
    assert "RAG_BLABLADOR_API_KEY='fake-old-rag'" in local.read_text()
    assert "JUENA_SECRET_KEY=" in local.read_text()
    assert server.read_text() == original
    backup, = tmp_path.glob(".env.before-profile.*")
    assert backup.read_text() == original
    assert local.stat().st_mode & 0o777 == backup.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.glob(".env.profile*"))
    assert "fake-old-rag" not in result.stdout + result.stderr
    assert not any(" up " in c or " stop " in c or "--profile server" in c for c in commands)


def test_development_up_validates_compose_before_build_or_start(tmp_path: Path):
    env = _launcher(tmp_path)
    docker = tmp_path / "bin/docker"
    docker.write_text(docker.read_text() + '\ncase "$*" in *"config --quiet"*) exit 1 ;; esac\n')
    result = subprocess.run([str(tmp_path / "juena"), "up"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    commands = (tmp_path / "commands").read_text().splitlines()
    assert len(commands) == 1 and commands[0].endswith("config --quiet")


def test_development_up_can_use_already_built_images(tmp_path: Path):
    env = _launcher(tmp_path)
    result = subprocess.run([str(tmp_path / "juena"), "up", "--no-build"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = (tmp_path / "commands").read_text().splitlines()
    assert commands[0].endswith("config --quiet")
    up, = [command for command in commands if " up " in command]
    assert "--no-build" in up and "--build" not in up.split()


@pytest.mark.parametrize("configured", [False, True])
def test_development_up_requires_matching_opensandbox_settings(tmp_path: Path, configured):
    env = _launcher(tmp_path)
    env["SANDBOX_ENABLED"] = "True"
    settings = {"OPENSANDBOX_API_KEY": "test-key-not-for-display"}
    if configured:
        settings.update(OPENSANDBOX_DOMAIN="provider:8091", OPENSANDBOX_IMAGE="science",
                        OPENSANDBOX_HOST_STAGING_ROOT="/shared/selected")
    service = {"environment": settings, "volumes": [
        {"type": "bind", "source": "/shared/selected", "target": "/sandbox-selected"}
    ]}
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"services": {"juena-chatbot": service}}))
    docker = tmp_path / "bin/docker"
    docker.write_text(docker.read_text() + f'case "$*" in *"config --format json") cat "{config}";; esac\n')
    result = subprocess.run([str(tmp_path / "juena"), "up"], env=env, capture_output=True, text=True)
    assert (result.returncode == 0) == configured, result.stderr
    assert (" up " in (tmp_path / "commands").read_text()) == configured
    assert "test-key-not-for-display" not in result.stderr + result.stdout
    if not configured:
        assert "OPENSANDBOX_DOMAIN" in result.stderr and "OPENSANDBOX_HOST_STAGING_ROOT" in result.stderr


def test_sandbox_test_runs_in_development_application(tmp_path: Path):
    env = _launcher(tmp_path)
    result = subprocess.run([str(tmp_path / "juena"), "sandbox-test"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "commands").read_text().endswith(
        "-f docker-compose.dev.yml exec -T juena-chatbot python -m juena.deployment.sandbox_check\n"
    )


def test_development_app_context_keeps_database_on_original_engine(tmp_path: Path):
    env = _launcher(tmp_path)
    env["JUENA_DEV_APP_CONTEXT"] = "provider-vm"
    for args in (["up"], ["sandbox-test"], ["build", "juena-chatbot"], ["up", "postgres"]):
        result = subprocess.run([str(tmp_path / "juena"), *args], env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    commands = (tmp_path / "commands").read_text().splitlines()
    assert any(line.startswith("compose ") and line.endswith("postgres juena-rag") for line in commands)
    assert any(line.startswith("--context provider-vm compose ") and "--no-deps juena-chatbot" in line for line in commands)
    assert any(line.startswith("--context provider-vm compose ") and "juena.deployment.sandbox_check" in line for line in commands)
    assert any(line.startswith("--context provider-vm compose ") and line.endswith("build juena-chatbot") for line in commands)
    starts = [line for line in commands if " up " in line]
    assert len(starts) == 3 and starts[-1].startswith("compose ") and starts[-1].endswith(" postgres")


def test_up_uses_database_port_and_credentials_from_dotenv(tmp_path: Path):
    env = _launcher(tmp_path)
    for key in ("POSTGRES_PORT", "POSTGRES_USER", "POSTGRES_DB", "POSTGRES_PASSWORD"):
        env.pop(key, None)
    with (tmp_path / ".env").open("a") as dotenv:
        dotenv.write("POSTGRES_PORT=15438\nPOSTGRES_USER=science\nPOSTGRES_DB=plots\nPOSTGRES_PASSWORD=fixture\n")
    docker = tmp_path / "bin/docker"
    docker.write_text(docker.read_text() + '''
[ "$POSTGRES_PORT" = 15438 ] && [ "$POSTGRES_USER" = science ] &&
[ "$POSTGRES_DB" = plots ] && [ "$POSTGRES_PASSWORD" = fixture ]
''')
    result = subprocess.run([str(tmp_path / "juena"), "up", "--no-build"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_prod_doctor_uses_running_app_without_rebuild_or_secret_dump(tmp_path: Path) -> None:
    env = _production_launcher(tmp_path)
    diagnostic = tmp_path / "src/juena/deployment/doctor.py"
    diagnostic.parent.mkdir(parents=True)
    diagnostic.write_text("print('diagnostic')\n")
    result, commands = _production_run(tmp_path, env, "prod", "doctor")
    assert result.returncode == 0, result.stderr
    assert commands[-1].endswith("exec -T juena-chatbot python -")
    assert "POSTGRES_PASSWORD" not in result.stdout
    assert not any("build" in command or " up " in command for command in commands)


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_enabled_provider_is_checked_after_deployment_health(tmp_path: Path, shared: bool):
    env = _production_launcher(tmp_path, shared=shared)
    env.update(TEST_SANDBOX="true", TEST_PROVIDER_INSTALLED="true")
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode == 0, result.stderr
    deploy = next(i for i, line in enumerate(commands) if "up -d --build" in line)
    assert "--wait --wait-timeout 900" in commands[deploy]
    assert deploy < commands.index("provider-smoke")
    if shared:
        healthy = next(i for i, line in enumerate(commands) if "https://juena.example/_stcore/health" in line)
        assert deploy < healthy < commands.index("provider-smoke")
    else:
        assert "--profile server" in commands[deploy]
        assert not any("-p juena-edge" in line for line in commands)


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_enabled_sandbox_requires_installed_provider_before_deployment(tmp_path: Path, shared: bool):
    env = _production_launcher(tmp_path, shared=shared)
    env["TEST_SANDBOX"] = "true"
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode != 0
    assert "sandbox-setup" in result.stderr
    assert not any("up -d" in line for line in commands)


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_disabled_execution_skips_provider_smoke(tmp_path: Path, shared: bool):
    env = _production_launcher(tmp_path, shared=shared)
    env["TEST_PROVIDER_INSTALLED"] = "true"
    result, commands = _production_run(tmp_path, env, "prod", "up")
    assert result.returncode == 0, result.stderr
    assert "provider-smoke" not in commands


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_down_leaves_independent_provider_running(tmp_path: Path, shared: bool):
    env = _production_launcher(tmp_path, shared=shared)
    env["TEST_PROVIDER_INSTALLED"] = "true"
    result, commands = _production_run(tmp_path, env, "prod", "down")
    assert result.returncode == 0, result.stderr
    assert "provider-smoke" not in commands
    assert commands[-1].endswith(" down")


# ---------------------------------------------------------------------------
# Reading the production journal
# ---------------------------------------------------------------------------


def _journal_launcher(tmp_path: Path, *, root: bool = True) -> dict:
    """The launcher with stand-ins for ``journalctl`` and ``id``.

    No server environment exists: journal commands must not need one.
    """

    env = _launcher(tmp_path)
    env["PROD_ENV_FILE"] = str(tmp_path / "missing.env")
    fakes = {
        # One bracketed field per argument, so grouping is visible.
        "journalctl": """printf 'journalctl'; printf ' [%s]' "$@"; printf '\\n'""",
        "id": f"echo {0 if root else 1000}",
    }
    for name, body in fakes.items():
        executable = tmp_path / "bin" / name
        executable.write_text(f'#!/bin/sh\n{{ {body}; }} >> "$COMMAND_LOG"\n'
                              if name == "journalctl" else f"#!/bin/sh\n{body}\n")
        executable.chmod(0o755)
    return env


def _journal_run(tmp_path: Path, env: dict, *args: str):
    result = subprocess.run([str(tmp_path / "juena"), "prod", *args], cwd="/",
                            env=env, capture_output=True, text=True, check=False)
    log = tmp_path / "commands"
    return result, (log.read_text() if log.exists() else "")


def _overlay_tags() -> dict[str, str]:
    import yaml

    tags = {}
    for path in ("deploy/logging/compose.yml", "deploy/shared-proxy/compose.yml",
                 "deploy/langfuse/production.compose.yml"):
        for service, settings in yaml.safe_load((ROOT / path).read_text())["services"].items():
            assert settings["logging"]["driver"] == "journald", service
            # Langfuse's own postgres and redis must not shadow JüNA's.
            if "langfuse" in path and not service.startswith("langfuse-"):
                service = f"langfuse-{service}"
            tags[service] = settings["logging"]["options"]["tag"]
    return tags


@pytest.mark.parametrize("command", ["journal", "errors", "security", "users"])
def test_log_and_account_commands_are_for_root_only(tmp_path: Path, command: str) -> None:
    env = _journal_launcher(tmp_path, root=False)
    result, commands = _journal_run(tmp_path, env, command)

    assert result.returncode != 0
    assert f"sudo ./juena prod {command}" in result.stderr
    assert not commands, "nothing may run before the check: no journalctl, no docker"


def test_each_service_is_read_by_the_tag_its_overlay_sets(tmp_path: Path) -> None:
    """One mapping: a service read by another tag would always look silent."""

    env = _journal_launcher(tmp_path)
    tags = _overlay_tags()
    assert len(set(tags.values())) == len(tags), "two services share a tag"

    for service in tags:
        result, _ = _journal_run(tmp_path, env, "journal", service)
        assert result.returncode == 0, result.stderr
    lines = (tmp_path / "commands").read_text().splitlines()
    assert lines == [
        f"journalctl [--no-pager] [--output] [short-iso] [--since] [-24h] [-t] [{tag}]"
        for tag in tags.values()
    ]

    unknown, _ = _journal_run(tmp_path, env, "journal", "nosuch")
    assert unknown.returncode != 0
    listed = unknown.stderr.rsplit("choose one of: ", 1)[1].split()
    assert sorted(listed) == sorted([*tags, "opensandbox"])


def test_errors_cover_every_service_and_the_sandbox_without_compose(tmp_path: Path) -> None:
    env = _journal_launcher(tmp_path)
    result, commands = _journal_run(tmp_path, env, "errors")

    assert result.returncode == 0, result.stderr
    assert "compose" not in commands, "must work when the app or its configuration is broken"
    assert "[--since] [-24h] [SYSLOG_IDENTIFIER=" in commands
    assert "] [+] [_SYSTEMD_UNIT=juena-opensandbox.service] [--grep]" in commands
    identifiers = re.findall(r"\[SYSLOG_IDENTIFIER=([^\]]+)\]", commands)
    assert sorted(identifiers) == sorted(_overlay_tags().values())
    pattern = commands.rstrip("\n").rsplit("[--grep] [", 1)[1][:-1]
    for line in (
        "2026-12-14 - juena_core.server.api.endpoints - WARNING - model.call_failed operation=stream",
        # Langfuse is missing runs.
        "2026-12-15 - juena.server.tracing - WARNING - tracing.export_failed spans=12 [req=- user=-]",
        "2026-12-14 - juena_core.server.service - ERROR - request.failed method=GET",
        "Traceback (most recent call last):",
        "2026/12/14 [crit] 21#21: SSL_do_handshake() failed",
        "ERROR:  relation \"users\" does not exist",
        # Gateway access lines when the app is down or too slow.
        "172.17.0.1 GET /auth/sls 502 30.003 -",
        "10.0.0.7 POST /blablador/stream 504 60.001 60.001",
    ):
        assert re.search(pattern, line), line
    for line in (
        "INFO - login.success user_id=u ip=1.2.3.4",
        "172.17.0.1 GET /auth/sls 200 0.012 0.012",
        "172.17.0.1 GET /threads/500/files 404 0.004 0.004",
    ):
        assert not re.search(pattern, line), line


def test_a_chosen_start_replaces_the_default_window(tmp_path: Path) -> None:
    env = _journal_launcher(tmp_path)
    result, commands = _journal_run(tmp_path, env, "security", "--since", "2026-12-01")

    assert result.returncode == 0, result.stderr
    assert commands.count("[--since]") == 1
    assert ("[-t] [juena-chatbot] [--grep] [ - juena\\.security - ] [--since] [2026-12-01]") in commands


def _users_launcher(tmp_path: Path) -> dict:
    env = _production_launcher(tmp_path)
    (tmp_path / "bin/id").write_text("#!/bin/sh\necho 0\n")
    (tmp_path / "bin/id").chmod(0o755)
    return env


def test_users_lists_the_newest_accounts_from_the_bundled_database(tmp_path: Path) -> None:
    env = _users_launcher(tmp_path)
    result = subprocess.run([str(tmp_path / "juena"), "prod", "users", "5"], cwd="/",
                            env=env, capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    commands = (tmp_path / "commands").read_text()
    assert "exec -T postgres psql -U juena -d juena -v ON_ERROR_STOP=1 -c SELECT id, email" in commands
    assert "ORDER BY created_at DESC LIMIT 5" in commands


@pytest.mark.parametrize("limit", ["0", "ten", "5;DROP"])
def test_users_refuses_anything_but_a_count(tmp_path: Path, limit: str) -> None:
    env = _users_launcher(tmp_path)
    result = subprocess.run([str(tmp_path / "juena"), "prod", "users", limit], cwd="/",
                            env=env, capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert not (tmp_path / "commands").exists()


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_production_compose_includes_the_journal_overlay(tmp_path: Path, shared: bool) -> None:
    env = _production_launcher(tmp_path, shared=shared)
    result, commands = _production_run(tmp_path, env, "prod", "config", "--quiet")

    assert result.returncode == 0, result.stderr
    assert all("-f docker-compose.yml -f deploy/logging/compose.yml" in line
               for line in commands if " compose -p juena-chatbot " in line)


# --- production Langfuse ------------------------------------------------------


def _langfuse_launcher(tmp_path: Path, *, root: bool = True) -> dict:
    """Production launcher (standalone) with stand-ins for docker and id."""

    import shutil

    env = _production_launcher(tmp_path, shared=False)
    (tmp_path / "deploy/langfuse").mkdir(parents=True)
    shutil.copy(ROOT / "deploy/langfuse/env.example", tmp_path / "deploy/langfuse/env.example")
    env["PROD_LANGFUSE_ENV_FILE"] = str(tmp_path / "langfuse.env")
    (tmp_path / "bin/docker").write_text('''#!/bin/sh
printf '%s\\n' "$*" >> "$COMMAND_LOG"
case "$*" in
  *'config --environment') printf 'ENVIRONMENT=production\\nJUENA_PUBLIC_URL=%s\\n' "${TEST_PUBLIC_URL:-https://juena.example}" ;;
  'volume ls '*) printf '%b' "${TEST_VOLUMES:-}" ;;
esac
''')
    (tmp_path / "bin/id").write_text(f"#!/bin/sh\necho {0 if root else 1000}\n")
    (tmp_path / "bin/id").chmod(0o755)
    return env


def _langfuse_run(tmp_path: Path, env: dict, *args: str):
    result = subprocess.run([str(tmp_path / "juena"), "prod", *args], cwd="/",
                            env=env, capture_output=True, text=True, check=False)
    log = tmp_path / "commands"
    return result, (log.read_text() if log.exists() else "")


def _env_values(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if line and not line.startswith("#"))


@pytest.mark.parametrize("command", [["langfuse-setup", "admin@fz-juelich.de"], ["langfuse-up"],
                                     ["langfuse-down"], ["langfuse-status"]])
def test_langfuse_commands_are_for_root_only(tmp_path: Path, command: list[str]) -> None:
    env = _langfuse_launcher(tmp_path, root=False)
    result, commands = _langfuse_run(tmp_path, env, *command)

    assert result.returncode != 0
    assert f"sudo ./juena prod {command[0]}" in result.stderr
    assert commands == ""


def test_setup_writes_the_secrets_once_and_shows_only_the_login(tmp_path: Path) -> None:
    env = _langfuse_launcher(tmp_path)
    result, _ = _langfuse_run(tmp_path, env, "langfuse-setup", "admin@fz-juelich.de")

    assert result.returncode == 0, result.stderr
    langfuse = tmp_path / "langfuse.env"
    assert langfuse.stat().st_mode & 0o777 == 0o600
    secrets = _env_values(langfuse)
    assert secrets["LANGFUSE_NEXTAUTH_URL"] == "https://juena.example:8443"
    assert secrets["LANGFUSE_INIT_USER_EMAIL"] == "admin@fz-juelich.de"
    app = _env_values(tmp_path / "server.env")
    assert app["POSTGRES_PASSWORD"] == "test", "the rest of the app's settings stays"
    assert app["LANGFUSE_BASE_URL"] == "'http://langfuse-web:3000'"
    assert app["LANGFUSE_PUBLIC_KEY"] == f"'{secrets['LANGFUSE_INIT_PROJECT_PUBLIC_KEY']}'"
    assert app["LANGFUSE_SECRET_KEY"] == f"'{secrets['LANGFUSE_INIT_PROJECT_SECRET_KEY']}'"
    assert re.fullmatch(r"'[0-9a-f]{64}'", app["LANGFUSE_PSEUDONYM_KEY"])
    assert "LANGFUSE_TRACING" not in app, "tracing stays off until the admin turns it on"
    (backup,) = tmp_path.glob("server.env.before-langfuse.*")
    assert backup.read_text() == "POSTGRES_PASSWORD=test\nRAG_POSTGRES_PASSWORD=test\n"

    shown = result.stdout + result.stderr
    assert secrets["LANGFUSE_INIT_USER_PASSWORD"] in shown
    for name, value in {**secrets, "LANGFUSE_PSEUDONYM_KEY": app["LANGFUSE_PSEUDONYM_KEY"].strip("'")}.items():
        if name not in ("LANGFUSE_INIT_USER_PASSWORD", "LANGFUSE_INIT_USER_EMAIL",
                        "LANGFUSE_NEXTAUTH_URL", "LANGFUSE_AUTH_DISABLE_SIGNUP",
                        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY"):
            assert value not in shown, name


@pytest.mark.parametrize("existing", ["env-file", "volumes"])
def test_setup_refuses_an_existing_installation(tmp_path: Path, existing: str) -> None:
    env = _langfuse_launcher(tmp_path)
    if existing == "env-file":
        (tmp_path / "langfuse.env").write_text("LANGFUSE_SALT=kept\n")
    else:
        env["TEST_VOLUMES"] = "juena-langfuse-prod-postgres\\n"
    result, _ = _langfuse_run(tmp_path, env, "langfuse-setup", "admin@fz-juelich.de")

    assert result.returncode != 0
    assert "refusing" in result.stderr
    assert (tmp_path / "server.env").read_text() == "POSTGRES_PASSWORD=test\nRAG_POSTGRES_PASSWORD=test\n"
    if existing == "env-file":
        assert (tmp_path / "langfuse.env").read_text() == "LANGFUSE_SALT=kept\n"
    else:
        assert not (tmp_path / "langfuse.env").exists()


@pytest.mark.parametrize(("email", "public_url"), [("not-an-email", "https://juena.example"),
                                                   ("admin@fz-juelich.de", "http://juena.example")])
def test_setup_needs_an_email_and_https(tmp_path: Path, email: str, public_url: str) -> None:
    env = _langfuse_launcher(tmp_path)
    env["TEST_PUBLIC_URL"] = public_url
    result, _ = _langfuse_run(tmp_path, env, "langfuse-setup", email)

    assert result.returncode != 0
    assert not (tmp_path / "langfuse.env").exists()


def test_langfuse_refuses_development_values(tmp_path: Path) -> None:
    env = _langfuse_launcher(tmp_path)
    (tmp_path / "langfuse.env").write_text("LANGFUSE_NEXTAUTH_SECRET=juena-development-only\n")
    result, commands = _langfuse_run(tmp_path, env, "langfuse-up")

    assert result.returncode != 0
    assert "development values" in result.stderr
    assert " up " not in commands


def test_langfuse_up_and_down_use_production_and_keep_its_data(tmp_path: Path) -> None:
    env = _langfuse_launcher(tmp_path)
    (tmp_path / "langfuse.env").write_text("LANGFUSE_NEXTAUTH_URL=https://juena.example:8443\n")
    project = (f"compose -p juena-langfuse-prod -f deploy/langfuse/production.compose.yml"
               f" --env-file {tmp_path / 'langfuse.env'}")

    result, commands = _langfuse_run(tmp_path, env, "langfuse-up")
    assert result.returncode == 0, result.stderr
    assert "network inspect juena-tracing-prod" in commands.splitlines()
    assert f"{project} up -d --wait --wait-timeout 600" in commands.splitlines()
    assert "https://juena.example:8443/" in result.stdout

    result, commands = _langfuse_run(tmp_path, env, "langfuse-down")
    assert result.returncode == 0, result.stderr
    assert commands.splitlines()[-1] == f"{project} down"


@pytest.mark.parametrize("shared", [False, True], ids=["standalone", "shared"])
def test_prod_up_prepares_the_production_tracing_network(tmp_path: Path, shared: bool) -> None:
    env = _production_launcher(tmp_path, shared=shared)
    result, commands = _production_run(tmp_path, env, "prod", "up")

    assert result.returncode == 0, result.stderr
    assert "network inspect juena-tracing-prod" in commands
    assert "network inspect juena-tracing" not in commands
    gateway_overlay = any("-f deploy/langfuse/gateway.compose.yml" in line for line in commands)
    assert gateway_overlay is not shared
