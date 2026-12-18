#!/usr/bin/env bash
# Sourced by ./juena on a Linux systemd host.
production_sandbox_installed() {
    [ "$(production_setting OPENSANDBOX_DOMAIN)" = "172.30.94.1:8091" ] &&
        systemctl is-active --quiet juena-opensandbox.service
}

production_sandbox_check() {
    "${COMPOSE_PROD[@]}" exec -T juena-chatbot python -m juena.deployment.sandbox_check
}

analysis_user() {
    local analysis_uid
    analysis_uid="$(id -u juena-osb)"
    (cd / && runuser -u juena-osb -- env XDG_RUNTIME_DIR="/run/user/$analysis_uid" \
        DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$analysis_uid/bus" "$@")
}

setup_production_sandbox() {
    [ "$(id -u)" -eq 0 ] || die "run sandbox-setup with sudo"
    [ "$(uname -s)" = Linux ] && [ -f /sys/fs/cgroup/cgroup.controllers ] || die "Linux with cgroup v2 is required"
    local base=/var/lib/juena-opensandbox conf=/etc/juena-opensandbox runtime mount_unit image_tag key_file
    local bytes slots timeout uid_num revision candidate count
    runtime="$base/runtime"
    bytes="$(production_setting SANDBOX_WORKSPACE_LIMIT_BYTES 5368709120)"
    slots="$(production_setting SANDBOX_CONCURRENCY 1)"
    timeout="$(production_setting SANDBOX_EXECUTION_TIMEOUT_SECONDS 600)"
    [[ "$bytes" =~ ^[1-9][0-9]*$ && "$slots" =~ ^[1-9][0-9]*$ && "$timeout" =~ ^[1-9][0-9]*$ ]] || die "invalid runtime limits"
    [ ! -L "$PROD_ENV_FILE" ] && [ ! -L "$base" ] && [ ! -L "$conf" ] || die "unexpected symlink in installation paths"
    if production_sandbox_installed; then
        count="$("${COMPOSE_PROD[@]}" exec -T juena-chatbot python -c 'from juena.core.config import _active_execution_workspaces; print(len(_active_execution_workspaces()))' | tail -1)"
        [ "$count" = 0 ] || die "wait for active analyses to finish before upgrading"
    fi
    if ! command -v podman >/dev/null || ! command -v nft >/dev/null || ! command -v newuidmap >/dev/null || ! command -v crun >/dev/null || ! python3 -c 'import ensurepip' 2>/dev/null; then
        apt-get update
        apt-get install -y podman crun uidmap dbus-user-session slirp4netns fuse-overlayfs nftables python3-venv e2fsprogs
    fi
    install -d -m 0755 "$base" "$runtime" "$conf"
    if ! id juena-osb >/dev/null 2>&1; then useradd --create-home --home-dir "$base/home" --shell /bin/bash juena-osb; fi
    [ "$(getent passwd juena-osb | cut -d: -f6)" = "$base/home" ] || die "unexpected service account home"
    for mapping in /etc/subuid /etc/subgid; do
        awk -F: '$1=="juena-osb" && $3>=65536 {ok=1} END{exit !ok}' "$mapping" || die "juena-osb requires a subordinate ID range"
    done
    # Reserve the space up front. Only format a newly allocated temporary file.
    # An existing runtime filesystem is never resized or reformatted by setup.
    if [ ! -e "$base/runtime.ext4" ]; then
        local fresh
        fresh="$(mktemp "$base/runtime.XXXXXX")"
        if ! fallocate -l "$bytes" "$fresh" || ! mkfs.ext4 -q -F -m 0 -N 120000 "$fresh"; then
            unlink "$fresh"
            die "could not allocate the bounded sandbox filesystem"
        fi
        mv -T --no-clobber "$fresh" "$base/runtime.ext4"
    fi
    [ "$(stat -c %s "$base/runtime.ext4")" = "$bytes" ] || die "runtime filesystem size differs from configured limit"
    mount_unit="$(systemd-escape --path --suffix=mount "$runtime")"
    cat > "/etc/systemd/system/$mount_unit" <<UNIT
[Unit]
Description=Bounded storage for JüNA OpenSandbox
[Mount]
What=$base/runtime.ext4
Where=$runtime
Type=ext4
Options=loop,nodev,nosuid
[Install]
WantedBy=multi-user.target
UNIT
    systemctl daemon-reload
    systemctl enable --now "$mount_unit"
    # ext4 rounds inode counts to allocation groups; verify the formatted result.
    python3 -c 'import os,sys; s=os.statvfs(sys.argv[1]); assert 0 < s.f_files <= 131072 and 0 < s.f_blocks*s.f_frsize <= int(sys.argv[2])' "$runtime" "$bytes" || die "runtime filesystem exceeds its budget"
    install -d -o juena-osb -g juena-osb -m 0700 "$runtime/containers" "$runtime/state" "$runtime/tmp"
    install -d -o root -g juena-osb -m 2750 "$runtime/selected"
    if command -v selinuxenabled >/dev/null && selinuxenabled; then
        chcon -t container_file_t "$runtime/selected"
    fi
    analysis_user install -d -m 0700 "$base/home/.config/containers"
    uid_num="$(id -u juena-osb)"
    analysis_user tee "$base/home/.config/containers/storage.conf" >/dev/null <<STORAGE
[storage]
driver="overlay"
graphroot="$runtime/containers"
runroot="/run/user/$uid_num/containers"
STORAGE
    loginctl enable-linger juena-osb
    systemctl start "user@$uid_num.service"
    analysis_user systemctl --user enable --now podman.socket
    [ "$(analysis_user podman info --format '{{.Host.Security.Rootless}} {{.Store.GraphRoot}}')" = "true $runtime/containers" ] || die "rootless graph storage is not on the bounded filesystem"
    install -m 0755 "$REPO_ROOT/deploy/opensandbox/network.sh" "$conf/network.sh"
    "$conf/network.sh"
    if [ ! -x "$base/home/venv/bin/python" ]; then analysis_user python3 -m venv "$base/home/venv"; fi
    analysis_user "$base/home/venv/bin/python" -m pip install --disable-pip-version-check 'opensandbox-server==1.3.0'
    docker build -f "$REPO_ROOT/deploy/sandbox/Dockerfile" -t juena-osb-science:build "$REPO_ROOT"
    revision="$(docker image inspect --format '{{.Id}}' juena-osb-science:build)"
    image_tag="localhost/juena-analysis:${revision#sha256:}"
    docker save juena-osb-science:build | analysis_user podman load
    analysis_user podman tag "$revision" "$image_tag"
    analysis_user podman pull docker.io/opensandbox/execd:v1.1.0
    analysis_user podman pull docker.io/opensandbox/egress:v1.1.7
    sed -e 's/127\.0\.0\.1/172.30.94.1/g' -e '/^port = /a eip = "172.30.94.1"' \
        -e "s/max_sandbox_timeout_seconds = 180/max_sandbox_timeout_seconds = $((timeout + 120))/" \
        -e "s|/var/lib/juena-opensandbox/selected|$runtime/selected|" \
        "$REPO_ROOT/deploy/opensandbox/local.toml" > "$conf/server.toml"
    printf '\n[store]\npath="%s/state/server.db"\n' "$runtime" >> "$conf/server.toml"
    key_file="$conf/service.env"
    if [ ! -f "$key_file" ]; then
        (umask 077; printf 'OPENSANDBOX_SERVER_API_KEY=%s\n' "$(openssl rand -hex 32)" > "$key_file")
    fi
    cat > /etc/systemd/system/juena-opensandbox.service <<UNIT
[Unit]
Description=JüNA private OpenSandbox service
Requires=docker.service $mount_unit user@$uid_num.service
After=docker.service $mount_unit user@$uid_num.service
[Service]
User=juena-osb
WorkingDirectory=$runtime/state
EnvironmentFile=$key_file
Environment=DOCKER_HOST=unix:///run/user/$uid_num/podman/podman.sock
Environment=TMPDIR=$runtime/tmp
ExecStartPre=+$conf/network.sh
ExecStart=$base/home/venv/bin/opensandbox-server --config $conf/server.toml
Restart=on-failure
UMask=0077
[Install]
WantedBy=multi-user.target
UNIT
    systemctl daemon-reload
    systemctl enable juena-opensandbox.service
    systemctl restart juena-opensandbox.service
    # Test the candidate without replacing the serving API or its environment.
    candidate="$(mktemp "$PROD_ENV_FILE.osb.XXXXXX")"
    python3 - "$PROD_ENV_FILE" "$candidate" "$key_file" "$image_tag" "$runtime/selected" <<'PY'
from pathlib import Path
import sys
old, new, secret, image, staging = sys.argv[1:]
values = dict(SANDBOX_ENABLED="true", OPENSANDBOX_DOMAIN="172.30.94.1:8091",
              OPENSANDBOX_API_KEY=Path(secret).read_text().strip().split("=", 1)[1],
              OPENSANDBOX_IMAGE=image, OPENSANDBOX_HOST_STAGING_ROOT=staging)
lines = [line for line in Path(old).read_text().splitlines() if line.removeprefix("export ").partition("=")[0].strip() not in values]
Path(new).write_text("\n".join(lines + [f"{k}={v}" for k,v in values.items()]) + "\n")
PY
    if ! (
        export PROD_ENV_FILE="$candidate" JUENA_IMAGE=juena-chatbot:opensandbox-preflight
        configure_production_compose
        COMPOSE_PROD+=(-f deploy/opensandbox/preflight.yml)
        "${COMPOSE_PROD[@]}" build juena-chatbot || exit 1
        nft add element inet juena_analysis preflight '{ 172.30.94.3 timeout 10m }' || exit 1
        trap 'nft delete element inet juena_analysis preflight "{ 172.30.94.3 }" 2>/dev/null || true' EXIT
        "${COMPOSE_PROD[@]}" run --rm --no-deps --entrypoint python juena-chatbot -m juena.deployment.sandbox_check --prepare
    ); then
        unlink "$candidate"
        die "OpenSandbox preflight failed. The serving API and its environment were preserved."
    fi
    mv -T "$candidate" "$PROD_ENV_FILE.opensandbox-ready"
    echo "Selected-file comparison passed. Candidate environment: $PROD_ENV_FILE.opensandbox-ready"
    echo "Use the cutover and rollback commands in deploy/sandbox/SANDBOX.md."
}
