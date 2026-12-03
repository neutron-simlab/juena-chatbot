#!/usr/bin/env bash
# Executed by the system service before it opens any listeners.
set -euo pipefail
# The API's bridge belongs to host Docker. The parent systemd service uses
# the rootless Podman socket only for OpenSandbox workloads.
unset DOCKER_CONTEXT
export DOCKER_HOST=unix:///var/run/docker.sock
if ! docker network inspect juena-analysis >/dev/null 2>&1; then
    docker network create --internal --subnet=172.30.94.0/29 --gateway=172.30.94.1 \
        --opt com.docker.network.bridge.name=juena-analysis juena-analysis >/dev/null
fi
docker network inspect juena-analysis | python3 -c '
import json, sys
n, = json.load(sys.stdin)
assert n["Internal"] and n["Driver"] == "bridge"
assert n["Options"]["com.docker.network.bridge.name"] == "juena-analysis"
assert n["IPAM"]["Config"][0]["Gateway"] == "172.30.94.1"
'
# The provider allocates execd ports dynamically. Restrict its entire dedicated
# address on ingress, including packets from other bridges and physical NICs.
nft list table inet juena_analysis >/dev/null 2>&1 || nft add table inet juena_analysis
service_uid=$(id -u juena-osb)
nft -f - <<RULES
flush table inet juena_analysis
table inet juena_analysis {
  set preflight { type ipv4_addr; flags timeout; }
  chain output {
    type filter hook output priority -10; policy accept;
    ip daddr 172.30.94.1 meta skuid != { 0, $service_uid } drop
  }
  chain input {
    type filter hook input priority -10; policy accept;
    ip daddr 172.30.94.1 iifname "juena-analysis" ip saddr 172.30.94.2 accept
    ip daddr 172.30.94.1 iifname "juena-analysis" ip saddr @preflight accept
    ip daddr 172.30.94.1 iifname "lo" accept
    ip daddr 172.30.94.1 drop
  }
}
RULES
