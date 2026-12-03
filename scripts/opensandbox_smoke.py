# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "opensandbox==1.3.0", "opensandbox-server==1.3.0", "tomli-w==1.2.0",
#   "langchain-sandbox-opensandbox==0.1.2", "deepagents==0.7.14", "langchain==1.4.0",
# ]
# ///
"""Exercise upstream OpenSandbox on a local Docker engine with a synthetic dataset."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import secrets
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.error import URLError
from urllib.request import urlopen

import tomli_w
from langchain_opensandbox import OpenSandboxBackend
from opensandbox import SandboxSync
from opensandbox.config import ConnectionConfigSync
from opensandbox.models.execd import RunCommandOpts
from opensandbox.models.sandboxes import Host, NetworkPolicy, Volume


CALCULATION = """\
import os, socket, sys
from pathlib import Path
import numpy as np

inputs = Path("/inputs")
assert os.getuid() != 0, "workload must run as non-root"
assert sorted(p.name for p in inputs.iterdir()) == ["selected.csv"]
assert os.statvfs(inputs).f_flag & os.ST_RDONLY, "kernel mount must be read-only"
assert not Path(sys.argv[1]).exists(), "unselected host input is visible"
assert not Path("/var/run/docker.sock").exists()
assert not os.getenv("OPENSANDBOX_SERVER_API_KEY")
with socket.socket() as probe:
    probe.settimeout(2)
    assert probe.connect_ex(("1.1.1.1", 443)) != 0, "unexpected external connection"
values = np.loadtxt(inputs / "selected.csv")
Path("/tmp/mean.txt").write_text(f"{values.mean():.1f}\\n")
print("uid", os.getuid())
"""


@contextmanager
def lifecycle_server(config: Path, domain: str, key: str):
    server = subprocess.Popen(
        [str(Path(sys.executable).with_name("opensandbox-server")), "--config", str(config)],
        env={**os.environ, "OPENSANDBOX_SERVER_API_KEY": key},
        cwd=config.parent,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"OpenSandbox server exited with status {server.returncode}")
            try:
                with urlopen(f"http://{domain}/health", timeout=1) as response:
                    if json.load(response)["status"] == "healthy":
                        break
            except URLError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("OpenSandbox server did not become ready")
            time.sleep(0.25)
        yield
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def run_trial(root: Path, image: str) -> None:
    selected = root / "selected"
    selected.mkdir()
    selected.chmod(0o755)
    original = b"1\n3\n5\n"
    (selected / "selected.csv").write_bytes(original)
    (selected / "selected.csv").chmod(0o644)
    (root / "unselected.csv").write_text("outside selection\n")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    domain = f"127.0.0.1:{port}"
    key = secrets.token_urlsafe(32)
    config = root / "server.toml"
    profile = Path(__file__).resolve().parents[1] / "deploy/opensandbox/local.toml"
    settings = tomllib.loads(profile.read_text())
    settings["server"]["port"] = port
    settings["storage"]["allowed_host_paths"] = [str(selected)]
    settings["store"] = {"path": str(root / "server.db")}
    config.write_text(tomli_w.dumps(settings))
    connection = ConnectionConfigSync(domain=domain, protocol="http", api_key=key)
    started = time.monotonic()
    with ExitStack() as servers:
        servers.enter_context(lifecycle_server(config, domain, key))
        sandbox = SandboxSync.create(
            image, entrypoint=["sleep", "180"], timeout=timedelta(seconds=180),
            ready_timeout=timedelta(seconds=90), resource={"cpu": "1", "memory": "1Gi"},
            connection_config=connection,
            network_policy=NetworkPolicy(default_action="deny", egress=[]),
            volumes=[Volume(name="inputs", host=Host(path=str(selected)), mount_path="/inputs", read_only=True)],
        )
        try:
            backend = OpenSandboxBackend(sandbox=sandbox, timeout=15)
            result = backend.execute(shlex.join(["python", "-c", CALCULATION, str(root / "unselected.csv")]))
            if result.exit_code != 0:
                raise RuntimeError(f"Calculation failed: {result.output}")
            (output,) = backend.download_files(["/tmp/mean.txt"])
            if output.error or output.content != b"3.0\n":
                raise RuntimeError("Downloaded result differs from the expected mean")
            print(f"Server start to result download: {time.monotonic() - started:.2f} seconds", flush=True)
            if (selected / "selected.csv").read_bytes() != original:
                raise RuntimeError("Selected source changed")
            # A control-plane restart leaves the workload running. Recover it by
            # ID, then exercise the upstream command cancellation API.
            job = sandbox.commands.run("sleep 90", opts=RunCommandOpts(background=True))
            if not job.id or not sandbox.commands.get_command_status(job.id).running:
                raise RuntimeError("Background command did not start")
            servers.close()
            servers.enter_context(lifecycle_server(config, domain, key))
            recovered = SandboxSync.connect(sandbox.id, connection_config=connection)
            try:
                if not recovered.commands.get_command_status(job.id).running:
                    raise RuntimeError("Running command was lost across control-plane restart")
                recovered.commands.interrupt(job.id)
                deadline = time.monotonic() + 10
                while recovered.commands.get_command_status(job.id).running is not False:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("OpenSandbox did not stop the command")
                    time.sleep(0.1)
            finally:
                recovered.close()
        finally:
            sandbox.destroy()
    print("OpenSandbox trial passed: read-only selection, non-root calculation, blocked external probe, result download, restart, cancellation and teardown.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="juena-sandbox:latest", help="Local non-root scientific image with NumPy")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="juena-opensandbox-") as directory:
        run_trial(Path(directory).resolve(), args.image)
