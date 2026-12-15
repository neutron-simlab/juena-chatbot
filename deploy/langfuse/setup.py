"""Install production Langfuse credentials and the matching chatbot settings."""
import fcntl
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent


def read_settings(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if line and not line.startswith("#") and "=" in line)


def check_secrets(path):
    development = read_settings(HERE / "env.example")
    secret_suffixes = ("_PASSWORD", "_SECRET", "_SALT", "_ENCRYPTION_KEY", "_PUBLIC_KEY", "_SECRET_KEY")
    known = {value for key, value in development.items() if key.endswith(secret_suffixes)}
    for key, value in read_settings(path).items():
        if key.strip().endswith(secret_suffixes) and value.strip().strip("'\"") in known:
            sys.exit(f"development values in: {key}")


def setup(app, target, email, public_url, port):
    host = urlsplit(public_url).hostname
    if not public_url.startswith("https://") or not host:
        sys.exit("langfuse-setup requires an HTTPS JUENA_PUBLIC_URL")
    if not re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z0-9-]+", email):
        sys.exit("give the administrator's email address")
    url = f"https://{'[' + host + ']' if ':' in host else host}:{port}"
    os.umask(0o077)
    pending = target.with_name(target.name + ".pending")
    with target.with_name(target.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            sys.exit(f"refusing: {target} already exists")
        volumes = subprocess.check_output(["docker", "volume", "ls", "-q", "--filter",
                                           "name=juena-langfuse-prod-"], text=True)
        if volumes.strip():
            sys.exit("refusing: existing production Langfuse volumes need their original credentials")
        with tempfile.TemporaryDirectory(dir=target.parent) as lf_tmp, tempfile.TemporaryDirectory(dir=app.parent) as app_tmp:
            candidate = Path(lf_tmp) / "langfuse.env"
            updated = Path(app_tmp) / "juena.env"
            if pending.exists():
                settings = read_settings(pending)
                if settings["LANGFUSE_INIT_USER_EMAIL"] != email or settings["LANGFUSE_NEXTAUTH_URL"] != url:
                    sys.exit("resume the interrupted setup with its original admin email and URL")
                shutil.copyfile(pending, candidate)
            else:
                settings = {
                    "LANGFUSE_NEXTAUTH_URL": url,
                    "LANGFUSE_NEXTAUTH_SECRET": secrets.token_urlsafe(32),
                    "LANGFUSE_SALT": secrets.token_urlsafe(32),
                    "LANGFUSE_ENCRYPTION_KEY": secrets.token_hex(32),
                    "LANGFUSE_POSTGRES_PASSWORD": secrets.token_hex(24),
                    "LANGFUSE_CLICKHOUSE_PASSWORD": secrets.token_hex(24),
                    "LANGFUSE_REDIS_PASSWORD": secrets.token_hex(24),
                    "LANGFUSE_MINIO_PASSWORD": secrets.token_hex(24),
                    "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": f"pk-lf-{uuid.uuid4()}",
                    "LANGFUSE_INIT_PROJECT_SECRET_KEY": f"sk-lf-{uuid.uuid4()}",
                    "LANGFUSE_INIT_USER_EMAIL": email,
                    "LANGFUSE_INIT_USER_PASSWORD": secrets.token_urlsafe(18),
                }
                candidate.write_text("".join(f"{key}={value}\n" for key, value in settings.items()))
            check_secrets(candidate)
            changes = {
                "LANGFUSE_BASE_URL": "http://langfuse-web:3000",
                "LANGFUSE_PUBLIC_KEY": settings["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"],
                "LANGFUSE_SECRET_KEY": settings["LANGFUSE_INIT_PROJECT_SECRET_KEY"],
            }
            # Read the effective key after taking the lock. Another setup may
            # have installed the chatbot file and stopped before the final rename.
            resolved = subprocess.check_output(
                [HERE.parents[1] / "juena", "prod", "config", "--environment"],
                env={**os.environ, "PROD_ENV_FILE": str(app)}, text=True,
            )
            existing_key = next((line.partition("=")[2] for line in resolved.splitlines()
                                 if line.startswith("LANGFUSE_PSEUDONYM_KEY=")), "")
            if len(existing_key) < 32:
                changes["LANGFUSE_PSEUDONYM_KEY"] = secrets.token_hex(32)
            elif "LANGFUSE_PSEUDONYM_KEY" in os.environ:
                # A shell override must also survive the next deployment.
                changes["LANGFUSE_PSEUDONYM_KEY"] = existing_key

            # Leave other assignments (including a valid key in the file) in their original quoting.
            kept = []
            for line in app.read_text().splitlines(keepends=True):
                assignment = re.match(r"^\s*(?:export\s+)?(\w+)\s*=", line)
                if not assignment or assignment[1] not in changes:
                    kept.append(line)
            text = "".join(kept).rstrip("\n") + "\n"
            for name, value in changes.items():
                quoted = json.dumps(value, ensure_ascii=False).replace("$", "$$")
                text += f"{name}={quoted}\n"
            updated.write_text(text)
            subprocess.run([HERE.parents[1] / "juena", "prod", "config"], check=True, env={
                **os.environ, "PROD_ENV_FILE": str(updated), "PROD_LANGFUSE_ENV_FILE": str(candidate)})
            subprocess.run(["docker", "compose", "-p", "juena-langfuse-prod", "-f", HERE / "production.compose.yml",
                            "--env-file", candidate, "config", "--quiet"], check=True)
            if not pending.exists():
                with tempfile.NamedTemporaryFile(prefix=app.name + ".before-langfuse.", dir=app.parent, delete=False) as backup:
                    shutil.copyfile(app, backup.name)
                candidate.replace(pending)
            # Only the final name enables the gateway and permits langfuse-up.
            # A retry after either of the preceding writes reuses the pending key pair.
            updated.replace(app)
            pending.replace(target)
    print(f"Langfuse administrator: {email}. Read LANGFUSE_INIT_USER_PASSWORD in {target} as root.")
    print(f"UI: {url}/. Next: sudo ./juena prod langfuse-up, then sudo ./juena prod up.")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check_secrets(Path(sys.argv[2]))
    else:
        setup(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
