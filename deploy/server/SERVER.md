# Linux development server

This deployment targets a full Linux VM on Proxmox, Docker Engine with Compose
2.20+ (2.24.4+ for the shared overlay), and an optional OpenSandbox service using rootless
Podman. Only the chatbot repository is cloned. `uv.lock` fixes the published
core/RAG revisions; Docker builds core's Files frontend with Node.js 24.

Choose a standalone gateway for a dedicated JüNA host, or follow
[SHARED-PROXY.md](../shared-proxy/SHARED-PROXY.md) when sharing HTTPS with another application.
Production commands always build the checkout containing the invoked launcher.

Even a development server with real users runs with `ENVIRONMENT=production`
and IFFLogin authentication. The value must be exactly `production` or
`development`; anything else, including a trailing space, stops the application
at startup instead of silently selecting development mode. Use `./juena prod ...` and the installed
`/etc/juena/juena.env`; `.env` and commands without `prod` are for local
workstations. See [troubleshooting](TROUBLESHOOTING.md) for known failures and
[deployment records](BUILD-RECORD.md) for what to record at each installation.
Keep site-specific hostnames, paths, capacity and acceptance evidence in ignored
`DOCS/`, outside the reusable runbooks and templates.

SAML validation, repository discovery and sandbox execution use the same
application code in both deployments. Only gateway selection and routing
differ. The PySAML2 callback fix requires a signed Response and verifies any
additional Assertion signature; that policy depends on the IdP, not nginx.

On a new dedicated server, the absence of `/etc/juena-edge` automatically
selects the standalone gateway. To select it explicitly, use the launcher
option on each production command, for example:

```bash
sudo env PROD_PROXY_MODE=standalone ./juena prod up
sudo env PROD_PROXY_MODE=standalone ./juena prod sandbox-setup
```

Use these examples on a dedicated server. Do not start a second gateway on
port 443 when an existing shared gateway owns it. `PROD_PROXY_MODE` is a launcher
environment option. After sandbox setup passes, apply the candidate environment
and run the deployment checks in [the cutover guide](../sandbox/SANDBOX.md#cutover-and-rollback).
Keep the same proxy mode for those commands.

For a different public hostname, update `JUENA_PUBLIC_URL`, `UI_PUBLIC_URL`
and the `SAML_SP_*` entity/endpoint URLs in the installed production environment,
install a matching TLS certificate, and coordinate the new SP metadata with
IFFLogin. No SAML code changes are needed for the new gateway or hostname.

```text
Browser (institute/VPN) → gateway :443 → chatbot :9501 (UI), :8080 (API/SAML)
                                          ├→ postgres :5432
                                          └→ juena-rag :8100 → rag-db :5432
Gateway: / → React page (API), /classic/ → Streamlit
Chatbot API → private bridge → OpenSandbox → rootless Podman workloads
```

All Compose services share a private project network. RAG, UI and API have no
published server ports. Production Postgres is accessible on the project network.
The development overlay publishes loopback UI/API/RAG ports; do not load it on
the shared server. No Docker or Podman socket is mounted into the application.

## Prepare the VM

Install Docker Engine, its Compose plugin and Git. The application build
provides Python, uv and Node.js. Use cgroup v2 with memory/CPU delegation.
The production sandbox setup below installs rootless Podman, its prerequisites,
and a dedicated unprivileged `juena-osb` account with subordinate UID/GID
ranges and lingering. It does not give that account Docker-group membership.

Choose one checkout for deployment, for example `/opt/juena/juena-chatbot`.
The launcher does not copy source to another directory. As administrator, create:

```bash
sudo install -d -m 0700 /etc/juena /etc/juena/saml /etc/juena/tls
sudo install -d -m 0700 /var/lib/juena-sandbox
sudo install -d -m 2770 /var/lib/juena-sandbox/workspaces
sudo install -m 0600 deploy/server/server.env.example /etc/juena/juena.env
```

The application owns the workspace. OpenSandbox receives copies of each analysis's inputs in a separate staging directory.
These commands initialize a new host. Do not overwrite an existing environment
with the example file or reset an installed worker's directory permissions.

For per-user credentials and upgrades, follow [personal API keys](../sign-in/PERSONAL-API-KEYS.md).

Edit `/etc/juena/juena.env`. Replace all `CHANGE_ME` values. Use distinct random
hex passwords (`openssl rand -hex 32`) for the databases and a separate stable
filesystem identity secret. These passwords appear in connection URLs, so hex
avoids URI escaping mistakes. Keep the identity secret and workspace path stable
across upgrades. Never use the development bypass on this server.

The `gateway` container supplies HTTPS for JueNA. In the server environment,
`JUENA_TLS_DIR=/etc/juena/tls` selects the host certificate directory. Compose
mounts it read-only into nginx:

```yaml
- ${JUENA_TLS_DIR:-./.tls}:/etc/nginx/tls:ro
```

`deploy/server/nginx.conf` also sends browser security headers with every response.
One of them, `Strict-Transport-Security`, makes browsers refuse plain HTTP and
certificate warnings for this host name for a year, so renew the certificate
before it expires: users cannot click past an expired one.

Place these PEM files in that directory:

| Host file | Purpose / format |
| --- | --- |
| `/etc/juena/tls/fullchain.pem` | Server certificate first, followed by intermediate CA certificates in issuer order |
| `/etc/juena/tls/privkey.pem` | Matching private key; protect it with mode 0600 and keep it readable by nginx's master process |

The certificate must cover the actual development hostname. The configured
container filenames are fixed in `deploy/server/nginx.conf`:

```nginx
listen 443 ssl;
ssl_certificate /etc/nginx/tls/fullchain.pem;
ssl_certificate_key /etc/nginx/tls/privkey.pem;
```

The `server` Compose profile enables this gateway. JueNA uses nginx's TLS
configuration directly; eLabFTW's `DISABLE_HTTPS`, `TLS_CERT_PATH` and
`TLS_KEY_PATH` variables do not configure JueNA. Backend UI/API traffic remains
HTTP on the private Docker network. Keep HTTPS keys out of the repository and
separate from the SAML signing keypair below.

The default configuration expects a key loadable without an interactive prompt.
For a passphrase-protected key, place its passphrase on one line in a protected
`/etc/juena/tls/tls-password` file (mode 0600), and enable the documented line
in `deploy/server/nginx.conf`:

```nginx
ssl_password_file /etc/nginx/tls/tls-password;
```

That password file is included in the existing read-only directory mount; do
not put its contents in the Compose environment, Git or logs. See nginx's
[certificate chain format](https://nginx.org/en/docs/http/ngx_http_ssl_module.html#ssl_certificate)
and [encrypted key support](https://nginx.org/en/docs/http/ngx_http_ssl_module.html#ssl_password_file).

With the real certificate, key and server environment installed, validate the
gateway without publishing ports or starting application dependencies:

```bash
sudo docker compose -f docker-compose.yml --env-file /etc/juena/juena.env --profile server run --rm --no-deps gateway nginx -t
```

This checks nginx configuration/key loading, not browser trust or SAML acceptance.
After renewing files in the mounted directory, test and reload the running nginx
with the same Compose selection (`exec gateway nginx -t`, then
`exec gateway nginx -s reload`). If TLS must terminate at an institutional proxy,
agree that topology first and adapt the gateway and forwarded-header trust;
this template does not configure that alternative.

## Register SAML authentication

Follow [SAML-IFFLOGIN.md](../sign-in/SAML-IFFLOGIN.md) to agree the public URLs and access
scope, install a persistent SP keypair and independently confirmed IdP trust
certificate, export signed metadata and complete registration. The guide also
covers metadata publication before app startup and browser acceptance.

Keep the SP key stable across rebuilds and coordinate replacement with the
IdP. HTTPS credentials and the SAML signing pair have separate roles. The app
requires fresh, signed IdP metadata at startup and refreshes it periodically;
expired metadata blocks SAML operations. Do not copy a fingerprint, certificate
or registration status from another installation's history.

## Upgrade an existing repository index

Fresh installations can skip this step. For an existing RAG database with
only `sources` and `chunks`, pause imports and take a verified backup. Keep
`rag-db` running. Before the first `prod up` or `prod repos-ingest` with this
release, run the following from the updated chatbot checkout.

```bash
sudo ./juena prod rag-migrate-definitions
```

The maintenance job bypasses the startup schema check and reads the indexed
Git commits in the ingestion volume. It creates the table and fills it in one
transaction. If a clone or commit is missing, restore it in the `rag-repos`
volume and retry. A retry rebuilds the definitions from the same revisions.
The source rows, chunks and embeddings stay unchanged.

Check the reported counts, then use `sudo ./juena prod up` and
`sudo ./juena prod doctor`. Test a known definition and a semantic question
before resuming ingestion. Keep the previous image and database backup for
rollback. An older ingestion job will leave the new table out of date.

## Initialize and deploy

Run in the checkout, with permission to read `/etc/juena/juena.env` and use Docker:

```bash
sudo ./juena prod config
sudo ./juena prod repos-ingest jscatter
sudo ./juena prod up
sudo ./juena prod ps -a
sudo ./juena prod health
sudo ./juena prod doctor
```

`prod config` validates quietly by default; `--show` prints resolved settings,
including secrets. `prod repos-ingest` and `prod up` build the current source as
needed. Use `prod build` to build without starting services. `prod logs` follows
app logs, `prod logs juena-rag` follows retrieval logs, and `prod health` checks
public API/UI HTTPS. For history and errors across redeploys, see
[Logs and access](#logs-and-access). The earlier `prod-*` command names remain aliases.

When `/etc/juena-edge` exists, the launcher merges `docker-compose.shared.yml`,
keeps the standalone gateway disabled, waits for the app's health checks and
then activates the installed shared gateway configuration. `prod down` stops
the JueNA project and retains its volumes; eLabFTW and the shared gateway stay
running. See [SHARED-PROXY.md](../shared-proxy/SHARED-PROXY.md) for mode selection and recovery.

Ingestion uses the same image, `config/repositories.yaml`, and named clone cache.
It starts `rag-db` and `rag-init` automatically. Empty databases receive the pinned
RAG schema; existing ones are checked for required columns, indexes and embedding
width, without deleting or migrating data. Incompatible schemas stop deployment.
Chat schema setup remains the application's startup responsibility. For existing
chat databases, review schema changes before upgrading; startup is not a migration
system. Repeat ingestion with repository IDs, or omit IDs for the whole registry:

```bash
sudo ./juena prod repos-ingest jscatter --dry-run --limit 10
sudo ./juena prod repos-ingest datreat mdanse sasview sasmodels sasdata silx vitess
sudo ./juena prod doctor
```

The seven-ID example fills the remaining registry after the initial jscatter
ingest. `sudo ./juena prod repos-ingest` processes all eight configured entries
sequentially; unchanged revisions are skipped. Use `--force` after changing
chunking or file-selection settings without a new repository commit. Avoid
overlapping ingestion runs. Startup and `prod up` never index new content.
Re-ingest every two weeks, at least monthly, and after relevant upstream releases.

Dry runs clone and tokenize but do not embed/store. Normal runs send embedding
batches to Blablador, using `alias-qwen3-8b-embeddings` by default. Hugging Face
supplies tokenizer files for local token counting, not the embedding model or
an inference service. An anonymous-download warning needs no action if the
download succeeds. The running chatbot's repository clones are re-pinned after
ingestion. See [repository maintenance](../../HOW-TO-ADD-REPO.md) for details.

In `prod doctor`, compare every configured ID with `indexed` and its nonzero
chunk count. `cloned` only proves files are present. `needs_ingestion=false`
means at least one repository has chunks; it does **not** mean every configured
repository is indexed. A healthy RAG service can still have an incomplete corpus.

The bundled databases are new volumes. An old standalone RAG volume is not
automatically reused; export/restore a compatible corpus deliberately or re-ingest.
Never mount a PostgreSQL 16 data directory into PostgreSQL 18. The RAG PG18 volume
is mounted at `/var/lib/postgresql`, as required by the PG18 image layout.

## Install OpenSandbox

With the application running, install and check the candidate:

```bash
sudo ./juena prod sandbox-setup
```

The installer tests a disposable TIFF comparison before preparing the cutover environment. Follow the [OpenSandbox cutover and rollback procedure](../sandbox/SANDBOX.md#cutover-and-rollback), then verify the serving API:

```bash
sudo ./juena prod doctor
sudo ./juena prod sandbox-test
sudo ./juena prod sandbox-logs
```

## Routine updates and shutdown

For source or ordinary application-setting changes:

```bash
sudoedit /etc/juena/juena.env          # only if settings need changing
sudo ./juena prod config
sudo ./juena prod up
sudo ./juena prod health
sudo ./juena prod doctor
sudo ./juena prod sandbox-test        # when sandbox execution is enabled
```

`prod up` rebuilds the application and checks a selected-file analysis when execution is enabled. Drain analyses before maintenance. Run `prod sandbox-setup` to upgrade the OpenSandbox service or scientific image and verify the resulting candidate.

For a planned application stop, use `sudo ./juena prod down`. It preserves named volumes. The independently managed OpenSandbox service expires any abandoned environment.
In shared mode eLabFTW and the independent gateway continue running; in
standalone mode JueNA's gateway stops too. Use `sudo ./juena prod up` to resume.
A whole-VM shutdown also interrupts eLabFTW and every other service on that VM;
coordinate that separately. Avoid `down --volumes` on retained data.

## Administrators and email

JüNA can email its administrator when someone signs in for the first time and
when the server logs an error, and an administrator can send an announcement to
all users. Nobody is an administrator until you name one on the server. The
person signs in once, then:

```bash
sudo ./juena prod users            # find the person's id
sudo ./juena prod admin add <id>
sudo ./juena prod admin            # list the administrators
sudo ./juena prod admin remove <id>
```

After reloading the page, an administrator finds **Administration** in the
account menu at the bottom left. Enter the sender, which must end in
`@fz-juelich.de`, and the address that receives alerts, then choose **Save and
send a test email**. No email is sent before the settings are saved.

- **Port 25, no login.** `mail.fz-juelich.de` accepts email from the FZJ network
  without a user name on port 25. Port 587 refuses it without a login, which
  JüNA does not support. The connection is always encrypted.
- **"The mail server cannot be reached".** The server's firewall must allow
  outgoing connections to port 25 of the mail server.
- **Problem alerts** hold where the error happened, how often, and the request
  id, but no text a user wrote; `sudo ./juena prod errors` has the details. At
  most one is sent per hour, also when the app keeps restarting.
- **What cannot be reported.** JüNA sends these emails itself, so there is none
  when the server is off, the database is down, or the settings file is wrong.
  If the database comes back, the errors from that time are sent then.

## Logs and access

Every production container writes to the host's systemd journal under a fixed
tag ([deploy/logging/compose.yml](../logging/compose.yml)), so its history
survives `prod up` recreating it. Each line from the API ends with
`[req=… user=…]`: the request id the browser received as `X-Request-ID`, and
the signed-in user's id. The Streamlit UI shares the `juena-chatbot` tag and
the format, without a request id.

```bash
sudo ./juena prod errors                  # errors, tracebacks, model and tracing failures, gateway 5xx; last 24 h
sudo ./juena prod security                # sign-ins, refusals, new users, key changes; last 7 days
sudo ./juena prod journal juena-rag --since "2026-12-01 08:00"
sudo ./juena prod journal opensandbox
sudo ./juena prod users 20                # newest accounts: match a user id to a person
sudo ./juena prod logs                    # follow the running app
```

`prod journal` takes `juena-chatbot` (the default), `juena-rag`, `postgres`,
`rag-db`, `rag-init`, `rag-ingest`, `gateway`, `edge` or `opensandbox`.
journalctl options pass through, such as `--since`, `--until`, `-f` and
`-o json`; a `--grep` of your own replaces the command's filter. These
commands read the journal directly, so they also work while the app or its
Compose configuration is broken.

| Event | Logged when |
| --- | --- |
| `login.success user_id ip` | an IFFLogin sign-in is saved |
| `user.created user_id email` | someone signs in for the first time |
| `login.failed reason ip` | IFFLogin's answer is refused: `invalid_response`, `wrong_browser` (started in another browser) or `unknown_or_replayed` |
| `logout.local user_id`, `logout.idp revoked` | a user signs out, or IFFLogin ends sessions |
| `credential.saved`, `credential.deleted` `user_id service` | a personal key changes |
| `admin.mail_saved user_id`, `admin.announcement_sent user_id sent failed` | an administrator changes the mail settings or emails all users |
| `mail.failed subject` | an alert could not be sent; shown by `prod errors` |
| `session.refused_inactive user_id` | a deactivated account's session is still used |
| `login.dev_bypass user_id` | the development sign-in is used; never expected here |
| `model.call_failed operation error_class status` | a provider failure the user saw as a message |
| `request.failed method path` | an unhandled error; the 500 carries the same request id |
| `tracing.export_failed spans` | Langfuse missed runs; at most once a minute |

Prompts, answers, file contents, keys, cookies and SAML messages are not
logged; a second layer masks credentials that slip into a line. Production
tracebacks keep exception classes and code locations but not their messages.
Access lines, the gateway's and the API's, leave out the query string, which
can carry SAML messages and file names. Gateway lines hold the client address,
method, path, status and timing, without referrer or user agent. nginx quotes
the whole request line in its error lines, so JueNA's are discarded: a failed
request shows as a 5xx gateway line, which `prod errors` includes, and the
app's lines say why. Addresses are the gateway's
connecting peer: both gateways replace `X-Forwarded-For`, which the app trusts
(`FORWARDED_ALLOW_IPS=*`); keep it that way when changing a gateway.

| To investigate | Run |
| --- | --- |
| Repeated sign-in refusals | `sudo ./juena prod security --grep ' - juena\.security - .*login\.failed\b'` |
| Repeated provider failures for one account | `sudo ./juena prod errors --grep 'model.call_failed.*user=<id>'` |
| Who a new account is | `user.created` in `prod security`, then `prod users` |
| Key changes | the command below |
| One failed request | `sudo ./juena prod journal --grep <X-Request-ID>` |

A `--grep` of your own replaces the security-event filter, so keep the
`' - juena\.security - '` part: without it, the access lines of refused requests
to `/auth/me/credentials/…` match too. Only saved and deleted keys:

```bash
sudo ./juena prod security --grep ' - juena\.security - .*credential\.(saved|deleted)\b'
```

**Who can read logs.** Only administrators, through sudo: the journal commands
refuse other users, and each read is recorded (`journalctl _COMM=sudo`). Members of
`adm`, `systemd-journal` and, on some distributions, `wheel` can read the
journal without sudo, and `docker` membership is equivalent to root. Keep
human accounts out of these groups (Ubuntu adds the first user to `adm`;
coordinate with the VM owner) and check:

```bash
getent group adm systemd-journal wheel docker
sudo getfacl /var/log/journal/*
ls -l /var/run/docker.sock /etc/juena
```

**Retention.** Logs name users and addresses, so they are kept at most 30
days. The journal is shared by the whole host: agree the limits with the VM
owner, because they also shorten how long other services' logs are kept.
Measure the daily volume over a few days (`sudo journalctl --disk-usage`), set
`SystemMaxUse` in [deploy/logging/journald.conf](../logging/journald.conf) to
hold 30 days of everything, then install it:

```bash
sudo install -D -m 0644 deploy/logging/journald.conf /etc/systemd/journald.conf.d/juena.conf
sudo systemctl restart systemd-journald
systemd-analyze cat-config systemd/journald.conf
```

Reboot once and confirm `sudo journalctl --list-boots` shows the earlier boot.
If the size cap is reached first, the oldest entries go before 30 days.
Backups that include the journal keep it for their own retention period.

**First deployment with the journal.** Containers recreated by `prod up`
lose their earlier json-file logs. Save them first if you may need them. The
whole copy runs in one root shell, because a redirect outside it would be
opened by your own account, which cannot write to `/root`. The copies may
hold unredacted lines from before this logging, so the same shell installs a
timer that deletes them after 30 days, when the journal holds 30 days of its
own; the timer survives reboots. The shell stops at the first failure,
including a failed Docker lookup:

```bash
sudo sh -euc '
umask 077
dir=/root/pre-journald
all=$(docker ps -a --format "{{.Names}}")
names=$(printf "%s\n" "$all" | grep "^juena-" || true)
if [ -z "$names" ]; then
    echo "No previous JüNA containers; safe to continue."
    exit 0
fi
install -d -m 0700 "$dir"
for name in $names; do
    docker logs --timestamps "$name" > "$dir/$name.log" 2>&1 \
        || { echo "could not save $name; see $dir/$name.log" >&2; exit 1; }
    echo "$name: $(wc -l < "$dir/$name.log") lines"
done
expires=$(date -d "+30 days" +%F)
unit=/etc/systemd/system/juena-pre-journald-expiry
umask 022
printf "[Unit]\nDescription=Delete the pre-journald log copies\n\n[Service]\nType=oneshot\nExecStart=/bin/rm -rf %s\n" "$dir" > "$unit.service"
printf "[Unit]\nDescription=Delete the pre-journald log copies on %s\n\n[Timer]\nOnCalendar=%s\nPersistent=true\n\n[Install]\nWantedBy=timers.target\n" "$expires" "$expires" > "$unit.timer"
systemctl daemon-reload
systemctl enable --now juena-pre-journald-expiry.timer
ls -l "$dir"
echo "All saved; deleted on $expires."
'
```

Run `prod up` only after it ends with `All saved; deleted on …`, having listed
every `juena-` container with a `-rw-------` file, or with `No previous JüNA
containers; safe to continue.` A container that never wrote anything has 0
lines. `systemctl list-timers juena-pre-journald-expiry.timer` shows the
deletion date.

In shared mode, update the installed edge configuration as described in
[SHARED-PROXY.md](../shared-proxy/SHARED-PROXY.md#source-and-installed-settings).

## Capacity, persistence and rollback

Measure the target host's memory with `free -h` and account for every service
sharing it. Available memory changes with workloads and caches. Increasing VM
memory does not raise container limits automatically. Keep actual capacity and
measurement results in the private deployment record.

Start with tracing off, one sandbox slot at 1 CPU/1 GiB, chatbot at 3 GiB,
chat Postgres at 512 MiB, RAG at 768 MiB, pgvector at 1 GiB, and gateway at
128 MiB. Ingestion has a separate 2 GiB limit. These are limits, not measured
requirements. Keep the one-slot setting until workload measurements justify a
change, schedule ingestion away from heavy interactive execution, and monitor
peak usage, OOM events and swapping. Tracing remains off in the server template;
production Langfuse and its port 8443 are described in [LANGFUSE.md](../langfuse/LANGFUSE.md#production-server).

Back up both databases with compatible `pg_dump` tooling, the artifact and audit
volumes, workspaces, configuration, the stable identity secret, and SAML keypair.
Repository caches can be rebuilt if their revisions remain available. Protect
backups containing credentials and test restoring into a separate Compose project.
VM snapshots alone do not prove database-consistent restoration.

Record the chatbot commit, core/RAG SHAs, image IDs/digests, environment revision,
and successful acceptance results for each deployment. Keep the reviewed image
tag immutable or archive/export it; do not rely on the mutable base-image tags for
rollback. The launcher rebuilds on `prod up`; it has no general image-only
rollback command. Restore a reviewed source revision and compatible settings
before redeployment, or prepare an image-only recovery using the same Compose
files, project, environment and proxy mode. Restore the provider settings matching the recovered app. Back up before schema changes; changing an
image cannot undo them. Shared-gateway routing restoration also does not roll
back application images or data.

Configure certificate renewal with an nginx reload, disk/log monitoring,
metadata-refresh alerts, and a real VM reboot test. Use the tracked
[SAML acceptance checklist](../sign-in/SAML-IFFLOGIN.md#acceptance-checklist) and
[sandbox rollout checks](../sandbox/SANDBOX.md#cutover-and-rollback).

References: [PySAML2 configuration](https://pysaml2.readthedocs.io/en/latest/howto/config.html),
[Compose readiness ordering](https://docs.docker.com/compose/how-tos/startup-order/).
