# OpenSandbox for scientific analysis

The foreground software specialist uses a private OpenSandbox environment for file tools, generated Python and shell, `analyze_tiff`, and the [SANS inspection, plotting and fitting tools](../../src/juena/agents/specialists/software/FITTING.md). The supervisor delegates execution. Background research has no execution tool.

Eligible uploads from a chat are available to every later analysis in that chat automatically, within the analysis limits: Python reads them under `/workspace/uploads`, which is mounted read-only. A PDF is available as its Markdown conversion only. A file the scientist names in the message is required: type `@` and part of its name in the message box to write its token, such as `@scan.csv` for an upload or `@/workspace/outputs/fit.json` for any other conversation file. Python receives exactly that file, or the message is refused with the reason, for example a file over the per-file limit. One analysis takes at most 256 MiB of inputs, 64 MiB per file, and 100 uploads that are not named; named files come first, then the newest uploads, and the model is told which were left out. The API checks ownership when the message is sent and copies the inputs onto the bounded staging filesystem when Python first runs, so an analysis keeps reading the same bytes even if a file is edited meanwhile. A named file that is deleted or grows past the limits before then stops the analysis with its path. A normal TIFF comparison runs without an approval prompt and delivers a preview, report and reproduction script.

The first computation or sandbox file tool opens the environment. Tools in the same response share scratch. A successful command publishes allowed new outputs under `/workspace/outputs`. The application validates the bytes and creates the downloadable artifacts. A path collision creates a new revision with a distinct name. Completion and Stop destroy the environment. The database records ownership, slot admission, provider and command IDs, and pending publication. After a lost API session, reconciliation finds environments by run metadata, terminates them and rolls back interrupted publication. A command with an uncertain outcome requires a new turn.

## Production installation

Run these commands from the chatbot checkout on the Linux systemd host. Keep the existing chat database, workspace directory, identity secret and proxy settings. Drain active analyses before an upgrade. Reserve at least the configured storage budget in free space plus space for building the scientific and application images.

```bash
sudo ./juena prod sandbox-setup
```

Setup installs OpenSandbox Server 1.3.0 under the dedicated `juena-osb` account and builds a scientific image tagged with its content ID. The service alone uses its rootless Podman socket. Both the Podman graph and the staging directory live on a preallocated ext4 filesystem. Its default size is 5 GiB and its inode ceiling is 131,072. Images and all concurrent workloads share this budget. Admission checks the staging filesystem and the workload's root, workspace and temporary filesystem. CPU, memory, process and command duration limits apply separately. Setup preserves an existing runtime filesystem on repeat installation.

The management API and direct execution ports bind to the gateway of the dedicated internal Docker bridge `172.30.94.0/29`. Host firewall rules restrict access to the application, the service account and host administrators. During preflight, a second application container can reach the same private gateway for the test. The scientific process runs as a non-root user with deny-by-default egress. Choose a non-conflicting network before installing on a host where this CIDR is already assigned.

Setup builds a candidate application and tests both the typed TIFF comparison and the software specialist’s Write and Run tools. The latter creates a Python script, checks its Unix permissions are `0600`, runs it, downloads the script and the sine-wave PNG through the artifact handler, and decodes the image. On success setup writes the candidate settings beside the installed environment, with the suffix `.opensandbox-ready`.

## Cutover and rollback

Record the current chatbot commit and keep an image tag for the running release. These commands assume the standard production environment path and an installed application.

```bash
sudo cp -p /etc/juena/juena.env /etc/juena/juena.env.before-opensandbox
sudo install -m 0600 /etc/juena/juena.env.opensandbox-ready /etc/juena/juena.env
sudo ./juena prod up
sudo ./juena prod doctor
sudo ./juena prod sandbox-test
```

Doctor reports the rootless OCI runtime, image identity, slot count, active admissions, authenticated service reachability and effective storage budget. The smoke test creates its own conversation workspace. It checks read-only inputs, an absent unselected file, blocked external connectivity, the expected mean pixel difference and all three downloadable results. Complete a two-file comparison in the browser with iffLogin. Remove one file in the composer, try another user during an active analysis, and exercise Stop before accepting the release.

Once cutover passes, disable the old chatbot worker on hosts upgrading from that release. Its account is `juena-sandbox` and its user service is `juena-sandbox-worker.service`. Preserve its installed configuration through the rollback window. JüNA Lab follows its own deployment lifecycle.

To roll back, drain active analyses, restore the previous environment and deploy the recorded chatbot revision using its launcher and the previous core pin. Run that revision's doctor and sandbox test. The OpenSandbox admission table is additive. Existing chats, files and published results remain in their normal stores. After the old release passes its check, stop the unused OpenSandbox service with `sudo systemctl disable --now juena-opensandbox.service`. Keep its storage if the cutover will be retried.

## Development

Chat starts with execution disabled by default. To use the provider, configure `OPENSANDBOX_DOMAIN`, `OPENSANDBOX_API_KEY`, `OPENSANDBOX_IMAGE` and the absolute `OPENSANDBOX_HOST_STAGING_ROOT`. The API and provider need access to the same staging files. Compose maps that directory to `/sandbox-selected` inside the application. Enable execution only on an installation with the bounded runtime storage and privately reachable management and execution ports.

With the provider running, set `SANDBOX_ENABLED=true` in `.env`. Start the stack and run the acceptance check from the chatbot checkout.

```bash
./juena up
./juena sandbox-test
```

The second command uses the application image and settings of the running development stack. It creates a disposable conversation, exercises both analysis paths and cleans up the generated files.

If OpenSandbox runs in a separate Podman VM, set `JUENA_DEV_APP_CONTEXT` in `.env` to that VM’s Docker context. Copy the example development override into the checkout’s local configuration.

```bash
mkdir -p .sandbox/local-opensandbox
cp deploy/opensandbox/compose.dev-podman.yml .sandbox/local-opensandbox/compose.yml
```

The example reaches the original PostgreSQL and RAG services through `host.containers.internal` and maps the VM’s loopback to `169.254.79.1` inside the app. Use that address in `OPENSANDBOX_DOMAIN` and the provider’s advertised address (`server.eip`). Mount the same conversation workspace and the provider’s private staging directory. Before the first switch, stop the old app and copy its artifact and audit volumes. The launcher starts PostgreSQL and RAG on the original engine and the chatbot on the VM. `./juena logs`, `./juena build juena-chatbot` and `./juena sandbox-test` use the app’s context.

For a standalone upstream SDK and LangChain adapter trial, use a dedicated local engine. The script starts a loopback service, calculates from a selected synthetic CSV, downloads the result, restarts the provider and interrupts a running command.

```bash
docker build -t juena-sandbox:latest -f deploy/sandbox/Dockerfile .
uv run --script scripts/opensandbox_smoke.py
```

For a rootless engine, set `DOCKER_HOST` to its Unix socket. With a Podman VM, use a `TMPDIR` shared with the VM. The application acceptance check on Linux also exercises storage limits, the chatbot tool and publication.
