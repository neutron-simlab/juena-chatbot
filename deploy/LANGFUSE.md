# Langfuse tracing

JüNA can send every agent run to a Langfuse server of your own. The UI is at
http://localhost:3000. It shows how each run went: its model calls, tool calls
and specialist runs, their timings and token usage, and how the run ended. Runs
are grouped by pseudonyms of the conversation (*session*) and of the user.
Traces hold no conversation text; see [What a trace contains](#what-a-trace-contains).
Token counts appear only when the model provider reports them. Blablador's
streamed replies currently report none.

Langfuse runs as its own Compose project (`deploy/langfuse/`), separate from
the chatbot's. `./juena down` leaves it running, so the traces stay viewable
between chatbot restarts.

LangSmith is still available in development. The two have independent
switches, `LANGFUSE_TRACING` and `LANGSMITH_TRACING`. If both are on, every run
goes to both. LangSmith receives full text, so production refuses
`LANGSMITH_TRACING=true`.

## Linux development server

The server template keeps tracing disabled. Increasing VM memory does not
automatically enable Langfuse or increase service limits.
Deploying a tracing stack is separate from fixing login, retrieval or sandbox
execution; their normal operation does not require it.

For an existing approved Langfuse service, set the tracing URL and credentials
in `/etc/juena/juena.env`, then use `sudo ./juena prod up`. That launcher adds the
tracing network overlay when `LANGFUSE_TRACING=true`, in both shared and
standalone gateway modes. It does not install or start Langfuse itself. The
`langfuse-up` commands below manage the separate local development stack and
its development credentials; there is no `prod langfuse-up` command.
With tracing on, production also requires `LANGFUSE_PSEUDONYM_KEY` (at least
32 characters, `openssl rand -hex 32`); the chatbot refuses to start without
it. `prod up` sets `JUENA_RELEASE` to the checkout's commit.

See [SERVER.md](SERVER.md) for capacity and installed configuration, and the
exposure requirements below before provisioning a server tracing instance.

## Development

```bash
./juena langfuse-up       # first start: about 2-4 minutes (database migrations)
```

The first `langfuse-up` creates `deploy/langfuse/.env` from `env.example`.
That file holds the login for http://localhost:3000
(`LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`).

Then copy the tracing block from `env.example` into the chatbot's `.env`:

```bash
LANGFUSE_TRACING=true
LANGFUSE_BASE_URL=http://langfuse:3000
LANGFUSE_PUBLIC_KEY=pk-lf-juena-development-only
LANGFUSE_SECRET_KEY=sk-lf-juena-development-only
```

Then run:

```bash
./juena langfuse-check    # sends a test trace with those keys and reads it back
./juena up                # warns if the chatbot container cannot reach Langfuse
```

`LANGFUSE_BASE_URL` depends on where JüNA runs:

| JüNA runs as | `LANGFUSE_BASE_URL` |
|---|---|
| containers (`juena up`) | `http://langfuse:3000` |
| native (`juena run`) | `http://localhost:3000` |

Other commands:

| Command | What it does |
|---|---|
| `juena langfuse-logs` | follow the web and worker logs |
| `juena langfuse-down` | stop Langfuse; traces, login and keys are kept |
| `juena langfuse-reset --confirm` | **delete** every trace, the login and the keys |

## How the pieces connect

- **Key pairs.** The chatbot's key pair must equal
  `LANGFUSE_INIT_PROJECT_PUBLIC_KEY` / `_SECRET_KEY` in `deploy/langfuse/.env`.
  Both example files start with the same development pair. `langfuse-check`
  proves they match.
- **Network.** The chatbot container reaches Langfuse as `langfuse` over a
  private Docker network, `juena-tracing`, which the launcher creates. Only the
  Langfuse web container joins it. Its databases are on Langfuse's own network
  and are not reachable from the chatbot.
- **Published ports.** Only the UI and API are published, and only on
  `127.0.0.1:3000`. Langfuse's Postgres, ClickHouse, Redis and MinIO publish
  nothing, so nothing clashes with the chatbot's development Postgres on 5432.
  This works the same way on macOS, WSL and Linux.

## What a trace is

- **One graph invocation is one trace.** That means a new message, the answer
  to an `ask_user` question or a sandbox approval, or one background research
  job.
- **Grouping.** All of a conversation's traces share one session and one
  user. That includes its research jobs. Langfuse's Sessions and Users pages
  are built from that. Both are keyed pseudonyms, not the ids themselves.
- **Attribution.** Every observation carries the session and user, not only
  the root. That is what makes per-user and per-session token totals add up.
  `tests/test_langfuse_tracing.py` checks it on the exported spans.

## What a trace contains

`src/juena/server/tracing.py` decides this at the point of sending. It rebuilds
every span from an allowlist; anything else the Langfuse SDK or a library
records never leaves the process.

- **Sent:**
  - The run's structure: graph, node, tool and model names.
  - Start and end times, model time to first token, token usage.
  - Each observation's level, so failed tool calls appear as `ERROR`.
  - `release` (the deployed commit) and `environment`.
  - Pseudonyms of the chat and the user: HMAC-SHA256 with
    `LANGFUSE_PSEUDONYM_KEY`, separate for each.
  - `juena_request_id`: the request id that the same request's journal lines
    carry (`research:<job id>` for a research job).
- **Scores, one set per run:**
  - `outcome`: `completed`, `awaiting_approval`, `awaiting_answer`,
    `cancelled`, `provider_failed` or `failed`. Its metadata names the
    operation, and for a failure the error class and HTTP status.
  - `server_first_answer_seconds`: when the server sent the first answer text.
- **Never sent:** prompts, answers, messages, tool arguments and output, file
  names and contents, exception messages, raw user and chat ids, media. Span
  names that don't look like code identifiers become `span`. Status
  descriptions, events and links are dropped.
- **Who can link a pseudonym to a person.** Anyone who can read the journal
  can, through the request id. Those are the sudo admins. Pseudonyms protect
  against someone who can read only Langfuse.
- **The key.** Losing or changing `LANGFUSE_PSEUDONYM_KEY` starts new
  pseudonyms, and old traces stop grouping with new ones. Without a key,
  development makes one up at each start.

`tests/test_tracing_privacy.py` checks this on the wire. It sends real runs
through a recording server and searches every request for planted text. The
runs are a chat turn, a pasted image, a provider failure, a failing tool, an
upload, a question with its answer, and a research job.

## What gets lost, and when

- **Langfuse down.** Chats keep working. The SDK buffers spans in memory and
  retries for a while, but it does not store them on disk. Traces produced
  during a longer Langfuse outage can be lost. The journal says so, at most
  once a minute: `tracing.export_failed spans=<count>`.
- **Graceful stop.** When the chatbot stops (`juena down`, SIGTERM), these
  steps all fit within the 30 s stop grace period:
  1. Open chat streams end at once, and each one first finishes cancelling
     its graph, for up to 5 s.
  2. Other in-flight requests get up to 10 s.
  3. Research is stopped.
  4. The buffered spans are flushed.

  A run cut off this way keeps its trace, including the graph and node steps.
  A research job shows ERROR-level observations for the cut. One thing
  is missing: the model call that was mid-answer at that moment. LangChain's
  agents call the model in a way that never reports a cancelled call as
  ended, so Langfuse never receives that one generation.
- **Forced kill.** Spans still in the buffer are lost.
- **Contents.** Traces hold no conversation text (see above). Access control
  is the Langfuse login.

## Resources

ClickHouse, Postgres, Redis, MinIO, and the Langfuse web and worker containers
use about 2-3 GB of memory when idle, and ClickHouse peaks higher. Docker
Desktop's VM needs room for that next to the chatbot (`JUENA_MEMORY_LIMIT`).

## Before exposing it beyond this machine

The development stack is loopback-only on purpose. Its secrets and its
login/API key pair are well-known values from `env.example`.

- **Use a fresh deployment** with generated secrets (`openssl rand -hex 32`).
  Do not widen an existing development instance.
- **`LANGFUSE_INIT_*` only creates resources that do not exist yet.** Editing
  them after the first start rotates nothing.
- **If you must reuse an instance,** first change the user's password and
  revoke the development API keys in the Langfuse UI. Changing `SALT`
  invalidates every API key.

## Kubernetes notes

For when JüNA moves to a cluster. Nothing here is built yet.

- **Chart.** Use the official chart,
  `oci://ghcr.io/langfuse/langfuse-k8s/charts/langfuse`. Pin the version;
  `2.1.5` was the latest on 2026-10-13. It needs Helm ≥ 3.17 and
  Kubernetes ≥ 1.28.
- **Cluster prerequisites, once per cluster,** when the chart deploys its own
  ClickHouse: **cert-manager** and the **ClickHouse operator** with its CRDs
  (`clickhouseclusters.clickhouse.com`, `keeperclusters.clickhouse.com`). The
  chart's README has the exact install commands and versions.
- **Object storage.** The chart's bundled store is **SeaweedFS**, not MinIO.
- **Secrets.**
  - Supply `langfuse.salt`, `langfuse.encryptionKey` and
    `langfuse.nextauth.secret` through `secretKeyRef`.
  - Pass the `LANGFUSE_INIT_*` values through `langfuse.additionalEnv`, from a
    Secret.
- **Datastores.** Start with the bundled ones. Postgres can move to
  CloudNativePG later (`postgresql.deploy: false` plus host and auth), the
  same operator juena-rag uses.
- **Ingress.** Add one with TLS. On the chatbot side only `LANGFUSE_BASE_URL`
  changes, to the in-cluster Service.
- **OpenShift.** Check the security context constraints for components that
  run as fixed user IDs.
- **Chatbot replicas.** Langfuse's own replica count is a separate decision.
  On the chatbot side, each process keeps its tracing state in memory, so
  scaling it out needs nothing tracing-specific. Re-check the background
  research recovery design before running more than one chatbot replica.
