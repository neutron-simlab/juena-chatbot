# Langfuse tracing

JüNA can send agent runs to a Langfuse server of your own: only those of users
who turned on "Include my chats in JüNA's evaluations" in My profile (see
[Who is traced](#who-is-traced)). The UI is at http://localhost:3000. It shows
each run in full: the prompts, the model's
answers, every tool call with its arguments and result, specialist runs, their
timings and token usage, and how the run ended. Runs are grouped by
conversation (*session*) and by user, who appears as a pseudonym. Credentials
and images are removed; see [What a trace contains](#what-a-trace-contains).
Token counts appear only when the model provider reports them. Blablador's
streamed replies currently report none.

Langfuse runs as its own Compose project (`deploy/langfuse/`), separate from
the chatbot's. `./juena down` leaves it running, so the traces stay viewable
between chatbot restarts.

LangSmith is still available in development. The two have independent
switches, `LANGFUSE_TRACING` and `LANGSMITH_TRACING`. If both are on, LangSmith
receives every run and Langfuse only the shared ones. LangSmith is an external
service that would receive every conversation, so production refuses
`LANGSMITH_TRACING=true`.

## Production server

Production uses one named administrator and Langfuse's own email/password login.
The first boot provisions that account. Public signup is disabled, including for
invited users. Keep the password in the root-only `/etc/juena/langfuse.env`.
The `juena-langfuse-prod` Compose project has its own credentials, volumes
and network.

The UI uses `https://<JüNA host>:8443/`. Restrict this port to the intranet
and verify access from inside and outside that network. Setup opts the gateway
into serving the UI independently of trace collection. If 8443 is occupied,
set `LANGFUSE_UI_PORT` to an available port in `/etc/juena/juena.env` before
setup. The gateway forwards NextAuth cookies to Langfuse and removes them from
requests to JüNA. See [SHARED-PROXY.md](../shared-proxy/SHARED-PROXY.md) for the installed edge
configuration. On a standalone gateway with an encrypted certificate key,
enable the same password-file directive in `deploy/server/nginx.conf` and
`deploy/langfuse/gateway/standalone-server.conf`.

```bash
sudo ./juena prod langfuse-setup <admin-email>
sudo ./juena prod langfuse-up
sudo ./juena prod up
```

Read `LANGFUSE_INIT_USER_PASSWORD` locally as root for the first login. Setup
backs up the chatbot's environment and installs the project keys. If setup is
interrupted, rerun it with the original email and URL to finish with the same
credentials. A completed installation refuses further setup attempts.
`langfuse-status` shows health and the last pruning; `langfuse-down` preserves
data and accounts.

**Before collecting user conversations**, keep `LANGFUSE_TRACING=false` until:

- the data protection officer has agreed the profile text users agree to
  (see [Who is traced](#who-is-traced));
- capacity is verified with representative synthetic runs;
- a synthetic trace has been followed through the VM's daily timer until both
  its ClickHouse files and its raw MinIO event file are gone;
- if the Langfuse volumes are backed up, the notice states how long backup
  copies are kept.

Once approved, set it to `true` in `/etc/juena/juena.env` and run
`sudo ./juena prod up`. My profile then offers the setting; nothing is sent
until a user turns it on. The chatbot sends traces to
`http://langfuse-web:3000` over the private production network.

- **Upgrade:** change the web and worker image tags together (one release) and
  run `langfuse-up`.
- **Logs:** `sudo ./juena prod journal langfuse-web`, and likewise
  `langfuse-worker`, `langfuse-clickhouse`, `langfuse-minio`, `langfuse-redis`,
  `langfuse-postgres` and `langfuse-prune`.
- **Memory limits:** web and worker 1 GB each, ClickHouse 3 GB, Postgres and
  MinIO 512 MB each, Redis 256 MB. These are starting values: check them
  against the VM's use before turning tracing on.

### Retention (30 days)

Langfuse's own retention setting is an Enterprise feature, so JüNA deletes
old data itself. Data becomes **due for deletion 30 days after it was
recorded**. A daily timer runs `sudo ./juena prod langfuse-prune`, which
submits deletions; Langfuse carries them out in the background.

| Data | Due when | Each daily run |
| --- | --- | --- |
| Traces, with their scores | Started more than 30 days ago | Asks Langfuse to delete them |
| Scores on a chat or on no trace | Older than 30 days | Asks Langfuse to delete them, one by one |
| Rows Langfuse deleted | After the previous run | Rewrites them off disk (`APPLY DELETED MASK`) |
| File index, accounting rows (ClickHouse; IDs only) | Older than 30 days | Deletes them from disk |
| ClickHouse log tables switched off in `clickhouse/system-logs.xml` | Left from an earlier configuration | Drops them; no other table is touched |
| ClickHouse's query log | Older than 30 days | Nothing: ClickHouse expires it itself |
| Raw event files (MinIO `events/`) | Older than 30 days | Nothing: a MinIO expiry rule removes them |

**Expected timeline** while the timer and Langfuse's worker run: due data is
gone from the UI and API within a day of becoming due (the next run plus a
few minutes), and its original ClickHouse files are gone after the run after
that plus ClickHouse's 8-minute clean-up (`old_parts_lifetime`). Langfuse
deletes asynchronously, so a backlog or an outage can carry deletion past
day 30; do not promise a fixed deletion date.

**What users are told** is the profile text under "Help improve JüNA"
(`Sharing` in `frontend/src/Profile.tsx`): it promises deletion 30 days after
each request, with cleanup taking a few days longer, and deletion right away
when they turn sharing off ([below](#deleted-when-a-user-turns-sharing-off)).
Agree it with the data protection officer.

**`WARNING prune.overdue`** means a trace or score older than 31 days is
still readable through the API. It can fire on the first run, when older data
was already there, and it cannot confirm physical deletion. `prod errors`
lists it.

- **A trace that started before the cutoff goes as a whole,** later parts
  and scores included. A long chat therefore loses its oldest traces first.
- **Scores on no old trace** (on a chat only, written when a run ends before
  it has a trace, or on a trace that never arrived) are deleted one by one.
  Langfuse's worker takes about 2 minutes per score; there are few of them.
- **Why two runs:** Langfuse's deletes only mark rows as deleted. Their text
  stays on disk until the parts are rewritten, which may never happen on its
  own for an old month. Each run therefore first rewrites what the previous
  run deleted, then submits what is newly due.
- **Why the expiry rule:** deleting a trace leaves its raw event file, because
  one file holds several traces. MinIO's expiry runs in the background; its
  timing on the server has not been measured.
- **ClickHouse's own logs:** several hold query or error text with no expiry.
  Langfuse reads only the query log, so it is kept 30 days and every other log
  table is switched off. The daily run drops leftovers of exactly those tables,
  including numbered copies such as `query_log_0`; no manual step is needed.
- **Checking:** `sudo ./juena prod langfuse-prune --dry-run` counts what is
  due and prints `prune.overdue` as defined above. A real run's
  `prune.submitted …` lists requests, not finished deletions.
- **Timer:** `langfuse-up` installs `juena-langfuse-prune.timer` (daily at 03:30,
  catching up after downtime), pointed at the installation's env file, and
  sets the expiry rule. `langfuse-down` disables the timer only once the stack
  is down. Output goes to the journal as `juena-langfuse-prune`; failures
  (`ERROR prune.failed`) and `prune.overdue` show in `sudo ./juena prod errors`.
- **The timer runs this checkout's `./juena` as root.** Only administrators
  may be able to write to the checkout and its parent directories.
- **Backups** of the Langfuse volumes have their own retention: decide it
  separately, since they keep data past 30 days.
- **Test:** `JUENA_LANGFUSE_RETENTION_STACK=1 pytest tests/test_langfuse_retention_stack.py`
  starts its own disposable stack (never production's names), runs the daily
  job and follows the old data's original ClickHouse files until they are gone.

### Deleted when a user turns sharing off

Turning "Include my chats in JüNA's evaluations" off stops recording at once,
a run in progress included, and deletes every trace of that user from the
moment they turned it on to the moment they turned it off. Turning it on
again starts a new period, which that deletion leaves alone.

- **How.** The chatbot searches Langfuse for the user's pseudonym in that
  period (`GET /api/public/v2/observations`) and deletes the traces it finds
  (`DELETE /api/public/traces`), twice: right away, and 15 minutes later for
  traces still on their way (Langfuse's search can lag about 10 minutes).
  A failed pass is tried again every 5 minutes; the journal shows
  `evaluation.deletion_failed`. Pending deletions are kept in the chatbot's
  database (`trace_deletions`), so a restart does not lose them, and they
  hold the pseudonym, not the user, so deleting the account does not stop
  them.
- **Not everything at once.** The traces leave the UI and API within
  minutes. Their text leaves the disk at the next daily run, like any other
  deleted row. Raw event files go at their 30-day expiry: one file holds
  several users' traces. Outcome scores on a chat with no trace hold no
  text and go at 30 days. Backups keep their copies until they expire.
- **The wording counts.** Users agree to one version of the profile text
  (`NOTICE_VERSION` in `src/juena/server/evaluation_sharing.py`). Raise it
  when the text promises something new: until users agree again, they are
  not traced.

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

## Evaluation (development)

`juena eval-run` measures whether a change makes JüNA's answers better. It
sends public questions with known answers through a development API and
records each run as a Langfuse experiment, so two runs, for example before
and after a prompt change, can be compared side by side.

- **Public questions, public evidence.** `eval/software-repos.jsonl` asks
  about public repositories in `config/repositories.yaml`. The API that
  answers them is `juena eval-serve`: `REPO_SCOPE` limits its repository
  catalogue, search and clones to the dataset's repositories, and its clones
  live in their own directory (`data/eval-repos`), so `/repos` shows no
  other. Never copy production conversations into a dataset: a dataset item
  is not pruned and outlives the trace it came from.
- **Foreground only.** `eval-serve` sets `BACKGROUND_RESEARCH=false`: it
  neither runs research jobs queued in the development database nor lets the
  agent queue any (`start_research` refuses), so each answer is the question's
  own turn.
- **Pinned to the index.** Each question names the commit its repository was
  indexed at, and the file and symbol that answer it. Before a run, the
  runner asks the API (`GET /eval/build`) what it serves, including the
  commit its own search index holds for each repository. It refuses to start
  unless the API's repository scope is exactly the dataset's, background
  research is off, the API's index holds each question's commit, and each
  clone is clean at that commit. After re-ingesting a repository, update its
  revision, and any moved file, in the dataset.
- **Development only.** `/eval/build` exists only with `AUTH_DEV_BYPASS=true`.
  The runner signs in through `/auth/dev-login` and uses that user's saved
  Blablador key. The API must trace into this Langfuse project: the runner
  reads JüNA's tool calls from its trace. So before the first question the
  runner turns on "Include my chats in JüNA's evaluations" for that user
  (`PUT /auth/me/evaluation`); `--check` changes nothing.

```bash
SERVER_PORT=8181 ./juena eval-serve      # in one terminal; first start clones the repositories
./juena eval-run --api http://127.0.0.1:8181 --check           # questions and API match the index
./juena eval-run --api http://127.0.0.1:8181 --limit 2         # a quick try
./juena eval-run --api http://127.0.0.1:8181 --run-name baseline
```

`eval-serve` runs without reload, so editing code does not cut an answer off;
restart it to load a change.

A question counts only when JüNA's run for it **completed**: the runner waits
for the `outcome` score JüNA records on its trace (read from
`/api/public/v3/scores`). An answer streamed before a pause for approval or
clarification, a cancellation or a failure fails the item. A run exits
non-zero and names the questions that failed or were not run.

Each question becomes one item of the run, in the dataset named after the file
(`software-repos`):

| Item | Holds |
|---|---|
| Input | `question` |
| Expected output | `file` and `symbol` that answer it |
| Output | `answer`; `evidence`, each tool JüNA called with its input and whole result, a specialist's reply kept as a `report`; `consulted`, the files tools returned; `evidence_complete`; `outcomes`, how each JüNA run ended; `models`, `model_calls`, `tokens` and `seconds` from JüNA's trace; `chat`; `juena_traces` |

The item's trace shares a session with JüNA's own trace (the chat id), so the
full agent run is one click away. The experiment trace itself makes no model
calls: JüNA's usage and duration are in the output, taken from JüNA's traces.

Scores the runner computes:

| Score | 1 means | 0 means |
|---|---|---|
| `expected_file_consulted` | a tool returned the expected file: a successful read, a grep match or a search hit in the right repository | retrieval never returned it; a failed read does not count. No score when JüNA's trace was not complete within 3 minutes |
| `expected_file_cited` | the answer names the expected file | the answer missed it; with `consulted` at 1, JüNA saw it and did not use it |
| `expected_symbol_cited` | the answer names the expected function, class or subroutine, outside a file path | the answer named something else; `MeanSquareDisplacement.py` alone names the file, not the class |
| `cited_files_exist` | every file the answer cites exists at the indexed commit of its repository (a fraction) | the answer invented paths, or cited a repository outside the dataset |

Each run's metadata records what the API loaded, from `/eval/build`: its
`commit` (`+uncommitted` when `src/` had changes), hashes of the supervisor,
software and research prompts (`supervisor_prompt`, `software_prompt`,
`research_prompt`), and the indexed commit of each repository
(`index_<repo>`). Compare runs only when their `index_*` values match.

### The judges: is the answer supported by its evidence?

Two Langfuse evaluators judge the same saved question, evidence and answer
with the same rubric, each with its own Blablador model: `alias-fast`, and
`deepseek-v4.1-flash-at-hzdr`, the model JüNA's software specialist uses.
Comparing them shows which one accepts unsupported claims. Set them up once
in the development project:

1. **LLM connection:** Project settings → LLM Connections. Adapter `openai`,
   name `blablador`, base URL `https://api.blablador.fz-juelich.de/v1`, a
   dedicated Blablador evaluation key, never a personal chat key. Add both
   models as custom models.
2. **Evaluators:** `supported-alias-fast` and `supported-hzdr`, each with the
   prompt in `eval/judge.md`, a categorical score with the categories
   `supported`, `partially_supported` and `unsupported`, and its model on the
   `blablador` connection. Map `question` to the input (`$.question`), and
   `evidence` and `answer` to the output (`$.evidence`, `$.answer`). Both
   models return the verdict and its reasoning as structured output. Saving
   an evaluator through the API does not test its model; judging does.
   After changing `eval/judge.md`, update both evaluators' prompt
   (`PATCH /api/public/v2/evaluators/<id>`); rules use the latest version.
3. **Evaluation rule:** enabled, with both evaluators, filtered to the
   dataset (`datasetId`) and to root observations (`isRootObservation` is
   true), so each item is judged once. A rule judges only experiments run
   after it exists.

Before trusting either judge, check that it returns `supported` for a
grounded answer and `unsupported` for a deliberately fabricated one. Judging
needs no new agent run: an experiment whose task returns a saved item's
output is judged like any other. Read each verdict and its reasoning with
`GET /api/public/v3/scores?traceId=<item trace>&fields=details` (`value` and
`comment`).

The judges send the question, evidence and answer to Blablador. In
`eval-run`'s experiments all three concern public code. A rule pointed at
shared user chats sends their content to Blablador too; the profile text
announces that ("automatic quality checks by AI models on Blablador").

### Team labels, to check the judges

Use a judge for decisions only once it agrees with people:

1. Create a score config `supported_label`, categorical, with the same three
   categories.
2. Create an annotation queue with that config and add one run's item traces.
3. Team members label each answer against its evidence.
4. Compare the labels with both judges' verdicts for the same items. Review
   every disagreement, especially where a judge accepts an answer whose cited
   file is real but does not show the claim.

### Comparing a prompt change

1. Run the baseline: `./juena eval-run --api … --run-name baseline-<commit>`.
2. Change the prompt, for example
   `src/juena/agents/specialists/software/AGENT.md`, restart `eval-serve`, and
   run again: `./juena eval-run --api … --run-name candidate-<change>`.
3. In Datasets → `software-repos` → Runs, select both runs and compare their
   answers and scores. Compare `tokens`, `model_calls` and `seconds` from the
   item outputs: the experiment traces' own latency and usage do not include
   JüNA's model calls. Each run's `software_prompt` hash shows which prompt
   the API loaded.

For a repeatable comparison outside the UI, use the public API with the
project's keys. Both endpoints need a time window:

- `GET /api/public/experiments?fromStartTime=2026-12-01T00:00:00Z` lists the
  runs: `id`, `name` (the run name), `itemCount`, `datasetId`.
- `GET /api/public/experiment-items?experimentId=<id>&fromStartTime=…&fields=core,io,experimentMetadata,scores`
  returns each item's `output` (answer, evidence, usage), its `scores`, and
  the run's metadata (commit, prompt hashes, `index_*`).

Langfuse's Playground and prompt experiments can try a revised prompt on a
single model call first. `eval-run` measures the whole workflow, which changes
to retrieval, routing or tools need.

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

## Who is traced

Only users who turned on "Include my chats in JüNA's evaluations" in My
profile. It is off unless a user turns it on, and only the React page offers
it. For everyone else no run gets a Langfuse handler, so nothing of theirs
leaves the chatbot: no spans, no scores.

- **Turning it on** applies from the user's next run. **Turning it off**
  applies at once: a run in progress stops sending (Langfuse asks the
  chatbot about each span as it ends), and what was recorded is deleted
  ([Retention](#deleted-when-a-user-turns-sharing-off)).
- **Research jobs** follow the setting at the moment the job starts.
- **Where it is kept.** The `evaluation_shares` table, read into memory at
  startup, because the tracing hook cannot wait for the database. That
  works because the chatbot runs one server process; several would each
  need to hear about a change.
- **The API.** `GET /auth/me` reports it as `evaluation` (`available`,
  `sharing`, `since`); `PUT /auth/me/evaluation` with `{"sharing": true}`
  or `false` changes it, and is refused (409) while `LANGFUSE_TRACING` is
  off. The journal records `evaluation.sharing_on` and
  `evaluation.sharing_off`.

## What a trace is

- **One graph invocation is one trace.** That means a new message, the answer
  to an `ask_user` question or a sandbox approval, or one background research
  job.
- **Grouping.** All of a conversation's traces share one session, the chat's
  thread id, and one user, a keyed pseudonym of the user id. That includes its
  research jobs. Langfuse's Sessions and Users pages are built from that.
- **Attribution.** Every observation carries the session and user, not only
  the root. That is what makes per-user and per-session token totals add up.
  `tests/test_langfuse_tracing.py` checks it on the exported spans.

## What a trace contains

Everything the run saw and did: prompts, the model's answers, tool calls with
their arguments and results, file names and contents the model read, error
messages, timings and token usage. `src/juena/server/tracing.py` cleans each
span just before it leaves the process:

- **Structure is kept.** Inputs and outputs that are JSON (leading
  whitespace allowed) are cleaned field by field and written back as JSON, so
  the question, the final answer, the tool results and the token counts stay
  where an evaluator reads them.
- **Credentials are masked** with the same redaction as the journal: `sk-`
  keys, `Bearer`/`Basic` credentials, credentials in URLs, cookies, SAML data,
  and the text values of token, secret, password, API key, session, cookie
  and authorization fields (fields ending in `id` excepted; numbers, such as
  token counts, are kept). The SAML fields `SAMLRequest`, `SAMLResponse`,
  `RelayState`, `SigAlg` and `Signature` are masked too; a lowercase
  `signature`, such as a function's in a repository answer, is kept. The same
  rule applies whether the field is in JSON text or the SDK has written it
  as an attribute named after the field (`langfuse.observation.metadata.password`).
  Everything textual inside such a field is masked, however deeply nested: an
  HTTP archive's `cookies` list loses each cookie's name and value. So does
  the `value` of a `{"name": "Cookie", "value": ...}` pair, as in its
  `headers`. The rest of the file (URLs, status, response text) stays. A JSON
  file the model reads with `read_file` gets the same treatment below the
  reader's `@@ … @@` status line. For paginated JSON, the trace keeps the
  line range, field names, complete numbers, booleans and nulls. It keeps a
  string value when the visible structure establishes how to mask it. For
  example, the first page can show a request URL and a later page can show a
  numeric peak measurement. If the enclosing field or a header's name is on
  another page, the trace shows `[withheld: incomplete JSON context]` for an
  uncertain value. A number cut mid-line also gets this marker. The agent
  receives the original pages.
  On top of that, the key formats of JüNA's own services are masked in any
  text: Tavily (`tvly-…`), Context7 (`ctx7sk-…`) and Blablador's Helmholtz
  Codebase tokens (`glpat-…`, also with an instance prefix). Free-form secrets
  it cannot recognise stay readable.
- **Images are removed.** Image content blocks lose their bytes whatever their
  size (`image`, `image_url`, `input_image`, `media`, `base64` blocks). A data
  URI and any other long base64 payload in plain text are removed too. Each
  becomes `[image removed]`; the text next to an image stays. The SDK's media
  upload is off.
- **Which identity fields are protected:**

  | Field | In Langfuse |
  | --- | --- |
  | User id: trace user, span metadata, any text or nested JSON value | A pseudonym: HMAC-SHA256 of the user id with `LANGFUSE_PSEUDONYM_KEY`. A span whose user id is not yet a pseudonym loses it |
  | Chat (thread) id | Kept as it is: it is the session, so a chat a user reports can be found |
  | Request id | Kept: it is the link to the journal |
  | Process metadata (resource) | Only the service name, SDK name and version, environment and release. Host, process and container details are not sent |
  | Instrumentation scope | Only the SDK name, version and Langfuse public key |
  | Span events and links | Not sent |

  A user id is replaced inside text once the user has run something in this
  process, and stays known until the process stops, so a long research job's
  owner is still replaced when its spans leave. A user id of someone who has
  not run anything in this process stays.
  Losing or changing the key starts new pseudonyms, and a user's old traces
  stop grouping with new ones. Without a key, development makes one up at
  each start. The pseudonym does not hide who a user is from someone who
  reads what they wrote.
- **Scores, one set per run:**
  - `outcome`: `completed`, `awaiting_approval`, `awaiting_answer`,
    `cancelled`, `provider_failed` or `failed`. Its metadata names the
    operation, and for a failure the error class and HTTP status.
  - `server_first_answer_seconds`: when the server sent the first answer text.
- **`juena_request_id`** is the request id that the same request's journal
  lines carry (`research:<job id>` for a research job). It leads from
  `prod errors` to the trace and back.

Traces are personal data: users must be told that their chats are traced, and
who can read them. Keep the UI reachable only by the administrators who can
already read the chat database.

`tests/test_tracing_privacy.py` checks this on the wire. It sends real runs
through a recording server and checks that the text arrived, still as valid
JSON, and that planted keys, images and the raw user id did not. The runs are
a chat turn, a pasted image, a figure from a tool, a provider failure, a
failing tool, an upload, a question with its answer, and a research job.

`tests/test_tracing_readback.py` runs one chat into a real Langfuse and reads
it back through the API. It checks that the question, the final answer, the
tool's evidence, the token counts and both scores are stored as structured
fields, and that none of the planted keys, the image or the raw user id is.
It is opt-in; point it at a disposable project:

```bash
JUENA_LANGFUSE_READBACK_URL=http://127.0.0.1:3000 \
JUENA_LANGFUSE_READBACK_PUBLIC_KEY=pk-lf-... \
JUENA_LANGFUSE_READBACK_SECRET_KEY=sk-lf-... \
uv run --extra dev pytest tests/test_tracing_readback.py
```

## What gets lost, and when

- **A span that can't be cleaned** is left out, never sent uncleaned; the rest
  of its batch is still sent, and it counts in `tracing.export_failed`. If no
  span of a batch can be cleaned, nothing is sent and the export fails.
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
- **Contents.** Traces hold the full chat text (see above). Access control is
  the Langfuse login.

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
