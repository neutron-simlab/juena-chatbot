# Personal API keys

IFFLogin supplies the user's identity, display name and email. Each user opens
**My profile** to manage their own keys. Blablador is required before a message or
approval resume can run. Tavily and Context7 are optional; their tools are absent
for users without a readable key. There is no shared chat or tool key fallback.

## Connect to Blablador

1. Sign in to JüNA with **iffLogin**. Choose **Connect to Blablador** in chat
   or **My profile** and open the approval page in a new tab.
2. Choose **Login with JSC** if asked. For an institutional account, select
   **Helmholtz ID** and your institution. Use your own account.
3. Check that you started the request, the name is **JüNA Chatbot** and the
   code matches the one in JüNA. Review any offer to revoke older keys with
   that name. Choose **Approve** and return to the original JüNA tab.
4. JüNA checks the new personal key and stores it encrypted in your profile.
   If the request expires or you close the JüNA tab, start again.

An existing working key needs no change. To replace it, choose **Reconnect to
Blablador** in **My profile**. For manual setup, paste a key there and choose
**Check and save**. See the [Blablador API access guide](https://sdlaml.pages.jsc.fz-juelich.de/ai/guides/blablador_api_access/)
for expiry and renewal. Removing a key in JüNA deletes its saved copy. Revoke
the key at the [Token Generator](https://token.blablador.fz-juelich.de/) to
invalidate it, including any key already issued if setup was interrupted.

## Server configuration

Generate `JUENA_SECRET_KEY` once, store it in the protected server environment,
and back it up separately from PostgreSQL:

```bash
python -c 'import base64,secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())'
```

The command prints a new secret: copy it directly into your protected environment,
not into Git or a deployment log. Keep the key stable across restarts and replicas.
Changing it without re-encrypting existing credentials makes them unreadable; users
must then save replacements. Encryption protects a database copy without this key,
not an operator with access to both.

Set `RAG_BLABLADOR_API_KEY` to the dedicated service credential for repository
indexing and query embeddings. Compose maps it to RAG's existing
`BLABLADOR_API_KEY` setting. Production Compose does not forward this credential
to the chatbot. Standalone
juena-rag installations keep their existing `BLABLADOR_API_KEY` configuration.

Model IDs, `BLABLADOR_BASE_URL`, `CONTEXT7_MCP_URL`, timeouts, database credentials,
SAML keys, tracing and sandbox settings remain operator configuration. Service
URLs must use HTTPS. Personal keys are stored in PostgreSQL, never in `.env`.

## Upgrade an existing installation

For the bundled server, prepare the installed environment without displaying
secrets:

```bash
sudo ./juena prod profile-setup
sudo ./juena prod up
```

`profile-setup` preserves an existing valid `JUENA_SECRET_KEY` or generates it
once. It keeps an existing `RAG_BLABLADOR_API_KEY`, or reuses the old
`BLABLADOR_API_KEY` for RAG only. It removes obsolete shared chat/tool settings,
validates the complete Compose configuration, and retains a protected copy of
the previous environment beside it. It does not modify the database, import
personal keys, or restart services. Both gateway modes use the same command.

1. Build with the updated, pinned juena-core revision. Publish that core commit
   before building from a remote checkout.
2. Back up the existing database. Add the persistent `JUENA_SECRET_KEY` and rename
   the server's embedding credential setting to `RAG_BLABLADOR_API_KEY`. Remove
   obsolete shared chat/tool key settings from the chatbot environment.
3. Deploy the updated application normally. Startup creates the additive
   `user_api_credentials` table. No database reset or existing-table alteration is
   needed; users, sessions, chats and workspace identities are preserved.
4. Existing users log in and connect to Blablador. Existing chats and
   files remain accessible before key setup. Personal keys are never imported
   automatically from the old shared environment.
5. Verify two IFFLogin users independently: save, replace and remove keys; check
   their display name/email; send a chat; exercise optional tools; sign out and
   sign in again. Check RAG retrieval separately using its server credential.

### Start with an empty chat database

If existing chat data can be discarded, use this sequence instead:

```bash
sudo ./juena prod profile-setup
sudo ./juena prod reset-chat --confirm
sudo ./juena prod health
```

`reset-chat` **permanently deletes all users, login sessions, chats, personal
keys, memories, checkpoints and jobs in the bundled chat database**. It builds
the current checkout first, stops the application, drops and
recreates that database, then deploys the new app and schema. There is no
automatic database backup. A failed build leaves the running app and data alone;
a failure after the reset requires fixing the reported error and running
`sudo ./juena prod up` again.

The separate RAG corpus, SAML/TLS material, filesystem volumes and shared gateway
are retained. This is a database reset, not a filesystem erasure. Other services
on a shared host are not stopped. External chat databases are refused. Everyone
must sign in again and reconnect to Blablador.

A key change applies to the next outbound model/tool request, including requests
inside background research. Requests already sent can finish. Logout keeps the
existing background-job lifecycle; removing Blablador's key causes subsequent
model requests to fail with a profile setup message. Provider rate limits and
outages do not delete saved keys. Changing a configured service endpoint requires
users to validate their keys again before sending them to that endpoint.

Rolling back the application leaves the additive credential table intact. Keep
the encryption key in the operator backup even if an older version ignores it.
An older release uses its old shared-key policy and needs its matching environment;
rollback does not silently restore old credentials.

## API and runtime boundary

`GET /auth/me` adds `chat_ready` and a `credentials` map. Each service reports
`saved`, `available`, `endpoint`, and `validated_at`; availability means the saved
key is readable and bound to the current endpoint. JüNA checks the provider
when connecting, saving a key or making a request.

`POST /auth/me/credentials/blablador/connect` starts a
[Blablador approval](https://helmholtzai-fzj.github.io/blablador-token-generator/app-integration/)
and returns the public code and approval URL. The UI posts the code to
`/auth/me/credentials/blablador/connect/poll` for status or includes
`"cancel": true` to stop. Both routes require a live session and an allowed
Origin. The API binds the request to that user and session. The user chooses
their Blablador account separately from iffLogin.

Automatic setup needs outbound HTTPS to `token.blablador.fz-juelich.de` and
the official `BLABLADOR_BASE_URL=https://api.blablador.fz-juelich.de/v1`.
The bundled single API worker keeps one pending request per user in memory
for up to ten minutes. Restarting it ends pending requests. The request ID
stays on the server. If validation is temporarily unavailable after collection,
the worker keeps the new key encrypted and retries until the request expires.

`PUT /auth/me/credentials/{service}` takes `{ "key": "…", "endpoint": "…" }`.
`DELETE` on the same path takes the displayed `endpoint` as a query parameter.
Supported services are `blablador`, `tavily`, and `context7`. Both require a live
session and the configured UI/API Origin. No route accepts another user's ID or
returns a saved key. The Streamlit client supplies its configured Origin.

Blablador validation uses `/models`; Tavily uses `/usage`; Context7 makes one
bounded public-library lookup (which may count toward its request quota). These
checks send no conversation content. Invalid replacements leave the old key intact.

Core accepts an async Blablador key supplier; the app resolves the authenticated
runtime user before every request, including fallbacks and summarizers. Cached
graphs store the supplier, not a user's key. Tool wrappers similarly create
request-owned authenticated clients. Core's optional invocation guard and error
mapper keep existing consumers compatible. Neither credentials nor encryption
keys are stored in prompts, graph state, checkpoint metadata or background job
inputs.
