# Local development

Use this setup when you need to develop or test JüNA on your own computer.
Normal use is through the deployed server; see [SERVER.md](../server/SERVER.md) for
installation and operation. Local settings use `.env` and the development
authentication bypass, and must not be applied to the shared server.

Follow these steps to run JüNA on your own computer. The setup below uses
**macOS with Docker Desktop** and a **Blablador API key**. It enables chat
and repository search, starting with jscatter.

On Windows, start with the [WSL 2 instructions](#windows-wsl-2).

## 1. Install the tools

Install and open **Docker Desktop**. Wait until it says Docker is running.

With **Homebrew** installed, run this in Terminal:

```bash
brew install git uv node@24
export PATH="$(brew --prefix node@24)/bin:$PATH"
```

## 2. Download the project

Run these commands in the folder where you keep your projects:

```bash
git clone https://github.com/neutron-simlab/juena-chatbot.git
cd juena-chatbot
```

Only the chatbot checkout is required. `pyproject.toml` and `uv.lock` pin
published core and RAG commits. Docker builds their code and core's Files panel
automatically; native `uv sync` also requires Node.js 24 and npm on PATH.

## 3. Add your settings

Create your local settings file:

```bash
./juena env
```

Set `RAG_BLABLADOR_API_KEY` in `.env` to the service key for indexing and search
embeddings. Generate `JUENA_SECRET_KEY` once using the command in `env.example`
and keep it stable across restarts. Sign in to JüNA and choose **Connect to
Blablador** or enter an existing key in **My profile**. Tavily and Context7 keys are optional.
See [personal API keys](../sign-in/PERSONAL-API-KEYS.md) for setup and upgrade instructions.

For an existing local `.env` from before personal API keys, run
`./juena profile-setup` once. It moves the old shared Blablador key to the RAG
setting, creates the encryption key if missing, and keeps a protected backup.
It preserves an existing encryption key and dedicated RAG key.

Leave the other settings as supplied. They already set up Blablador, disabled execution, disabled tracing and `AUTH_DEV_BYPASS=true`, which lets you sign in locally without
setting up FZJ login. Use that only on your own development computer.

## 4. Prepare repository search once

If you already have a database with only `sources` and `chunks`, pause repository
imports and back up the RAG database. With `rag-db` running, run
`./juena rag-migrate-definitions` before starting the updated services. Use
`./juena rag-migrate-definitions --local-clones` instead if the indexed commits
are in this checkout's `data/repos`. That directory is mounted read-only.
The command adds definitions for all active code repositories without changing
embeddings. A missing commit rolls back the entire operation. Restore the
missing clone and retry. Fresh databases already include this table.

From the chatbot folder, run:

```bash
./juena repos-ingest jscatter
```

This builds the shared image, starts the bundled pgvector database, initializes
an empty schema, and runs ingestion in a container. Repeating initialization
preserves the existing corpus; incompatible schemas fail without changing data.

Wait for this command to finish. Downloading repositories alone does not make
them searchable. To add more software later, see [Adding repositories](../../HOW-TO-ADD-REPO.md).

## 5. Start JüNA

From `juena-chatbot`, run:

```bash
./juena up
```

The first start downloads software and builds the app, so it can take a while.
Wait until the command prints the UI address. Then check:

```bash
./juena ps
./juena health
```

The app and database should be running, with `juena-rag`
also reported as running. The health command should return a successful response.

## 6. Open the chat

Open **<http://localhost:9501>** and click **Sign in (development)**.

Try asking: **How do I fit a sphere model to scattering data with jscatter?**

On an installation with OpenSandbox enabled, select **Plot with Python**.
The software specialist runs the calculation and returns a downloadable plot.
The default development configuration runs with execution disabled.

## Everyday commands

Run these from `juena-chatbot`:

| What you want to do | Command |
| --- | --- |
| Start JüNA | `./juena up` |
| Stop JüNA and keep your chats and search data | `./juena down` |
| Restart after changing settings | `./juena down`, then `./juena up` |
| Check what is running | `./juena ps` |
| Watch startup or app errors | `./juena logs` |
| Watch search errors | `./juena rag-logs` |

Press **Ctrl+C** to stop watching logs; JüNA keeps running.

## The new React page

A new page is being built next to the Streamlit one, in `frontend/`. Chatting,
files and your profile work in both. `./juena up` builds the new page into the
image and serves it at **<http://localhost:8080/next/>**. On a server the new
page has the home address and Streamlit is at `/classic/`.

To change the page and see each edit at once, run it outside Docker. This needs
Node.js 24. The address below tells the API where your browser finds the page;
Streamlit keeps working at port 9501.

```bash
JUENA_PUBLIC_URL=http://localhost:5173 ./juena up
./juena page
```

Open **<http://localhost:5173/next/>**. Press **Ctrl+C** to stop the page.

When the API runs natively with `./juena run`, build the page once with
`npm --prefix frontend ci` and `npm --prefix frontend run build`. Without that,
the API still starts but `/next/` answers with an error.

`./juena page-test` tries the page in a real browser. It needs no Blablador key:
a small local program gives prepared answers. It uses the same test database as
`./juena test-integration`, so run one at a time. The tests need a browser of
their own; install it once with `cd frontend && npx playwright install chromium`,
or set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to a Chrome or Chromium you already have.
`./juena page-test --serve` only starts the test server, so you can try the page
yourself at <http://localhost:19624/next/>. `npm --prefix frontend test` runs the
quick tests that need no browser.

## If something goes wrong

| Problem | What to check |
| --- | --- |
| Docker cannot connect | Open Docker Desktop and wait for it to finish starting. |
| Git dependency build fails | Check GitHub/npm access; native source installs need Node.js 24 and npm on PATH. |
| Startup fails or the page does not open | Run `./juena logs` and check the error. |
| The page asks for FZJ login | Set `AUTH_DEV_BYPASS=true` in the chatbot's `.env`, then run `./juena up` again. |
| Repository search is unavailable or empty | Finish step 4, then run `./juena rag-up`. Check `./juena rag-logs` if it fails. |
| The model reports an API key error | Check the key in the chatbot `.env`, then run `./juena down` followed by `./juena up`. |

## Windows (WSL 2)

1. Open **PowerShell as Administrator** and install Ubuntu:

   ```powershell
   wsl --install -d Ubuntu
   ```

   Restart Windows if prompted, then open **Ubuntu** and create your Linux
   username and password. If Ubuntu is already installed, run `wsl --update`
   and check that `wsl --list --verbose` shows version **2**.
   See [Microsoft's WSL setup](https://learn.microsoft.com/en-us/windows/wsl/install).

2. Install and open **Docker Desktop for Windows**. Enable **Use WSL 2 based
   engine**, then enable **Ubuntu** under **Settings → Resources → WSL
   Integration** and apply the changes.
   See [Docker's WSL setup](https://docs.docker.com/desktop/features/wsl/).

3. Run the remaining commands in the **Ubuntu terminal**. Install the tools:

   ```bash
   sudo apt update
   sudo apt install -y git curl
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source "$HOME/.local/bin/env"
   docker compose version
   ```

   Native source installs also require Node.js 24 and npm on PATH. The production
   sandbox setup reuses the application image and does not need them on the host.
   If Docker is unavailable, check the Ubuntu integration setting from the previous step.

4. Create a project folder inside Ubuntu:

   ```bash
   mkdir -p ~/projects
   cd ~/projects
   ```

   Follow **steps 2–4 above** to download the chatbot repository and prepare
   the settings and search database. Keep the checkout under `~/projects`
   for Docker bind mounts.

5. From `~/projects/juena-chatbot`, run `./juena up`, then `./juena ps`
   and `./juena health`. Open **<http://localhost:9501>** in your Windows
   browser and click **Sign in (development)**. Stop with `./juena down`.

## Other setups

- **Linux:** install Docker with Compose, Git and uv. Follow steps 2–6. Native source installs require Node.js 24 and npm. Optional scientific execution uses the [OpenSandbox installation](../sandbox/SANDBOX.md).
- **OpenAI for chat:** use the OpenAI settings in [env.example](../../env.example).
  Repository search still needs the Blablador key in the chatbot `.env`.
- **FZJ login or a shared server:** use the [login setup guide](../sign-in/SAML-IFFLOGIN.md)
  and [sandbox deployment guide](../sandbox/SANDBOX.md).
- **Tracing every chat:** set `LANGFUSE_TRACING=true`, then run `./juena langfuse-up` for a Langfuse server on
  <http://localhost:3000>; see the [Langfuse guide](../langfuse/LANGFUSE.md).
- **More settings:** see [env.example](../../env.example).
- **Development checks:** run `./juena test`. Run `./juena test-integration`
  for the database checks.
