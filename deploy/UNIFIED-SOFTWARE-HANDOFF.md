# Software specialist handoff

Work in `juena-chatbot` on `feature/unified-software-specialist`, based on `b6b6f9b`.
Keep the existing `juena-core` pin at `d85d2a4`. No database migration or new client
endpoint is required. Rebuild both the application and the scientific worker.

## How a turn runs

The supervisor delegates the whole objective once. `OneSoftwareTask` in
[`juena_agent.py`](../src/juena/agents/juena_agent.py) combines simultaneous
software delegations before the model update reaches the activity stream. Other
specialists and later follow-ups remain separate.

[DeepSeek](../src/juena/agents/specialists/software/agent.py) plans one or more
tool calls per turn in its existing LangGraph agent. It can ask for more evidence
after a batch completes. It receives each tool result and sends one
`SpecialistReport` back to the supervisor. No separate fitting agent is registered.

| Foreground tool | Inputs and evidence |
| --- | --- |
| `research_repository` | `repo`, `query`. Returns a Python declaration, path, revision, line and first docstring line when supported. |
| `verify_call` | `repo`, `query` with an exact caller such as `RadiusOfGyration.run_step`. Returns the import, call site and target declaration. |
| `inspect_data` | Absolute staged CSV `path`. Returns row count, ranges and nonpositive sigma count. |
| `plot_data` | One `path`. Returns a raw error-bar PNG. |
| `fit_data` | One to three CSV `paths`, `model`, numerical `start`, `lower`, `upper`, optional `shared_rg`. Produces a standalone Python script, JSON and residual PNG per fit. |

[Source research](../src/juena/tools/source_research.py) uses a fresh subgraph
invocation for each question. It checks up to five retrieved Python files and up
to five imported targets using Git objects at the RAG revision. Blablador
`alias-fast` receives the question and candidate records and can select one index
or abstain. A static call proves a source relationship only. A missing clone,
ambiguous binding, unavailable revision or invalid selection leaves a gap for
ordinary retrieval. Keep credentials in the existing runtime lookup.

[Analysis tools](../src/juena/tools/sans.py) use the authenticated run's sandbox.
The sandbox serializes commands. One independent batch runs up to three
subprocesses in separate working directories inside one command, using identical
settings. Publication starts only after all calculations succeed. A joint
Guinier fit uses one optimizer with one intensity per file and one shared radius.
See [the prompt](../src/juena/agents/specialists/software/FITTING.md) for units,
equations and restrictions. Other models, ranges or weighting use ordinary
sandbox Python. A failed or unsupported calculation cannot justify a result.

## Frontend agent

- Start in [events.ts](../frontend/src/events.ts), [conversation.ts](../frontend/src/conversation.ts)
  and [Thread.tsx](../frontend/src/Thread.tsx). Continue matching `status` events
  by `tool_call_id`. `tool_call` starts a step, `tool` finishes it, `failed`
  marks failure and `from_subagent` controls nesting. Completions can arrive
  out of order. A batch of independent fits is one tool step.
- Render the server labels and existing `sandbox_status` events. Raw worker
  output and the selector's tokens are internal. Use `artifact` events and
  `message.custom_data.artifacts` on replay. Deduplicate by artifact identity
  and workspace path. Use `artifactAddress(artifact_id)` for downloads.
- Verify that two independent fits give two plots, two JSON files and two
  scripts after refresh. A shared fit gives one of each. Keep clarification,
  Stop and retry usable. Check that failed or cancelled runs leave no spinning
  steps or misleading success indicators.

## Backend agent

- Review [stream policy](../src/juena/server/service.py) and
  [activity labels](../src/juena/server/tool_labels.py). Preserve the five
  silent tool payloads. Keep source records separate from server verification
  of execution and artifact delivery. One batch has one execution event.
- Follow [SANDBOX.md](SANDBOX.md) for the target installation. Drain active runs
  before cutover. Rebuild the worker from `deploy/sandbox/Dockerfile`, verify the
  configured image ID and deploy the matching app. Keep the prior app and
  worker pair for rollback. The standard sandbox smoke covers other operations,
  so run the CSV checks below on the actual provider too.
- Verify that repository clones contain the indexed commits. With the sandbox
  disabled, SANS tools and their instructions must disappear. Background jobs
  retain their previous tools. Check cross-user access denial, Stop during a
  batch, failed publication, missing inputs and an unavailable selector.

## Acceptance checks

Run from the chatbot checkout with the locked development dependencies.

```sh
uv run --locked --extra dev pytest tests/test_software_workflow.py tests/test_sans.py tests/test_specialists.py tests/test_tool_labels.py tests/test_agent_prompts.py
npm --prefix frontend test
```

For browser checks, upload two CSVs with columns `q,I,sigma` and positive errors.
Use the synthetic curves in [test_sans.py](../tests/test_sans.py) for known
answers. For the shared test, generate both curves with the same radius.

> Fit @a.csv and @b.csv independently in parallel with all rows. Use
> I(q) = I0 exp(−(q Rg)²/3) + 0.2 with q in Å⁻¹ and I and absolute independent
> one-sigma errors in cm⁻¹. Use starts [40,25], lower [0,5], upper [150,60].
> Return uncertainties without rescaling, reduced chi-square, scripts, JSON
> and residual plots.

1. Repeat with shared Rg, starts `[40,40,25]`, lower `[0,0,5]`, upper
   `[150,150,60]`. Confirm one shared estimate. An active bound must suppress
   local standard errors and carry a warning.
2. Ask for the exact JScatter `guinier` declaration and the nonpositive error
   count before fitting. Check that the fit waits for both. Repeat with a zero
   sigma and confirm no fabricated uncertainty or partial batch.
3. Ask which imported functions MDANSE's `MeanSquareDisplacement.run_step` and
   `RadiusOfGyration.run_step` call. Inspect path and line citations against the
   active revision. Follow up with another question to confirm fresh evidence.

## What was verified locally

Real Blablador, local JüNA RAG and an isolated Docker adapter exercised the
application graph with synthetic data. The sphere, joint and independent fit
values, unscaled errors and reduced chi-squared matched separate numerical
references. One early independent request used custom Python. After prompt
tuning, two routing checks picked one batch each, delivered six files and took
18.43 s and 16.72 s. Those checks accepted only the fixed worker command.
Tool selection remains model-driven. These runs do not establish production
latency. Temporary evaluation runners were removed. The application tests
above cover the behavior without needing those runners.

Live OpenSandbox, authenticated browser streaming, persistent replay, Stop
and cross-user isolation still need acceptance on the target deployment.
