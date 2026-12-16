# my-agent

A Qwen4 coding agent on Ollama, built on LangGraph:

- **`cli.py`** — run the agent from a terminal (single-shot task or REPL).
- **`server.py`** — FastAPI HTTP server exposing the same agent as an API,
  with sessions and human-in-the-loop command approvals over HTTP.
- **`agent.py`** — the agent itself: tool wrappers + graph construction.
- **`tools.py`** — the tool implementations (file I/O, search, shell).
- **`prompts.py`** / **`settings.py`** / **`logging_config.py`** — prompt,
  configuration, and logging.

## Usage

Run from the directory you want the agent to work in (that becomes its
workspace).

### CLI

```bash
cd ~/Documents/Default Project

uv run --project my-agent my-agent/cli.py "fix the failing tests"  # single-shot
uv run --project my-agent my-agent/cli.py                          # interactive REPL
```

(`uv run --project` uses the venv in `my-agent/` but keeps your current
directory as the workspace.)

Two LangGraph features it uses:

- **Checkpointer (sessions, MongoDB)** — every graph step is saved to
  MongoDB so a conversation can be resumed by session name in a new process:
  `uv run --project my-agent my-agent/cli.py --session work "back to it"`
- **`interrupt()` approvals** — `run_command` pauses the graph and waits for
  your approval instead of prompting inside the tool. The process could even
  exit and be resumed later; the pending approval lives in the checkpoint.

## Configuration (Pydantic)

The langgraph version's settings live in `settings.py` as a typed Pydantic
model. Values are resolved in this order (later wins):

1. defaults in `settings.py`
2. a `.env` file in the working directory (see `.env.example`)
3. environment variables prefixed `AGENT_`
4. command-line flags

| Setting | Env var | Default | Meaning |
|---|---|---|---|
| `model` | `AGENT_MODEL` | `qwen4:35b-a3b-dflash2-nvfp4` | Ollama model |
| `ollama_host` | `AGENT_OLLAMA_HOST` | `http://localhost:11434` | Ollama URL |
| `think` | `AGENT_THINK` | `true` | Reasoning mode (bool) |
| `num_ctx` | `AGENT_NUM_CTX` | `32768` | Context window |
| `auto_yes` | `AGENT_AUTO_YES` | `false` | Skip command approvals |
| `recursion_limit` | `AGENT_RECURSION_LIMIT` | `60` | Max graph steps |
| `mongodb_uri` | `AGENT_MONGODB_URI` | `mongodb://localhost:27017` | Checkpoint store |
| `mongodb_db` | `AGENT_MONGODB_DB` | `my_agent` | Checkpoint database |
| `log_format` | `AGENT_LOG_FORMAT` | `console` | `console` (readable) or `json` (one JSON object per line) |
| `log_level` | `AGENT_LOG_LEVEL` | `INFO` | `DEBUG`/`INFO`/`WARNING`/`ERROR` |
| `jwt_secret` | `AGENT_JWT_SECRET` | *(empty)* | HMAC key; empty disables auth. Must be ≥ 32 bytes if set |
| `jwt_ttl_seconds` | `AGENT_JWT_TTL_SECONDS` | `3600` | Issued-token lifetime |
| `api_key` | `AGENT_API_KEY` | *(empty)* | Pre-shared key required to mint tokens at `/token` |

```bash
# env var override
AGENT_MONGODB_DB=prod_agents uv run --project my-agent my-agent/cli.py "task"

# or copy .env.example to .env and edit it
cp my-agent/.env.example .env
```

Invalid values fail fast at startup with a `ValidationError` (e.g. a negative
`num_ctx`), and `ollama_host` is normalized whether you pass a bare
`host:port` or a full URL.

## Logging (structlog)

All output goes through a structured logger (`logging_config.py`) instead of
`print`. Every event carries bound context — `session`, `model`, `workspace`
— so events from one run are correlated and easy to filter.

Emitted events: `agent_start`, `tool_call`, `tool_result` (debug),
`thinking` (debug), `response`, `approval_requested` / `approval_resolved`,
`session_reset`, `turn_failed`, `repl_ready`.

```bash
# readable key-value output (default)
uv run --project my-agent my-agent/cli.py "task"

# one JSON object per line — pipe to jq, a log shipper, etc.
AGENT_LOG_FORMAT=json AGENT_LOG_LEVEL=DEBUG \
  uv run --project my-agent my-agent/cli.py "task" | jq -c 'select(.level=="info")'

# see the model's reasoning and tool results
AGENT_LOG_LEVEL=DEBUG uv run --project my-agent my-agent/cli.py "task"
```

To add your own events anywhere in the code:

```python
import structlog
log = structlog.get_logger()
log.info("event_name", key1="value", key2=42)
```

### Flags (langgraph version)

| Flag | Meaning |
|---|---|
| `--model` | Override `AGENT_MODEL` |
| `--think on\|off` | Override `AGENT_THINK` |
| `--yes` | Auto-approve shell commands (override `AGENT_AUTO_YES`) |
| `--session NAME` | Thread id; reuse to resume a conversation |

## Web server (FastAPI)

`server.py` exposes the LangGraph agent as an HTTP API. Because the MongoDB
checkpointer already persists agent state by `thread_id`, a turn that needs a
command approval simply **pauses between requests** and resumes when you POST
the decision — no stdin, no long-lived connection.

```bash
cd ~/Documents/Default Project
uv run --project my-agent uvicorn server:app --app-dir my-agent --port 8000
# interactive API docs at http://127.0.0.1:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check (public) |
| `POST /token` | Mint a JWT, gated by `X-API-Key` |
| `POST /sessions` | Generate a fresh `thread_id` (returns `{"thread_id": "..."}`) |
| `POST /sessions/{thread_id}/messages` | Send a task; runs until the agent finishes **or** needs an approval (JSON) |
| `POST /sessions/{thread_id}/approvals` | Approve/deny pending commands (`{"decisions": {"<id>": true}}`) and continue (JSON) |
| `POST /sessions/{thread_id}/messages/stream` | Same as `messages`, but returns a live **SSE** stream |
| `POST /sessions/{thread_id}/approvals/stream` | Same as `approvals`, but returns a live **SSE** stream |

All `/sessions*` endpoints require `Authorization: Bearer <jwt>` when auth is
enabled (see [Auth](#auth--session-isolation)). The endpoints are **async** and
share one agent runner. The JSON variants collect the whole turn and return a
single result; the `/stream` variants emit Server-Sent Events as the agent works.

The JSON endpoints return:

```json
// finished
{"status": "complete", "response": "...", "events": [...]}

// paused on a command approval
{"status": "awaiting_approval",
 "approvals": [{"id": "ea8c...", "command": "echo hi"}],
 "events": [...]}
```

### Streaming (SSE)

The `/stream` endpoints return `text/event-stream`. Each tool call and result
is emitted as it happens, ending with a terminal `status` event:

```
event: tool_call
data: {"type": "tool_call", "tool": "run_command", "args": {"command": "echo hi"}}

event: tool_result
data: {"type": "tool_result", "tool": "run_command", "result": "exit code: 0\nhi\n"}

event: status
data: {"status": "complete", "response": "The output was: hi", "events": []}
```

Watch it live with `curl`:

```bash
curl -N -X POST http://127.0.0.1:8000/sessions/<thread_id>/messages/stream \
  -H 'Content-Type: application/json' \
  -d '{"message": "Use run_command to run: echo hi"}'
```

The approval flow works the same over SSE: the `messages/stream` call ends with
a `status` event whose `status` is `awaiting_approval`, then you POST the
decision to `approvals/stream` to resume.

Example flow:

```bash
# 0. get a thread_id (or just make up any unique string)
curl -sX POST http://127.0.0.1:8000/sessions
# -> {"thread_id": "0286b8e49f9844d382012e250c6304c8"}

# 1. send a task that runs a shell command
curl -sX POST http://127.0.0.1:8000/sessions/<thread_id>/messages \
  -H 'Content-Type: application/json' \
  -d '{"message": "Use run_command to run: echo hi"}'
# -> {"status": "awaiting_approval", "approvals": [{"id": "...", "command": "echo hi"}]}

# 2. approve it (id from the response above)
curl -sX POST http://127.0.0.1:8000/sessions/<thread_id>/approvals \
  -H 'Content-Type: application/json' \
  -d '{"decisions": {"<id>": true}}'
# -> {"status": "complete", "response": "The output was: hi ..."}
```

Notes:
- `AGENT_AUTO_YES=true` skips approvals entirely (commands run without pausing).
- Reuse a `thread_id` to continue a conversation; the checkpoint loads it.
- Endpoints are async (LangGraph `astream`), so many turns can be in flight
  without tying up threads. Use the `/stream` variants to watch a turn live.

### Auth & session isolation

Set `AGENT_JWT_SECRET` (≥ 32 bytes) and `AGENT_API_KEY` to turn auth on. With
an empty `AGENT_JWT_SECRET`, auth is **disabled** and every request acts as a
single default owner (fine for local dev).

```bash
# 1. mint a token for an identity ("alice"), using the api key
curl -sX POST http://127.0.0.1:8000/token \
  -H 'Content-Type: application/json' -H "X-API-Key: $AGENT_API_KEY" \
  -d '{"sub": "alice"}'
# -> {"access_token": "...", "token_type": "bearer", "expires_in": 3600}

# 2. use it on the session endpoints
curl -sX POST http://127.0.0.1:8000/sessions/<thread_id>/messages \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer <token>' \
  -d '{"message": "..."}'
```

**Per-session isolation:** every checkpoint is namespaced by the token's `sub`
(`<owner>:<thread_id>`). The graph is only ever addressed under the
requester's namespace, so one identity can never read or resume another's
session — even if they guess the same `thread_id`. Two users posting to
`/sessions/abc/messages` get two completely separate conversations.
`sub` is constrained to `[A-Za-z0-9._-]{1,64}` at mint time, so it can never
contain the `:` delimiter and the namespace composition is injective — no
two identities can collide on the same checkpoint key.

**Upgrade note:** enabling auth namespaces checkpoint keys. Threads written
before that (bare `thread_id`) become unreachable afterwards — their history
is not deleted, just orphaned in MongoDB. No migration for pre-production
state.

**Token lifecycle:** tokens are stateless JWTs with a TTL
(`AGENT_JWT_TTL_SECONDS`, default 3600s) and cannot be revoked
individually. If the API key leaks, already-minted tokens stay valid until
they expire; the only remediation is rotating `AGENT_JWT_SECRET`, which
invalidates every token.

Config: `AGENT_JWT_SECRET`, `AGENT_API_KEY`, `AGENT_JWT_TTL_SECONDS` (default
3600). A non-empty secret shorter than 32 bytes is rejected at startup.

### Safety model

- File tools are sandboxed to the workspace (paths escaping it are rejected).
- `run_command` asks for confirmation each time, unless `--yes` is passed
  (in non-interactive mode it refuses unless `--yes` is given).
- Tool output is truncated to keep context bounded; the graph stops at
  `AGENT_RECURSION_LIMIT` supersteps (default 60).

## How it works

1. Your task goes to Ollama's `/api/chat` with five tool definitions
   (`read_file`, `write_file`, `list_dir`, `search_files`, `run_command`).
2. The model streams back text, thinking, and/or `tool_calls`.
3. Each tool call is executed locally; the result is appended as a `tool`
   message and the loop continues.
4. When the model answers without tool calls, the task is done.

That's the whole agent loop — the same shape as the Claude Agent SDK, minus
the bundled binary.

## Tests

```bash
cd ~/Documents/Default Project/my-agent

uv run pytest                 # everything (34 tests, <1s)
uv run pytest -m integration  # only integration tests
uv run pytest -m "not integration"  # only fast unit tests
uv run pytest -v               # verbose
```

Layout under `tests/`:

- **Unit** — `test_settings.py` (config loading/validation), `test_tools.py`
  (path sandboxing + each tool). No external services.
- **Integration** (`-m integration`) — `test_agent.py` (agent loop + the
  approval/interrupt flow), `test_server.py` (HTTP + SSE endpoints). These
  drive the real graph and tools but inject a **fake model** (`fakes.py`) and
  an **in-memory checkpointer**, so they stay fast and deterministic — no
  Ollama, no MongoDB.

`build_graph()` accepts optional `model`/`checkpointer` arguments purely for
this injection; production callers omit them and get the real thing.