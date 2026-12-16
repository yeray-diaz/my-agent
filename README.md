# my-agent

The same Qwen4 coding agent on Ollama, in three forms:

1. **`agent.py`** — stdlib-only reference implementation (no dependencies).
2. **`langgraph_agent.py`** — LangGraph/LangChain CLI reusing the same tools,
   for when you want the framework your team uses.
3. **`server.py`** — FastAPI HTTP server exposing the LangGraph agent as an
   API, with sessions and human-in-the-loop command approvals over HTTP.

## Usage

Run either from the directory you want the agent to work in (that becomes
its workspace).

### Stdlib version

```bash
cd ~/Documents/Default Project

python3 my-agent/agent.py "fix the failing tests"   # single-shot task
python3 my-agent/agent.py                           # interactive REPL
```

### LangGraph version

```bash
cd ~/Documents/Default Project

uv run --project my-agent my-agent/langgraph_agent.py "fix the failing tests"
uv run --project my-agent my-agent/langgraph_agent.py   # interactive REPL
```

(`uv run --project` uses the venv in `my-agent/` but keeps your current
directory as the workspace.)

Two LangGraph features it uses that the stdlib version can't:

- **Checkpointer (sessions, MongoDB)** — every graph step is saved to
  MongoDB so a conversation can be resumed by session name in a new process:
  `uv run --project my-agent my-agent/langgraph_agent.py --session work "back to it"`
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

```bash
# env var override
AGENT_MONGODB_DB=prod_agents uv run --project my-agent my-agent/langgraph_agent.py "task"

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
uv run --project my-agent my-agent/langgraph_agent.py "task"

# one JSON object per line — pipe to jq, a log shipper, etc.
AGENT_LOG_FORMAT=json AGENT_LOG_LEVEL=DEBUG \
  uv run --project my-agent my-agent/langgraph_agent.py "task" | jq -c 'select(.level=="info")'

# see the model's reasoning and tool results
AGENT_LOG_LEVEL=DEBUG uv run --project my-agent my-agent/langgraph_agent.py "task"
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
| `GET /health` | Liveness check |
| `POST /sessions` | Generate a fresh `thread_id` (returns `{"thread_id": "..."}`) |
| `POST /sessions/{thread_id}/messages` | Send a task; runs until the agent finishes **or** needs an approval |
| `POST /sessions/{thread_id}/approvals` | Approve/deny pending commands (`{"decisions": {"<id>": true}}`) and continue |

Both endpoints return the same shape:

```json
// finished
{"status": "complete", "response": "...", "events": [...]}

// paused on a command approval
{"status": "awaiting_approval",
 "approvals": [{"id": "ea8c...", "command": "echo hi"}],
 "events": [...]}
```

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
- Endpoints are synchronous (FastAPI runs them in a threadpool). For high
  concurrency or streaming, move to async LangGraph + SSE — see next steps.

### Safety model

- File tools are sandboxed to the workspace (paths escaping it are rejected).
- `run_command` asks for confirmation each time, unless `--yes` is passed
  (in non-interactive mode it refuses unless `--yes` is given).
- Tool output is truncated to keep context bounded; the loop stops after 40
  turns.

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

uv run pytest                 # everything (32 tests, <1s)
uv run pytest -m integration  # only integration tests
uv run pytest -m "not integration"  # only fast unit tests
uv run pytest -v               # verbose
```

Layout under `tests/`:

- **Unit** — `test_settings.py` (config loading/validation), `test_tools.py`
  (path sandboxing + each tool). No external services.
- **Integration** (`-m integration`) — `test_agent.py` (agent loop + the
  approval/interrupt flow), `test_server.py` (HTTP endpoints). These drive the
  real graph and tools but inject a **fake model** (`fakes.py`) and an
  **in-memory checkpointer**, so they stay fast and deterministic — no Ollama,
  no MongoDB.

`build_graph()` accepts optional `model`/`checkpointer` arguments purely for
this injection; production callers omit them and get the real thing.