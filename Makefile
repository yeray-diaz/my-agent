# my-agent — Qwen4 coding agent on Ollama
#
# Common tasks. Run `make help` to list them.

.PHONY: help test test-unit test-integration serve dev run

AGENT  := langgraph_agent.py
SERVER := server:app
# HOST/PORT are overridable from the command line and the environment; an
# ambient HOST=0.0.0.0 would expose the (unauthenticated) API — beware.
HOST   ?= 127.0.0.1
PORT   ?= 8000

UVICORN := uv run uvicorn $(SERVER)
# Extra pytest arguments, e.g. make test PYTEST_ARGS="-k foo -x"
PYTEST_ARGS ?=

help:
	@echo "my-agent — Qwen4 coding agent on Ollama"
	@echo ""
	@echo "  make test                 Run the full test suite"
	@echo "  make test-unit            Run unit tests only (fast)"
	@echo "  make test-integration     Run integration tests only"
	@echo "  make serve                Run the API server on $(HOST):$(PORT)"
	@echo "  make dev                  Run the API server with auto-reload"
	@echo "  make run                  Run the CLI agent: PROMPT=\"task\" make run"
	@echo ""
	@echo "Override host/port:  make serve PORT=9000"
	@echo "                     (bind 0.0.0.0 only on trusted networks — no auth)"

test:
	uv run pytest $(PYTEST_ARGS)

test-unit:
	uv run pytest -m "not integration" $(PYTEST_ARGS)

# exit code 5 = no tests collected; treat that as a no-op, not a failure,
# but warn loudly so a dropped/renamed marker can't pass silently. (Plain
# text rather than the GHA ::warning:: annotation, which is meaningless
# elsewhere. --strict-markers already turns marker typos into hard errors.)
test-integration:
	uv run pytest -m integration $(PYTEST_ARGS) || { [ $$? -eq 5 ] && echo "WARNING: no integration tests collected — check the 'integration' marker"; }

serve:
	$(UVICORN) --host $(HOST) --port $(PORT)

dev:
	$(UVICORN) --host $(HOST) --port $(PORT) --reload --reload-exclude '.venv/*'

# export makes both spellings work: `PROMPT="task" make run` (env form —
# the value reaches the shell untouched, so quotes, $vars and backticks are
# literal) and `make run PROMPT="task"` (command-line form — quotes and
# backticks survive, but note make itself expands $VAR/$(...) references in
# command-line values, so prefer the env form for prompts containing "$").
export PROMPT

run:
	@test -n "$${PROMPT:-}" || { echo 'Usage: make run PROMPT="task"  (or PROMPT="task" make run)' >&2; exit 1; }
	uv run $(AGENT) -- "$$PROMPT"
