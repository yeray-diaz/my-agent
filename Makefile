# my-agent — Qwen4 coding agent on Ollama
#
# Common tasks. Run `make help` to list them.

.PHONY: help test test-unit test-integration serve dev run

AGENT  := langgraph_agent.py
SERVER := server:app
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
# but make it loud in CI logs so a dropped/renamed marker can't pass silently
test-integration:
	uv run pytest -m integration $(PYTEST_ARGS) || { [ $$? -eq 5 ] && echo "::warning::no integration tests collected"; }

serve:
	$(UVICORN) --host $(HOST) --port $(PORT)

dev:
	$(UVICORN) --host $(HOST) --port $(PORT) --reload --reload-exclude '.venv/*'

# PROMPT is read from the environment (never interpolated by make), so
# quotes, $vars and backticks in the task text are passed through literally.
run:
	@test -n "$${PROMPT:-}" || { echo 'Usage: PROMPT="task" make run' >&2; exit 1; }
	uv run $(AGENT) -- "$$PROMPT"
