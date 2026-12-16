# my-agent — Qwen4 coding agent on Ollama
#
# Common tasks. Run `make help` to list them.

.PHONY: help test test-unit test-integration serve dev run check

AGENT := langgraph_agent.py
HOST  := 127.0.0.1
PORT  := 8000

help:
	@echo "my-agent — Qwen4 coding agent on Ollama"
	@echo ""
	@echo "  make test                 Run the full test suite"
	@echo "  make test-unit            Run unit tests only (fast)"
	@echo "  make test-integration     Run integration tests only"
	@echo "  make serve                Run the API server on $(HOST):$(PORT)"
	@echo "  make dev                  Run the API server with auto-reload"
	@echo "  make run PROMPT=\"task\"    Run the CLI agent (workspace = current dir)"
	@echo "  make check                Run the test suite"
	@echo ""
	@echo "Override host/port:  make serve HOST=0.0.0.0 PORT=9000"

test:
	uv run pytest

test-unit:
	uv run pytest -m "not integration"

test-integration:
	uv run pytest -m integration

serve:
	uv run uvicorn server:app --host $(HOST) --port $(PORT)

dev:
	uv run uvicorn server:app --host $(HOST) --port $(PORT) --reload

run:
	uv run $(AGENT) "$(PROMPT)"

check: test