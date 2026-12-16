"""The coding agent: LangChain tool wrappers + graph construction.

This module defines *what* the agent is (its tools and graph). Running it is a
separate concern: see ``cli.py`` (terminal) and ``server.py`` (HTTP).

- ``AUTO_YES`` skips the shell-command approval interrupt (set by the entry
  point from settings / CLI flags).
- ``build_graph`` wires the model, tools, and checkpointer together. The
  optional ``model`` / ``checkpointer`` arguments exist for testing.
"""
from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import interrupt
from pymongo import MongoClient

from prompts import system_prompt
from settings import AgentSettings
from tools import (
    tool_list_dir,
    tool_read_file,
    tool_run_command,
    tool_search_files,
    tool_write_file,
)

# Set by the entry point (cli.py / server.py); when True, run_command executes
# without pausing for approval.
AUTO_YES = False


# ---------------------------------------------------------------- tools

@tool
def read_file(path: str, offset: int = 1, limit: int = 2000) -> str:
    """Read a text file. Returns its contents with line numbers."""
    return tool_read_file({"path": path, "offset": offset, "limit": limit})


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file, creating it (and parent dirs) if needed. Overwrites existing files."""
    return tool_write_file({"path": path, "content": content})


@tool
def list_dir(path: str = ".") -> str:
    """List the entries of a directory."""
    return tool_list_dir({"path": path})


@tool
def search_files(pattern: str, path: str = ".") -> str:
    """Search file contents for a regex pattern. Returns matching lines as path:line: text."""
    return tool_search_files({"pattern": pattern, "path": path})


@tool
def run_command(command: str) -> str:
    """Run a shell command in the workspace directory and return its output."""
    if not AUTO_YES:
        # Pause the graph right here. The state (including this message) is
        # checkpointed; the caller resumes us with Command(resume=True/False).
        approved = interrupt({"command": command})
        if not approved:
            return ("Error: the user did not approve this command. "
                    "Do not retry the same command; find another approach.")
    return tool_run_command({"command": command})


TOOLS = [read_file, write_file, list_dir, search_files, run_command]


# ---------------------------------------------------------------- graph

def build_graph(settings: AgentSettings, model=None, checkpointer=None):
    """Build the compiled LangGraph agent (model + tools + checkpointer).

    Shared by the CLI (cli.py) and the FastAPI server (server.py). The optional
    ``model`` and ``checkpointer`` arguments exist for testing; production
    callers omit them and get ChatOllama + a MongoDB checkpointer.
    """
    if model is None:
        model = ChatOllama(
            model=settings.model,
            base_url=settings.ollama_host,
            num_ctx=settings.num_ctx,
            reasoning=settings.think,
        )
    if checkpointer is None:
        client = MongoClient(settings.mongodb_uri)
        checkpointer = MongoDBSaver(client, db_name=settings.mongodb_db)
    return create_agent(model, TOOLS, system_prompt=system_prompt(),
                        checkpointer=checkpointer)


if __name__ == "__main__":
    raise SystemExit(
        "agent.py is a library module — run the CLI instead: ./cli.py "
        "(or: uv run cli.py)"
    )
