"""Pydantic-powered configuration for the agent.

All settings have sensible defaults and can be overridden by, in increasing
order of priority:

1. defaults defined here
2. a ``.env`` file in the working directory
3. environment variables (prefixed ``AGENT_``)
4. command-line flags (applied in ``langgraph_agent.main``)

Example::

    AGENT_MODEL=qwen4:35b-a3b-dflash2-nvfp4 \\
    AGENT_MONGODB_URI=mongodb://localhost:27017 \\
    uv run --project my-agent my-agent/langgraph_agent.py "task"
"""
from __future__ import annotations

from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    """Typed, validated agent configuration."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- model / inference ---
    model: str = "qwen4:35b-a3b-dflash2-nvfp4"
    ollama_host: str = "http://localhost:11434"
    think: bool = True          # reasoning mode (langchain-ollama: bool)
    num_ctx: int = 32_768       # context window requested from Ollama

    # --- behaviour ---
    auto_yes: bool = False      # skip shell-command approval prompts
    recursion_limit: int = 60   # langgraph supersteps (~2 per agent turn)

    # --- checkpoint storage ---
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "my_agent"

    # --- logging ---
    log_format: Literal["console", "json"] = "console"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("ollama_host")
    @classmethod
    def _normalize_host(cls, value: str) -> str:
        """Accept 'host:port' or a full URL; always return a URL."""
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            value = "http://" + value
        return value

    @field_validator("num_ctx", "recursion_limit")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be a positive integer")
        return value