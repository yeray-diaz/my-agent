"""Pydantic-powered configuration for the agent.

All settings have sensible defaults and can be overridden by, in increasing
order of priority:

1. defaults defined here
2. a ``.env`` file in the working directory
3. environment variables (prefixed ``AGENT_``)
4. command-line flags (applied in ``cli.main``)

Example::

    AGENT_MODEL=qwen4:35b-a3b-dflash2-nvfp4 \\
    AGENT_MONGODB_URI=mongodb://localhost:27017 \\
    uv run --project my-agent my-agent/cli.py "task"
"""
from __future__ import annotations

from typing import Literal

from pydantic import field_validator, model_validator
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

    # --- auth (JWT) ---
    # An empty jwt_secret disables auth entirely (dev mode): every request is
    # treated as a single default owner. Set it to enforce JWT auth.
    jwt_secret: str = ""
    jwt_ttl_seconds: int = 3600   # issued-token lifetime
    api_key: str = ""             # pre-shared key required to mint tokens at /token

    @field_validator("ollama_host")
    @classmethod
    def _normalize_host(cls, value: str) -> str:
        """Accept 'host:port' or a full URL; always return a URL."""
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            value = "http://" + value
        return value

    @field_validator("num_ctx", "recursion_limit", "jwt_ttl_seconds")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be a positive integer")
        return value

    @field_validator("jwt_secret")
    @classmethod
    def _strong_secret(cls, value: str) -> str:
        # Empty disables auth (dev). A non-empty HMAC key must be >= 32 bytes
        # for HS256 (RFC 7518 §3.2).
        if value and len(value.encode()) < 32:
            raise ValueError("jwt_secret must be empty (auth off) or >= 32 bytes")
        return value

    @model_validator(mode="after")
    def _api_key_required_when_auth_on(self):
        # Fail fast at config time: jwt_secret set with an empty api_key would
        # brick /token (403 for everyone, no way to obtain a credential) while
        # /health still reports green — a silent outage.
        if self.jwt_secret and not self.api_key:
            raise ValueError("api_key is required when jwt_secret is set")
        return self