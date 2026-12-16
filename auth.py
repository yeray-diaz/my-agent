"""JWT authentication and per-session ownership helpers.

Auth model
----------
- ``POST /token`` mints a signed JWT, gated by a pre-shared ``api_key``.
- Session endpoints require ``Authorization: Bearer <jwt>``; the token's ``sub``
  claim is the request's **owner**.
- If ``jwt_secret`` is empty, auth is disabled (dev mode) and every request is
  treated as a single ``DEV_OWNER``.

Per-session isolation
---------------------
Every checkpoint is namespaced by its owner: ``checkpoint_thread_id(owner,
thread_id)`` returns ``"<owner>:<thread_id>"``. Because the graph is only ever
addressed under the *requester's* namespace, one owner can never read or resume
another owner's session — the ids simply live in different namespaces.
"""
from __future__ import annotations

import time
from typing import Optional

import jwt

from settings import AgentSettings

ALGORITHM = "HS256"
DEV_OWNER = "default"  # owner used when auth is disabled (empty jwt_secret)


def create_token(sub: str, settings: AgentSettings) -> tuple[str, int]:
    """Mint a JWT for ``sub``. Returns ``(token, ttl_seconds)``."""
    now = int(time.time())
    payload = {"sub": sub, "iat": now, "exp": now + settings.jwt_ttl_seconds}
    token = jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)
    return token, settings.jwt_ttl_seconds


def verify_token(token: str, settings: AgentSettings) -> Optional[str]:
    """Return the token's ``sub`` if valid, else ``None``."""
    if not settings.jwt_secret:
        return None
    try:
        return jwt.decode(token, settings.jwt_secret,
                          algorithms=[ALGORITHM]).get("sub")
    except jwt.PyJWTError:
        return None


def checkpoint_thread_id(owner: str, thread_id: str) -> str:
    """Namespace a public thread_id by its owner so sessions can't be crossed.

    Injectivity: ``owner`` comes from ``TokenIn.sub``, which is constrained to
    ``[A-Za-z0-9._-]{1,64}`` at mint time — it can never contain the ``:``
    delimiter, so no two (owner, thread_id) pairs can produce the same key.
    """
    return f"{owner}:{thread_id}"