"""Authentication seam for the PHATPSY 2.0 REST API.

Phase 1 runs single-user local first: ``LocalAllowAllAuthProvider`` allows all
local requests and returns a ``Principal`` with ``auth_scheme="local"``.

The seam (``Principal`` + ``AuthProvider`` + ``require_principal``) is shaped so
OAuth2 providers — Client Credentials for the web frontend and Authorization
Code + PKCE (Google SSO) for console users — plug in cleanly at a single check
site without modifying any route handler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

from fastapi import Request


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity passed to every route via ``require_principal``."""

    subject: str
    auth_scheme: str = "local"
    scopes: Tuple[str, ...] = ("phatpsy:read", "phatpsy:write")
    email: Optional[str] = None
    client_id: Optional[str] = None


class AuthProvider(Protocol):
    """Pluggable auth provider interface (local allow-all now; OAuth2 later)."""

    def authenticate(self, request: Request) -> Principal:
        """Validate the incoming request and return its ``Principal``."""
        ...


class LocalAllowAllAuthProvider:
    """Default Stage 1 single-user local provider (allows all local requests)."""

    scheme_name: str = "local"

    def authenticate(self, request: Request) -> Principal:
        return Principal(
            subject="local-user",
            auth_scheme=self.scheme_name,
            scopes=("phatpsy:read", "phatpsy:write"),
        )


def require_principal(request: Request) -> Principal:
    """FastAPI dependency enforcing the single authentication check site."""
    provider: AuthProvider = getattr(
        request.app.state, "auth_provider", LocalAllowAllAuthProvider()
    )
    return provider.authenticate(request)
