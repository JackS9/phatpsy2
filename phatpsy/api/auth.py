"""Authentication seam and providers for the PHATPSY 2.0 REST API.

Supports four authentication modes configured via ``APIConfig.auth_mode``
(``PHATPSY_AUTH_MODE``):

- ``local`` (default): ``LocalAllowAllAuthProvider`` allows all local requests
  and returns ``Principal(subject="local-user", auth_scheme="local")``.
- ``iap``: ``IAPAuthProvider`` verifies Google Cloud IAP JWT assertions from
  the ``X-Goog-IAP-JWT-Assertion`` header against ``PHATPSY_IAP_AUDIENCE`` and
  optional ``PHATPSY_ALLOWED_EMAILS`` allowlist.
- ``api_key``: ``APIKeyAuthProvider`` verifies static API keys supplied via
  ``Authorization: Bearer <token>`` or ``X-API-Key: <token>`` using
  constant-time comparison (``hmac.compare_digest``).
- ``iap_or_api_key``: ``CompositeAuthProvider`` accepts either IAP JWT or
  API-key authentication (Dec 24 R2 A+C ruling).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence, Tuple

from fastapi import Request

from phatpsy.api.config import APIConfig
from phatpsy.api.responses import APIError

IAP_JWT_HEADER = "X-Goog-IAP-JWT-Assertion"
IAP_ISSUER = "https://cloud.google.com/iap"
IAP_CERTS_URL = "https://www.gstatic.com/iap/verify/public_key-jwk"

IAPTokenVerifier = Callable[[str, str], Mapping[str, Any]]
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity passed to every route via ``require_principal``."""

    subject: str
    auth_scheme: str = "local"
    scopes: Tuple[str, ...] = ("phatpsy:read", "phatpsy:write")
    email: Optional[str] = None
    client_id: Optional[str] = None


class AuthProvider(Protocol):
    """Pluggable auth provider interface (local, IAP, API-key, composite)."""

    def authenticate(self, request: Request) -> Principal:
        """Validate the incoming request and return its ``Principal``."""
        ...


class LocalAllowAllAuthProvider:
    """Default single-user local provider (allows all local requests)."""

    scheme_name: str = "local"

    def authenticate(self, request: Request) -> Principal:
        return Principal(
            subject="local-user",
            auth_scheme=self.scheme_name,
            scopes=("phatpsy:read", "phatpsy:write"),
        )


def _default_iap_verifier(token: str, audience: str) -> Mapping[str, Any]:
    """Verify a Google Cloud IAP JWT using ``google-auth`` (lazy-imported)."""
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token
    except ImportError as exc:
        raise APIError(
            status_code=503,
            code="IAP_VERIFIER_UNAVAILABLE",
            message=(
                "google-auth is required for IAP JWT verification. "
                "Install the optional GCP dependencies or provide a custom verifier."
            ),
        ) from exc

    claims = id_token.verify_token(
        token,
        google_requests.Request(),
        audience=audience,
        certs_url=IAP_CERTS_URL,
    )
    if not isinstance(claims, Mapping):
        raise ValueError("Verified IAP token did not return a claims mapping.")
    return claims


class IAPAuthProvider:
    """Google Cloud Identity-Aware Proxy (IAP) JWT authentication provider."""

    scheme_name: str = "iap"

    def __init__(
        self,
        audience: str,
        *,
        allowed_emails: Iterable[str] = (),
        verifier: Optional[IAPTokenVerifier] = None,
    ) -> None:
        aud = audience.strip()
        if not aud:
            raise ValueError("IAPAuthProvider requires a non-empty audience.")
        self.audience = aud
        self.allowed_emails = frozenset(
            e.strip().lower() for e in allowed_emails if e and e.strip()
        )
        self._verifier: IAPTokenVerifier = verifier or _default_iap_verifier

    def authenticate(self, request: Request) -> Principal:
        token = (request.headers.get(IAP_JWT_HEADER) or "").strip()
        if not token:
            raise APIError(
                status_code=401,
                code="UNAUTHORIZED",
                message=f"Missing {IAP_JWT_HEADER} header.",
            )

        try:
            claims = self._verifier(token, self.audience)
        except APIError:
            raise
        except Exception as exc:
            logger.warning("IAP JWT verification failed: %s", exc)
            raise APIError(
                status_code=401,
                code="INVALID_IAP_TOKEN",
                message=f"Invalid IAP JWT assertion: {exc}",
            ) from exc

        issuer = str(claims.get("iss") or "").strip()
        if issuer != IAP_ISSUER:
            raise APIError(
                status_code=401,
                code="INVALID_IAP_TOKEN",
                message=f"Unexpected IAP JWT issuer: {issuer!r}.",
            )

        subject = str(claims.get("sub") or "").strip()
        if not subject:
            raise APIError(
                status_code=401,
                code="INVALID_IAP_TOKEN",
                message="IAP JWT assertion is missing 'sub' claim.",
            )

        raw_email = claims.get("email")
        email = str(raw_email).strip().lower() if raw_email else None
        if self.allowed_emails:
            if not email or email not in self.allowed_emails:
                raise APIError(
                    status_code=403,
                    code="FORBIDDEN",
                    message="Authenticated email is not authorized for this service.",
                )

        return Principal(
            subject=subject,
            auth_scheme=self.scheme_name,
            scopes=("phatpsy:read", "phatpsy:write"),
            email=email,
        )


def _parse_api_keys(api_keys: Sequence[str]) -> Tuple[Tuple[str, str], ...]:
    """Parse ``key_id:secret`` or bare ``secret`` entries into ``(key_id, secret)`` pairs."""
    parsed: list[Tuple[str, str]] = []
    for raw in api_keys:
        item = raw.strip()
        if not item:
            continue
        if ":" in item:
            key_id, secret = item.split(":", 1)
            key_id = key_id.strip()
            secret = secret.strip()
            if not key_id or not secret:
                raise ValueError(
                    "Each PHATPSY_API_KEYS entry with ':' must have non-empty key_id and secret."
                )
        else:
            secret = item
            key_id = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]
        parsed.append((key_id, secret))
    if not parsed:
        raise ValueError("APIKeyAuthProvider requires at least one non-empty API key.")
    return tuple(parsed)


def _extract_api_key_from_request(request: Request) -> Optional[str]:
    """Extract bearer token or X-API-Key header value from the incoming request."""
    x_key = (request.headers.get("X-API-Key") or "").strip()
    if x_key:
        return x_key
    auth = (request.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        return token or None
    return None


class APIKeyAuthProvider:
    """Static API-key authentication provider with constant-time comparison."""

    scheme_name: str = "api_key"

    def __init__(self, api_keys: Sequence[str]) -> None:
        self._keys: Tuple[Tuple[str, str], ...] = _parse_api_keys(api_keys)

    def authenticate(self, request: Request) -> Principal:
        supplied = _extract_api_key_from_request(request)
        if not supplied:
            raise APIError(
                status_code=401,
                code="UNAUTHORIZED",
                message="Missing API key (provide X-API-Key or Authorization: Bearer <key>).",
            )

        matched_id: Optional[str] = None
        for key_id, secret in self._keys:
            if hmac.compare_digest(supplied, secret):
                matched_id = key_id

        if matched_id is None:
            raise APIError(
                status_code=401,
                code="INVALID_API_KEY",
                message="Invalid API key.",
            )

        return Principal(
            subject=f"api-key:{matched_id}",
            auth_scheme=self.scheme_name,
            scopes=("phatpsy:read", "phatpsy:write"),
            client_id=matched_id,
        )


class CompositeAuthProvider:
    """Accepts either Google Cloud IAP JWT assertions or static API keys."""

    scheme_name: str = "iap_or_api_key"

    def __init__(
        self,
        *,
        iap_provider: IAPAuthProvider,
        api_key_provider: APIKeyAuthProvider,
    ) -> None:
        self.iap_provider = iap_provider
        self.api_key_provider = api_key_provider

    def authenticate(self, request: Request) -> Principal:
        if (request.headers.get(IAP_JWT_HEADER) or "").strip():
            return self.iap_provider.authenticate(request)
        if _extract_api_key_from_request(request) is not None or (
            request.headers.get("Authorization") or ""
        ).strip():
            return self.api_key_provider.authenticate(request)
        raise APIError(
            status_code=401,
            code="UNAUTHORIZED",
            message=(
                f"Authentication required: provide {IAP_JWT_HEADER}, "
                "X-API-Key, or Authorization: Bearer <key>."
            ),
        )


def build_auth_provider(
    config: APIConfig,
    *,
    iap_verifier: Optional[IAPTokenVerifier] = None,
) -> AuthProvider:
    """Construct the configured ``AuthProvider`` from ``APIConfig``."""
    mode = config.auth_mode
    if mode == "local":
        return LocalAllowAllAuthProvider()
    if mode == "iap":
        if not config.iap_audience:
            raise ValueError("PHATPSY_IAP_AUDIENCE is required when PHATPSY_AUTH_MODE=iap.")
        return IAPAuthProvider(
            audience=config.iap_audience,
            allowed_emails=config.allowed_emails,
            verifier=iap_verifier,
        )
    if mode == "api_key":
        if not config.api_keys:
            raise ValueError("PHATPSY_API_KEYS is required when PHATPSY_AUTH_MODE=api_key.")
        return APIKeyAuthProvider(api_keys=config.api_keys)
    if mode == "iap_or_api_key":
        if not config.iap_audience:
            raise ValueError(
                "PHATPSY_IAP_AUDIENCE is required when PHATPSY_AUTH_MODE=iap_or_api_key."
            )
        if not config.api_keys:
            raise ValueError(
                "PHATPSY_API_KEYS is required when PHATPSY_AUTH_MODE=iap_or_api_key."
            )
        return CompositeAuthProvider(
            iap_provider=IAPAuthProvider(
                audience=config.iap_audience,
                allowed_emails=config.allowed_emails,
                verifier=iap_verifier,
            ),
            api_key_provider=APIKeyAuthProvider(api_keys=config.api_keys),
        )
    raise ValueError(f"Unsupported auth_mode: {mode!r}")


def require_principal(request: Request) -> Principal:
    """FastAPI dependency enforcing the single authentication check site."""
    provider: AuthProvider = getattr(
        request.app.state, "auth_provider", LocalAllowAllAuthProvider()
    )
    return provider.authenticate(request)
