"""Response negotiation (JSON/YAML/HTML), provenance, and structured errors."""

from __future__ import annotations

import hashlib
import html
import json
from typing import Any, Dict, Literal, Optional

import yaml
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from phatpsy.provenance import build_where_ran, get_build_commit
from phatpsy.schema import CalculationDeck

API_VERSION = "0.1.0"
ENGINE_VERSION = "2.0.0-dev"

ResponseFormat = Literal["json", "yaml", "html"]


class APIError(Exception):
    """Structured API error carrying a stable code, message, and optional field."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        field: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.field = field


def compute_deck_hash(deck: CalculationDeck) -> str:
    """Compute a deterministic SHA-256 digest of a ``CalculationDeck``.

    Includes resolved ``embedded_state`` content hashes (when any atom carries
    ``embedded_state``) so mutating a referenced file on disk changes ``deck_hash`` (R5).
    """
    from phatpsy.spectator_library import canonical_deck_dict_for_hash

    canonical = json.dumps(
        canonical_deck_dict_for_hash(deck), sort_keys=True, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def infer_deck_basis(deck: CalculationDeck) -> Optional[str]:
    """Summarize the basis set(s) referenced by a ``CalculationDeck``."""
    bases = []
    for atom in deck.geometry:
        b = getattr(atom, "basis", None)
        if b and b not in bases:
            bases.append(str(b))
    if not bases:
        return None
    return bases[0] if len(bases) == 1 else ",".join(bases)


def infer_deck_method(deck: CalculationDeck) -> str:
    """Return an honest engine label for a deck (labeling legacy phatpsy_scf)."""
    m = getattr(deck.control, "method", None) or "phatpsy_scf"
    if m == "phatpsy_scf":
        return "phatpsy_scf (legacy)"
    return str(m)


def build_provenance(
    *,
    method: Optional[str] = None,
    basis: Optional[str] = None,
    deck_hash: Optional[str] = None,
    eri_storage: Optional[str] = None,
    wall_time_s: Optional[float] = None,
    include_peak_rss: bool = False,
) -> Dict[str, Any]:
    """Build the standard response provenance block.

    Always includes ``engine_version``, ``build_commit``, and ``where_ran``.
    ``method``, ``basis``, and ``deck_hash`` are included whenever they apply
    to the endpoint and omitted when they have no meaning (e.g. ``/health``).
    """
    prov: Dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "build_commit": get_build_commit(),
        "where_ran": build_where_ran(
            eri_storage=eri_storage,
            wall_time_s=wall_time_s,
            include_peak_rss=include_peak_rss,
        ),
    }
    if method is not None:
        prov["method"] = method
    if basis is not None:
        prov["basis"] = basis
    if deck_hash is not None:
        prov["deck_hash"] = deck_hash
    return prov


def negotiate_format(
    request: Request, format_param: Optional[str] = None
) -> ResponseFormat:
    """Resolve response format from ``?format=`` query parameter or ``Accept`` header."""
    if format_param is not None:
        fmt = format_param.strip().lower()
        if fmt in ("json", "yaml", "html"):
            return fmt  # type: ignore[return-value]
        raise APIError(
            status_code=422,
            code="INVALID_FORMAT",
            message=f"Unsupported format '{format_param}'. Expected one of: json, yaml, html.",
            field="format",
        )

    accept = request.headers.get("accept", "").lower()
    if "application/yaml" in accept or "text/yaml" in accept or "application/x-yaml" in accept:
        return "yaml"
    if "text/html" in accept and "application/json" not in accept:
        return "html"
    return "json"


def _render_html_report(payload: Dict[str, Any], title: str) -> str:
    """Render a self-contained HTML report view of the JSON response payload."""
    safe_title = html.escape(title)
    prov = payload.get("provenance", {})
    prov_rows = "".join(
        f"<tr><th>{html.escape(str(k))}</th><td><code>{html.escape(str(v))}</code></td></tr>"
        for k, v in prov.items()
    )
    pretty_json = html.escape(json.dumps(payload, indent=2, default=str))
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{safe_title}</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1e293b;}"
        "h1{font-size:1.4rem;border-bottom:1px solid #cbd5e1;padding-bottom:.4rem;}"
        "table{border-collapse:collapse;margin:1rem 0;font-size:.9rem;}"
        "th,td{border:1px solid #cbd5e1;padding:.35rem .7rem;text-align:left;}"
        "th{background:#f1f5f9;}"
        "pre{background:#0f172a;color:#e2e8f0;padding:1rem;border-radius:6px;overflow-x:auto;font-size:.85rem;}"
        "</style></head><body>"
        f"<h1>{safe_title}</h1>"
        "<h2>Provenance</h2>"
        f"<table><tbody>{prov_rows}</tbody></table>"
        "<h2>Payload (JSON View)</h2>"
        f"<pre>{pretty_json}</pre>"
        "</body></html>\n"
    )


def format_response(
    payload: Dict[str, Any],
    request: Request,
    *,
    format_param: Optional[str] = None,
    title: str = "PHATPSY 2.0 API Report",
    status_code: int = 200,
) -> Response:
    """Serialize ``payload`` according to negotiated JSON/YAML/HTML response contract."""
    fmt = negotiate_format(request, format_param)
    if fmt == "yaml":
        body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        return Response(
            content=body,
            media_type="application/yaml; charset=utf-8",
            status_code=status_code,
        )
    if fmt == "html":
        body = _render_html_report(payload, title=title)
        return Response(
            content=body,
            media_type="text/html; charset=utf-8",
            status_code=status_code,
        )
    return JSONResponse(content=payload, status_code=status_code)


def error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    field: Optional[str] = None,
) -> JSONResponse:
    """Build a standardized JSON error response with provenance."""
    err: Dict[str, Any] = {"code": code, "message": message}
    if field is not None:
        err["field"] = field
    return JSONResponse(
        status_code=status_code,
        content={"error": err, "provenance": build_provenance()},
    )
