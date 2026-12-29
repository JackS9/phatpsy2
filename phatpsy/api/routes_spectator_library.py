"""REST API routes for the PHATPSY 2.0 spectator-atom library (Stage 4: R11 Option A).

Exposes 5 OpenAPI operations across 4 paths under ``/api/v1``:

* ``GET    /api/v1/spectator-library``            — List entries (owner-scoped + bundled curated)
* ``POST   /api/v1/spectator-library/match``      — Exact / nearest library lookup
* ``GET    /api/v1/spectator-library/{entry_id}`` — Inspect metadata, R5 validity, optional payload
* ``DELETE /api/v1/spectator-library/{entry_id}`` — Delete writable entry (403 on bundled read-only)
* ``POST   /api/v1/jobs/{job_id}/export-spectator`` — Admission-gate & register a converged job atom

Every route authenticates through :func:`phatpsy.api.auth.require_principal`,
scopes writable operations to ``principal.subject``, and uses the standard
``provenance`` and ``APIError`` envelopes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from phatpsy.api.auth import Principal, require_principal
from phatpsy.api.jobs import JobManager
from phatpsy.api.responses import APIError, build_provenance, format_response
from phatpsy.schema import CalculationDeck
from phatpsy.spectator_library import (
    AdmissionConfig,
    SpectatorAdmissionError,
    build_library_entry_from_state,
)
from phatpsy.spectator_library_match import MatchQuery, match_spectator_library
from phatpsy.spectator_library_store import SpectatorLibrary

router = APIRouter(prefix="/api/v1")


class SpectatorMatchRequest(BaseModel):
    element: str = Field(..., description="Target element symbol (e.g. 'Ni', 'C', 'O').")
    site_class: Optional[str] = Field(
        default=None,
        description="Site class filter/target: bulk, surface, subsurface, step_edge, defect, molecular_fragment.",
    )
    crystal_structure: Optional[str] = Field(default=None, description="Crystal structure descriptor (e.g. 'fcc').")
    facet: Optional[str] = Field(default=None, description="Surface facet descriptor (e.g. '100', '111').")
    coordination_number: Optional[int] = Field(default=None, description="Local coordination number.")
    r_nn_bohr: Optional[float] = Field(default=None, description="Nearest-neighbor distance in Bohr.")
    r_nn_tol_bohr: float = Field(default=0.02, ge=0.0, description="Exact-match tolerance on r_nn_bohr (Bohr).")
    basis_name: Optional[str] = Field(default=None, description="Target STO basis name (e.g. 'SZ', 'DZ', 'DZP').")
    basis_hash: Optional[str] = Field(default=None, description="Target canonical basis SHA-256 hash.")
    integral_backend: Optional[str] = Field(default="sto_ng", description="Integral backend ('sto_ng' or 'prolate').")
    sto_ng_primitives: Optional[int] = Field(default=6, description="Gaussian primitives per STO when sto_ng.")
    method: Optional[str] = Field(default=None, description="Optional method filter (e.g. 'masked_vb').")
    net_spin: Optional[float] = Field(default=None, description="Target net spin (n_alpha - n_beta).")
    net_charge: Optional[float] = Field(default=0.0, description="Target formal/net charge.")
    local_geometry_hash: Optional[str] = Field(default=None, description="Optional local geometry SHA-256 hash.")
    role: str = Field(default="frozen", description="Consumer role: 'frozen' (exact default) or 'cycle0' (nearest default).")
    match_policy: Optional[str] = Field(default=None, description="Override policy: 'exact' or 'nearest'.")
    basis_mismatch: str = Field(default="error", description="Basis mismatch policy: 'error' or 'project'.")
    allow_experimental: bool = Field(default=False, description="Include quarantined experimental-tier entries.")
    allow_spin_flip: bool = Field(default=True, description="Allow matching opposite-sign spin via spin_flip.")
    include_bundled: bool = Field(default=True, description="Include read-only bundled curated entries.")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of ranked matches to return.")


class SpectatorExportRequest(BaseModel):
    atom_id: str = Field(..., description="Atom ID inside the completed job result to export (e.g. 'Ni1').")
    site_class: str = Field(
        ...,
        description="Site class: bulk, surface, subsurface, step_edge, defect, or molecular_fragment.",
    )
    basis_name: Optional[str] = Field(default=None, description="Optional basis name override.")
    crystal_structure: Optional[str] = Field(default=None, description="Crystal structure descriptor (e.g. 'fcc').")
    facet: Optional[str] = Field(default=None, description="Surface facet descriptor (e.g. '100').")
    layer_index: Optional[int] = Field(default=None, description="Optional slab layer index.")
    point_group: Optional[str] = Field(default=None, description="Optional local site point group.")
    local_frame: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional local frame descriptor ({'axes': [[...]]} or {'normal': [x,y,z]}).",
    )
    entry_id: Optional[str] = Field(default=None, description="Optional explicit immutable entry ID.")
    tags: List[str] = Field(default_factory=list, description="Optional list of user tags.")
    allow_perturbed: bool = Field(
        default=False,
        description="Allow soft-perturbed entries into the quarantined 'experimental' tier.",
    )
    canonicalize_spin: bool = Field(default=True, description="Canonicalize stored spin sign to M_S >= 0.")
    expected_net_charge: float = Field(default=0.0, description="Expected formal net charge for electron-conservation gate.")


def _get_spectator_library(request: Request) -> SpectatorLibrary:
    return request.app.state.spectator_library


def _get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


@router.get(
    "/spectator-library",
    summary="List spectator-atom library entries (owner-scoped plus bundled curated)",
)
def list_spectator_library_entries(
    request: Request,
    element: Optional[str] = Query(default=None, description="Filter by element symbol."),
    site_class: Optional[str] = Query(default=None, description="Filter by site class."),
    basis_name: Optional[str] = Query(default=None, description="Filter by basis set name."),
    basis_hash: Optional[str] = Query(default=None, description="Filter by canonical basis hash."),
    tier: Optional[str] = Query(default=None, description="Filter by tier (curated, standard, experimental)."),
    include_bundled: bool = Query(default=True, description="Include read-only bundled curated catalog."),
    limit: int = Query(default=200, ge=1, le=1000, description="Maximum entries to return."),
    offset: int = Query(default=0, ge=0, description="Pagination offset."),
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    lib = _get_spectator_library(request)
    rows = lib.list_records(
        element=element,
        site_class=site_class,
        basis_name=basis_name,
        basis_hash=basis_hash,
        tier=tier,
        owner_subject=principal.subject,
        include_bundled=include_bundled,
        limit=limit,
        offset=offset,
    )
    payload = {
        "count": len(rows),
        "entries": [r.to_dict() for r in rows],
        "provenance": build_provenance(),
    }
    return format_response(
        payload, request, format_param=format, title="PHATPSY 2.0 Spectator-Atom Library"
    )


@router.post(
    "/spectator-library/match",
    summary="Match spectator-atom library entries using exact or nearest policies",
)
def match_spectator_library_entries(
    body: SpectatorMatchRequest,
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    lib = _get_spectator_library(request)
    try:
        query = MatchQuery(
            element=body.element,
            site_class=body.site_class,
            crystal_structure=body.crystal_structure,
            facet=body.facet,
            coordination_number=body.coordination_number,
            r_nn_bohr=body.r_nn_bohr,
            r_nn_tol_bohr=body.r_nn_tol_bohr,
            basis_name=body.basis_name,
            basis_hash=body.basis_hash,
            integral_backend=body.integral_backend,
            sto_ng_primitives=body.sto_ng_primitives,
            method=body.method,
            net_spin=body.net_spin,
            net_charge=body.net_charge,
            local_geometry_hash=body.local_geometry_hash,
            role=body.role,
            match_policy=body.match_policy,
            basis_mismatch=body.basis_mismatch,
            allow_experimental=body.allow_experimental,
            allow_spin_flip=body.allow_spin_flip,
            owner_subject=principal.subject,
            include_bundled=body.include_bundled,
        )
    except ValueError as exc:
        raise APIError(
            status_code=422,
            code="INVALID_MATCH_QUERY",
            message=str(exc),
        ) from exc

    hits = match_spectator_library(lib, query, top_k=body.top_k)
    payload = {
        "count": len(hits),
        "matches": [h.to_dict() for h in hits],
        "provenance": build_provenance(),
    }
    return format_response(
        payload, request, format_param=format, title="PHATPSY 2.0 Spectator Library Match"
    )


@router.get(
    "/spectator-library/{entry_id}",
    summary="Inspect a spectator-atom library entry, validity report, and optional payload",
)
def get_spectator_library_entry(
    entry_id: str,
    request: Request,
    include_payload: bool = Query(default=False, description="Include full lossless v2 orbital payload."),
    include_bundled: bool = Query(default=True, description="Include read-only bundled curated catalog."),
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    lib = _get_spectator_library(request)
    rec = lib.get_record(
        entry_id, owner_subject=principal.subject, include_bundled=include_bundled
    )
    if rec is None:
        raise APIError(
            status_code=404,
            code="SPECTATOR_ENTRY_NOT_FOUND",
            message=f"Spectator library entry '{entry_id}' not found.",
            field="entry_id",
        )
    entry, rep = lib.load_entry(
        entry_id,
        owner_subject=(rec.owner_subject if rec.storage_tier != "bundled" else principal.subject),
        include_bundled=include_bundled,
        raise_on_invalid=False,
    )
    payload = {
        "record": rec.to_dict(),
        "validity": rep.to_dict(),
        "entry_summary": {
            "element": entry.element,
            "basis_name": entry.basis_name,
            "site_class": entry.site_class,
            "alpha_spin": entry.alpha_spin,
            "beta_spin": entry.beta_spin,
            "net_spin": entry.net_spin,
            "net_charge": entry.net_charge,
        },
        "payload": (entry.to_dict() if include_payload else None),
        "provenance": build_provenance(),
    }
    return format_response(
        payload, request, format_param=format, title=f"PHATPSY 2.0 Spectator Entry {entry_id}"
    )


@router.delete(
    "/spectator-library/{entry_id}",
    summary="Delete an owner-scoped spectator-atom library entry",
)
def delete_spectator_library_entry(
    entry_id: str,
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    lib = _get_spectator_library(request)
    try:
        deleted = lib.delete(entry_id, owner_subject=principal.subject)
    except PermissionError as exc:
        raise APIError(
            status_code=403,
            code="SPECTATOR_ENTRY_READONLY",
            message=str(exc),
            field="entry_id",
        ) from exc
    if not deleted:
        raise APIError(
            status_code=404,
            code="SPECTATOR_ENTRY_NOT_FOUND",
            message=f"Spectator library entry '{entry_id}' not found.",
            field="entry_id",
        )
    payload = {
        "entry_id": entry_id,
        "deleted": True,
        "provenance": build_provenance(),
    }
    return format_response(
        payload, request, format_param=format, title=f"PHATPSY 2.0 Delete Spectator {entry_id}"
    )


@router.post(
    "/jobs/{job_id}/export-spectator",
    status_code=201,
    summary="Admission-gate and register a converged job atom in the spectator-atom library",
)
def export_job_spectator_entry(
    job_id: str,
    body: SpectatorExportRequest,
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    mgr = _get_job_manager(request)
    rec = mgr.store.get(job_id)
    if rec is None or rec.owner_subject != principal.subject:
        raise APIError(
            status_code=404,
            code="JOB_NOT_FOUND",
            message=f"Job '{job_id}' not found.",
            field="job_id",
        )
    if rec.status != "done":
        raise APIError(
            status_code=409,
            code="JOB_NOT_DONE",
            message=f"Job '{job_id}' is not finished (status={rec.status!r}); only completed jobs can export spectators.",
            field="job_id",
        )
    result_payload = mgr.load_result(rec)
    if not isinstance(result_payload, dict):
        raise APIError(
            status_code=422,
            code="MISSING_JOB_RESULT",
            message=f"Job '{job_id}' has no stored result payload.",
            field="job_id",
        )

    deck: Optional[CalculationDeck] = None
    if rec.deck_yaml:
        try:
            deck = CalculationDeck.from_yaml(rec.deck_yaml)
        except Exception:
            deck = None

    lib = _get_spectator_library(request)
    try:
        entry = build_library_entry_from_state(
            result_payload,
            body.atom_id,
            site_class=body.site_class,
            deck=deck,
            basis_name=body.basis_name,
            crystal_structure=body.crystal_structure,
            facet=body.facet,
            layer_index=body.layer_index,
            point_group=body.point_group,
            local_frame=body.local_frame,
            source_job_id=job_id,
            canonicalize_spin=body.canonicalize_spin,
            expected_net_charge=body.expected_net_charge,
            admission_config=AdmissionConfig(allow_perturbed=body.allow_perturbed),
        )
        stored = lib.add(
            entry,
            owner_subject=principal.subject,
            tags=tuple(body.tags),
            entry_id=body.entry_id,
        )
    except SpectatorAdmissionError as exc:
        raise APIError(
            status_code=422,
            code="SPECTATOR_ADMISSION_REJECTED",
            message=str(exc),
        ) from exc
    except ValueError as exc:
        raise APIError(
            status_code=422,
            code="SPECTATOR_EXPORT_INVALID",
            message=str(exc),
        ) from exc

    payload = {
        "entry_id": stored.entry_id,
        "content_hash": stored.content_hash,
        "record": stored.to_dict(),
        "admission": (entry.provenance or {}).get("admission"),
        "provenance": build_provenance(deck_hash=rec.deck_hash),
    }
    return format_response(
        payload,
        request,
        format_param=format,
        title=f"PHATPSY 2.0 Export Spectator {stored.entry_id}",
        status_code=201,
    )
