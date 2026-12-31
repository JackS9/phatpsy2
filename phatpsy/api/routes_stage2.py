"""Asynchronous REST API routes: job management (3 routes) and core compute endpoints (4 routes)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from phatpsy.api.auth import Principal, require_principal
from phatpsy.api.jobs import JobManager
from phatpsy.api.responses import (
    APIError,
    build_provenance,
    compute_deck_hash,
    format_response,
    infer_deck_basis,
    infer_deck_method,
)
from phatpsy.api.routes import _parse_deck_from_payload
from phatpsy.api.storage import JobRecord
from phatpsy.schema import CalculationDeck

router = APIRouter(prefix="/api/v1")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class CalculationRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(
        ..., description="CalculationDeck as a dict, YAML string, JSON string, or legacy .stdin text."
    )
    input_format: str = Field(
        default="yaml",
        description="Input representation when `deck` is a string: yaml, json, or stdin.",
    )


class VBRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(
        ..., description="CalculationDeck as a dict, YAML string, or JSON string."
    )
    input_format: str = Field(default="yaml")
    basis: Optional[str] = Field(default=None, description="Override STO basis set.")
    method: Optional[str] = Field(
        default=None, description="Localized VB variant: localized_vb or masked_vb."
    )
    wavefunction: Optional[str] = Field(
        default=None, description="Active-space VB wavefunction model (only 'cas' on masked_vb)."
    )
    domain: Optional[str] = Field(default=None, description="Per-orbital AO domain mode.")
    core_embedding: Optional[str] = Field(default=None, description="Core embedding treatment.")
    environment_embedding: Optional[str] = Field(
        default=None, description="Frozen spectator environment embedding."
    )
    spectator_update: Optional[str] = Field(
        default=None,
        description="Spectator equivalence update policy: 'auto', 'super_cycle', or 'frozen'.",
    )
    super_cycle_basis_mismatch: Optional[str] = Field(
        default=None,
        description="Policy when a super-cycle spectator basis differs from its parent: 'error' or 'project'.",
    )
    spectator_library: Optional[str] = Field(
        default=None,
        description="Spectator-atom library mode: 'off', 'auto', or local directory path.",
    )
    library_match_policy: Optional[str] = Field(
        default=None,
        description="Override spectator library matching policy: 'exact' or 'nearest'.",
    )
    library_basis_mismatch: Optional[str] = Field(
        default=None,
        description="Basis mismatch policy for library-resolved spectators: 'error' or 'project'.",
    )
    max_super_cycles: Optional[int] = Field(default=None, ge=1, description="Maximum outer super-cycle iterations.")
    super_cycle_etol: Optional[float] = Field(default=None, gt=0.0, description="Outer super-cycle energy tolerance (Ha).")
    super_cycle_dtol: Optional[float] = Field(default=None, gt=0.0, description="Outer super-cycle pre-mixed 1-RDM tolerance.")
    super_cycle_damping: Optional[float] = Field(default=None, gt=0.0, le=1.0, description="Outer super-cycle linear damping alpha.")
    super_cycle_diis: Optional[bool] = Field(default=None, description="Enable SVD-regularized DIIS from outer cycle 3.")
    allow_large_auto_cas: Optional[bool] = Field(
        default=None,
        description="Explicit opt-in override to bypass the auto-generated CAS determinant-count guardrail when vb_orbital_specs is omitted.",
    )
    max_auto_cas_determinants: Optional[int] = Field(
        default=None,
        ge=1,
        description="Safety ceiling on Slater determinants for auto-generated CAS active spaces when vb_orbital_specs is omitted (default 1000000).",
    )
    compare_regimes: bool = Field(default=False, description="Evaluate domain regime ladder.")
    cube: bool = Field(
        default=False, description="Export total electron density Gaussian Cube (.cube) under job results."
    )
    mc_pdft_functional: Optional[str] = Field(
        default=None, description="Optional post-VB MC-PDFT functional: 'tpbe' or 'ftpbe'."
    )
    mc_pdft_grid_level: Optional[int] = Field(
        default=None, ge=1, le=5, description="MC-PDFT Becke-Lebedev molecular grid level (1..5)."
    )
    mc_pdft_grid_prune: Optional[str] = Field(
        default=None, description="MC-PDFT angular pruning policy: 'nwchem_prune' or 'none'."
    )
    mc_pdft_radii_adjust: Optional[str] = Field(
        default=None, description="MC-PDFT Becke atomic radii adjustment: 'treutler', 'becke', or 'none'."
    )
    mc_pdft_slab_mode: Optional[str] = Field(
        default=None, description="Embedded-slab MC-PDFT treatment: 's1', 's2', or null (report both)."
    )
    mask_hops: Optional[int] = Field(
        default=None, ge=0, le=1,
        description="Orbital domain mask expansion hops: 0=strict, 1=1-hop bonded neighbors (default 1 for OO-MC-PDFT, 0 elsewhere; incompatible with pt2_orbital_feedback=True).",
    )
    mc_pdft_optimize_orbitals: Optional[bool] = Field(
        default=None, description="Opt-in OO-MC-PDFT iterative masked orbital relaxation (default False)."
    )
    mc_pdft_opt_max_iter: Optional[int] = Field(
        default=None, ge=1, description="Max macro-iterations for OO-MC-PDFT orbital relaxation (default 60)."
    )
    mc_pdft_trust_radius: Optional[float] = Field(
        default=None, gt=0.0, description="Initial Riemannian trust-region radius in rad (default 0.10)."
    )
    mc_pdft_max_ref_rise_ha: Optional[float] = Field(
        default=None, gt=0.0, description="Anti-collapse max CAS reference energy rise guard in Ha (default 0.25)."
    )
    mc_pdft_max_orb_rotation_rad: Optional[float] = Field(
        default=None, gt=0.0, description="Interpretability max orbital rotation guard in rad (default 0.50)."
    )
    mc_pdft_min_ci_overlap: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Root-flip guard minimum active CI overlap for OO-MC-PDFT (default 0.70)."
    )
    mc_pdft_cache_ao_grid: Optional[bool] = Field(
        default=None, description="Cache fixed-geometry AO values and gradients on quadrature grid during OO-MC-PDFT (default True)."
    )
    mc_pdft_skip_trial_grid_on_guard: Optional[bool] = Field(
        default=None, description="Skip trial on-top grid evaluation when CAS ref-rise or root-flip guard triggers (default True)."
    )
    fci_n_threads: Optional[int] = Field(
        default=None, ge=1, description="Opt-in OpenMP thread count for the symmetric Fortran FCI kernel (default 1, deterministic serial)."
    )
    eri_storage: Optional[str] = Field(
        default=None, description="Two-electron ERI storage policy: 'memory', 'memmap', or 'auto' (default 'auto')."
    )
    eri_memory_limit_mb: Optional[float] = Field(
        default=None, gt=0.0, description="Memory budget ceiling in MiB before eri_storage='auto' switches to memmap (default 2048.0)."
    )
    scratch_dir: Optional[str] = Field(
        default=None, description="Optional scratch directory for out-of-core ERI/grid memmap files."
    )
    pt2_method: Optional[str] = Field(
        default=None, description="Optional post-VB pair-domain PT2: 'pair_domain_pt2' or 'nevpt2' (mutually exclusive with MC-PDFT per C1)."
    )
    pt2_domain_tier: Optional[str] = Field(
        default=None, description="PT2 PAO virtual domain tier: 'tier_0', 'tier_1', 'tier_2', or 'tier_full'."
    )
    pt2_domain_mode: Optional[str] = Field(
        default=None, description="PT2 smooth-PES mode: 'fixed_path' or 'tapered'."
    )
    pt2_integral_mode: Optional[str] = Field(
        default=None, description="PT2 integral mode: 'exact' or 'two_center_only'."
    )
    pt2_level_shift: Optional[float] = Field(
        default=None, ge=0.0, description="Explicit Dyall denominator level shift (Ha; default 0.0)."
    )
    pt2_orbital_feedback: Optional[bool] = Field(
        default=None, description="Opt-in iterative masked orbital feedback (OO-PT2; default False)."
    )
    pt2_opt_max_iter: Optional[int] = Field(
        default=None, ge=1, description="Max macro-iterations for OO-PT2 orbital feedback (default 25)."
    )
    pt2_trust_radius: Optional[float] = Field(
        default=None, gt=0.0, description="Initial Riemannian trust-region radius in rad (default 0.10)."
    )
    pt2_denom_min: Optional[float] = Field(
        default=None, gt=0.0, description="Explicit Dyall denominator floor guard in Ha (default 0.05)."
    )
    pt2_max_ref_rise_ha: Optional[float] = Field(
        default=None, gt=0.0, description="Anti-collapse max CAS reference energy rise guard in Ha (default 0.05)."
    )
    pt2_max_orb_rotation_rad: Optional[float] = Field(
        default=None, gt=0.0, description="Interpretability max orbital rotation guard in rad (default 0.50)."
    )
    pt2_large_cas_fast_koopmans: Optional[bool] = Field(
        default=None, description="Explicit opt-in fast Koopmans approximation for large CAS (default False)."
    )


class ScanRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(
        ..., description="CalculationDeck as a dict, YAML string, or JSON string."
    )
    input_format: str = Field(default="yaml")
    bond: Optional[str] = Field(default=None, description="Bond indices (e.g. '0,1' or '0-1').")
    angle: Optional[str] = Field(default=None, description="Angle indices (e.g. '0,1,2').")
    coord: Optional[Any] = Field(default=None, description="Coordinate tuple/name for 1D scan.")
    range: Optional[str] = Field(
        default=None, description="Scan range 'start:stop:step' (mirrors CLI --range)."
    )
    values: Optional[List[float]] = Field(
        default=None, description="Explicit list of coordinate values (alternative to `range`)."
    )
    bond2: Optional[str] = Field(default=None, description="Second bond indices for 2D scan.")
    coord2: Optional[Any] = Field(default=None, description="Second coordinate for 2D scan.")
    range2: Optional[str] = Field(default=None, description="Second range 'start:stop:step' for 2D scan.")
    values2: Optional[List[float]] = Field(
        default=None, description="Explicit list of second-coordinate values for 2D scan."
    )
    warm_restart: bool = Field(default=True, description="Reuse converged densities between scan points.")


class OptRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(
        ..., description="CalculationDeck as a dict, YAML string, or JSON string."
    )
    input_format: str = Field(default="yaml")
    max_steps: int = Field(default=20, ge=1, description="Maximum BFGS optimization steps.")
    grad_tol: float = Field(default=1e-3, gt=0.0, description="Gradient norm tolerance (Ha/Bohr).")
    energy_tol: float = Field(default=1e-5, gt=0.0, description="Energy change tolerance (Ha).")
    step_limit: Optional[float] = Field(
        default=None, gt=0.0, description="Optional maximum Cartesian step length in Bohr."
    )
    warm_restart: bool = Field(default=True, description="Reuse converged densities between steps.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def _parse_range_str(range_str: str, field_name: str) -> List[float]:
    try:
        parts = [float(x.strip()) for x in range_str.split(":")]
    except ValueError as exc:
        raise APIError(
            status_code=422,
            code="INVALID_RANGE",
            message=f"Invalid range '{range_str}'. Expected 'start:stop:step'.",
            field=field_name,
        ) from exc
    if len(parts) == 2:
        start, stop = parts
        step = 0.1 if stop >= start else -0.1
    elif len(parts) == 3:
        start, stop, step = parts
    else:
        raise APIError(
            status_code=422,
            code="INVALID_RANGE",
            message=f"Invalid range '{range_str}'. Expected 'start:stop:step'.",
            field=field_name,
        )
    if step == 0.0:
        raise APIError(
            status_code=422,
            code="INVALID_RANGE",
            message="Range step must be non-zero.",
            field=field_name,
        )
    n = int(round(abs(stop - start) / abs(step))) + 1
    return [round(start + i * step, 6) for i in range(n)]


def _parse_bond_or_angle(spec: str, kind: str, field_name: str) -> Tuple[Any, ...]:
    try:
        parts = [int(x.strip()) for x in spec.replace("-", ",").split(",")]
    except ValueError as exc:
        raise APIError(
            status_code=422,
            code="INVALID_COORDINATE",
            message=f"Invalid {kind} specification '{spec}'.",
            field=field_name,
        ) from exc
    expected = 2 if kind == "bond" else 3
    if len(parts) != expected:
        raise APIError(
            status_code=422,
            code="INVALID_COORDINATE",
            message=f"Expected {expected} atom indices for {kind}, got {len(parts)}.",
            field=field_name,
        )
    return (kind, *parts)


def _serialize_via_save_results(results: Any) -> Dict[str, Any]:
    """Serialize driver results using the exact same ``save_results_to_json`` helper as the CLI."""
    from phatpsy.io import save_results_to_json

    with tempfile.NamedTemporaryFile("w+", suffix=".json", encoding="utf-8", delete=True) as tf:
        save_results_to_json(results, tf.name)
        tf.seek(0)
        return json.loads(tf.read())


def _serialize_via_save_json(obj: Any) -> Dict[str, Any]:
    """Serialize PES / Opt results using the exact same ``save_json`` method as the CLI."""
    with tempfile.NamedTemporaryFile("w+", suffix=".json", encoding="utf-8", delete=True) as tf:
        obj.save_json(tf.name)
        tf.seek(0)
        return json.loads(tf.read())


def _accepted_202(rec: JobRecord) -> JSONResponse:
    """Return the contracted 202 body: exactly {job_id, status_url, created_at}."""
    return JSONResponse(
        status_code=202,
        content={
            "job_id": rec.job_id,
            "status_url": f"/api/v1/jobs/{rec.job_id}",
            "created_at": rec.created_at,
        },
    )


def _job_summary_dict(rec: JobRecord) -> Dict[str, Any]:
    status_url = f"/api/v1/jobs/{rec.job_id}"
    return {
        "job_id": rec.job_id,
        "endpoint": rec.endpoint,
        "status": rec.status,
        "created_at": rec.created_at,
        "status_url": status_url,
        "progress": rec.progress,
        "result_url": status_url if rec.status == "done" else None,
        "error": rec.error,
        "deck_yaml": rec.deck_yaml,
        "request_json": rec.request_json,
        "owner_subject": rec.owner_subject,
    }


# ---------------------------------------------------------------------------
# Job management routes (3 routes)
# ---------------------------------------------------------------------------


@router.get("/jobs", summary="List submitted calculation jobs")
def get_jobs(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    mgr = _get_job_manager(request)
    records = mgr.store.list(limit=limit, offset=offset, owner_subject=principal.subject)
    payload = {
        "count": len(records),
        "jobs": [_job_summary_dict(r) for r in records],
        "provenance": build_provenance(),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 Jobs")


@router.get("/jobs/{job_id}", summary="Inspect job status, progress, error, and inline result")
def get_job_detail(
    job_id: str,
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
    result_payload = mgr.load_result(rec)
    prov = (
        result_payload["provenance"]
        if isinstance(result_payload, dict) and "provenance" in result_payload
        else build_provenance(deck_hash=rec.deck_hash)
    )
    payload = _job_summary_dict(rec)
    payload["result"] = result_payload
    payload["provenance"] = prov
    return format_response(
        payload, request, format_param=format, title=f"PHATPSY 2.0 Job {job_id}"
    )


@router.delete("/jobs/{job_id}", summary="Cancel a queued/running job or delete a finished job")
def delete_job(
    job_id: str,
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    mgr = _get_job_manager(request)
    existed, action = mgr.cancel_or_delete(job_id, owner_subject=principal.subject)
    if not existed:
        raise APIError(
            status_code=404,
            code="JOB_NOT_FOUND",
            message=f"Job '{job_id}' not found.",
            field="job_id",
        )
    payload = {
        "job_id": job_id,
        "action": action,
        "status": "cancelled" if action == "cancelled" else "deleted",
        "provenance": build_provenance(),
    }
    return format_response(
        payload, request, format_param=format, title=f"PHATPSY 2.0 Delete Job {job_id}"
    )


# ---------------------------------------------------------------------------
# Core compute routes (4 routes)
# ---------------------------------------------------------------------------


@router.post(
    "/calculations",
    status_code=202,
    summary="Submit a single-point calculation on the legacy phatpsy_scf driver",
)
async def post_calculations(
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    content_type = request.headers.get("content-type", "").lower()
    if "yaml" in content_type:
        raw_yaml = (await request.body()).decode("utf-8")
        deck = _parse_deck_from_payload(raw_yaml, "yaml")
    else:
        try:
            body_json = await request.json()
        except Exception as exc:
            raise APIError(
                status_code=422,
                code="INVALID_JSON",
                message=f"Could not parse JSON request body: {exc}",
                field="body",
            ) from exc
        req_model = CalculationRequest.model_validate(body_json)
        deck = _parse_deck_from_payload(req_model.deck, req_model.input_format)

    deck_yaml = deck.to_yaml()
    deck_hash = compute_deck_hash(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.driver import PhatpsyDriver

        driver = PhatpsyDriver(quiet=True)
        res = driver.run_deck(deck, quiet=True)
        data = _serialize_via_save_results(res)
        data["provenance"] = build_provenance(
            method="phatpsy_scf (legacy)",
            basis=basis,
            deck_hash=deck_hash,
        )
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/calculations",
        deck_yaml=deck_yaml,
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json={"deck": deck_yaml, "input_format": "yaml"},
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


@router.post(
    "/vb",
    status_code=202,
    summary="Submit a Localized VB / MaskedVB calculation (with optional --cube export)",
)
def post_vb(
    body: VBRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)

    # Mirror handle_vb overrides
    if deck.control.method not in ("localized_vb", "masked_vb"):
        deck.control.method = body.method or "localized_vb"
    elif body.method:
        deck.control.method = body.method
    deck.control.spin_unrestricted = False

    if body.basis:
        deck.control.default_basis = body.basis
        deck.basis = body.basis
        for a in deck.geometry:
            a.basis = body.basis
        if hasattr(deck, "elements"):
            deck.elements.clear()
    if body.wavefunction:
        deck.control.vb_wavefunction = body.wavefunction
    if body.domain:
        deck.control.domain_mode = body.domain
    if body.core_embedding:
        deck.control.core_embedding = body.core_embedding
    if body.environment_embedding:
        deck.control.environment_embedding = body.environment_embedding
    if body.spectator_update is not None:
        su_val = str(body.spectator_update).strip().lower()
        if su_val not in ("auto", "super_cycle", "frozen"):
            raise HTTPException(
                status_code=400,
                detail=f"spectator_update must be 'auto', 'super_cycle', or 'frozen', got {body.spectator_update!r}",
            )
        deck.control.spectator_update = su_val
    if body.super_cycle_basis_mismatch is not None:
        bm_val = str(body.super_cycle_basis_mismatch).strip().lower()
        if bm_val not in ("error", "project"):
            raise HTTPException(
                status_code=400,
                detail=f"super_cycle_basis_mismatch must be 'error' or 'project', got {body.super_cycle_basis_mismatch!r}",
            )
        deck.control.super_cycle_basis_mismatch = bm_val
    if body.spectator_library is not None:
        deck.control.spectator_library = str(body.spectator_library).strip()
    if body.library_match_policy is not None:
        lmp_val = str(body.library_match_policy).strip().lower()
        if lmp_val not in ("exact", "nearest", "auto", "none", ""):
            raise APIError(
                status_code=422,
                code="INVALID_LIBRARY_MATCH_POLICY",
                message=f"library_match_policy must be 'exact' or 'nearest', got {body.library_match_policy!r}.",
                field="library_match_policy",
            )
        deck.control.library_match_policy = None if lmp_val in ("auto", "none", "") else lmp_val
    if body.library_basis_mismatch is not None:
        lbm_val = str(body.library_basis_mismatch).strip().lower()
        if lbm_val not in ("error", "project"):
            raise APIError(
                status_code=422,
                code="INVALID_LIBRARY_BASIS_MISMATCH",
                message=f"library_basis_mismatch must be 'error' or 'project', got {body.library_basis_mismatch!r}.",
                field="library_basis_mismatch",
            )
        deck.control.library_basis_mismatch = lbm_val
    if body.max_super_cycles is not None:
        deck.control.max_super_cycles = int(body.max_super_cycles)
    if body.super_cycle_etol is not None:
        deck.control.super_cycle_etol = float(body.super_cycle_etol)
    if body.super_cycle_dtol is not None:
        deck.control.super_cycle_dtol = float(body.super_cycle_dtol)
    if body.super_cycle_damping is not None:
        deck.control.super_cycle_damping = float(body.super_cycle_damping)
    if body.super_cycle_diis is not None:
        deck.control.super_cycle_diis = bool(body.super_cycle_diis)
    if body.allow_large_auto_cas is not None:
        deck.control.allow_large_auto_cas = bool(body.allow_large_auto_cas)
    if body.max_auto_cas_determinants is not None:
        deck.control.max_auto_cas_determinants = int(body.max_auto_cas_determinants)
    if body.mc_pdft_functional:
        deck.control.mc_pdft_functional = body.mc_pdft_functional
    if body.mc_pdft_grid_level is not None:
        deck.control.mc_pdft_grid_level = int(body.mc_pdft_grid_level)
    if body.mc_pdft_grid_prune:
        deck.control.mc_pdft_grid_prune = body.mc_pdft_grid_prune
    if body.mc_pdft_radii_adjust:
        deck.control.mc_pdft_radii_adjust = body.mc_pdft_radii_adjust
    if body.mc_pdft_slab_mode:
        deck.control.mc_pdft_slab_mode = body.mc_pdft_slab_mode
    if body.mask_hops is not None:
        deck.control.mask_hops = int(body.mask_hops)
    if body.mc_pdft_optimize_orbitals is not None:
        deck.control.mc_pdft_optimize_orbitals = bool(body.mc_pdft_optimize_orbitals)
    if body.mc_pdft_opt_max_iter is not None:
        deck.control.mc_pdft_opt_max_iter = int(body.mc_pdft_opt_max_iter)
    if body.mc_pdft_trust_radius is not None:
        deck.control.mc_pdft_trust_radius = float(body.mc_pdft_trust_radius)
    if body.mc_pdft_max_ref_rise_ha is not None:
        deck.control.mc_pdft_max_ref_rise_ha = float(body.mc_pdft_max_ref_rise_ha)
    if body.mc_pdft_max_orb_rotation_rad is not None:
        deck.control.mc_pdft_max_orb_rotation_rad = float(body.mc_pdft_max_orb_rotation_rad)
    if body.mc_pdft_min_ci_overlap is not None:
        deck.control.mc_pdft_min_ci_overlap = float(body.mc_pdft_min_ci_overlap)
    if body.mc_pdft_cache_ao_grid is not None:
        deck.control.mc_pdft_cache_ao_grid = bool(body.mc_pdft_cache_ao_grid)
    if body.mc_pdft_skip_trial_grid_on_guard is not None:
        deck.control.mc_pdft_skip_trial_grid_on_guard = bool(body.mc_pdft_skip_trial_grid_on_guard)
    if body.fci_n_threads is not None:
        deck.control.fci_n_threads = int(body.fci_n_threads)
    if body.eri_storage is not None:
        try:
            from phatpsy.eri_storage import validate_eri_storage
            deck.control.eri_storage = validate_eri_storage(body.eri_storage)
        except ValueError as exc:
            raise APIError(
                status_code=400,
                code="INVALID_ERI_STORAGE",
                message=str(exc),
                field="eri_storage",
            )
    if body.eri_memory_limit_mb is not None:
        try:
            from phatpsy.eri_storage import validate_eri_memory_limit_mb
            deck.control.eri_memory_limit_mb = validate_eri_memory_limit_mb(body.eri_memory_limit_mb)
        except ValueError as exc:
            raise APIError(
                status_code=400,
                code="INVALID_ERI_MEMORY_LIMIT",
                message=str(exc),
                field="eri_memory_limit_mb",
            )
    if body.scratch_dir is not None:
        sd = str(body.scratch_dir).strip()
        deck.control.scratch_dir = sd if sd else None
    if body.pt2_method:
        deck.control.pt2_method = body.pt2_method
    if body.pt2_domain_tier:
        deck.control.pt2_domain_tier = body.pt2_domain_tier
    if body.pt2_domain_mode:
        deck.control.pt2_domain_mode = body.pt2_domain_mode
    if body.pt2_integral_mode:
        deck.control.pt2_integral_mode = body.pt2_integral_mode
    if body.pt2_level_shift is not None:
        deck.control.pt2_level_shift = float(body.pt2_level_shift)
    if body.pt2_orbital_feedback is not None:
        deck.control.pt2_orbital_feedback = bool(body.pt2_orbital_feedback)
    if body.pt2_opt_max_iter is not None:
        deck.control.pt2_opt_max_iter = int(body.pt2_opt_max_iter)
    if body.pt2_trust_radius is not None:
        deck.control.pt2_trust_radius = float(body.pt2_trust_radius)
    if body.pt2_denom_min is not None:
        deck.control.pt2_denom_min = float(body.pt2_denom_min)
    if body.pt2_max_ref_rise_ha is not None:
        deck.control.pt2_max_ref_rise_ha = float(body.pt2_max_ref_rise_ha)
    if body.pt2_max_orb_rotation_rad is not None:
        deck.control.pt2_max_orb_rotation_rad = float(body.pt2_max_orb_rotation_rad)
    if body.pt2_large_cas_fast_koopmans is not None:
        deck.control.pt2_large_cas_fast_koopmans = bool(body.pt2_large_cas_fast_koopmans)
    if (deck.control.mc_pdft_functional is not None or deck.control.mc_pdft_optimize_orbitals) and deck.control.pt2_method is not None:
        raise APIError(
            status_code=400,
            code="C1_COMBINATION_CONFLICT",
            message="Combination contract C1: mc_pdft_functional/mc_pdft_optimize_orbitals and pt2_method cannot be enabled simultaneously.",
            field="pt2_method",
        )
    if deck.control.mask_hops == 1 and deck.control.pt2_orbital_feedback:
        raise APIError(
            status_code=400,
            code="MASK_HOPS_PT2_CONFLICT",
            message=(
                "Mask-hops pairing conflict: mask_hops=1 cannot be combined with OO-PT2 "
                "(pt2_orbital_feedback=True) because 1-hop mask expansion deepens non-variational "
                "PT2 overshoot (PR #81). Use mask_hops=0 (strict) with pt2_max_ref_rise_ha=0.05 for OO-PT2."
            ),
            field="mask_hops",
        )

    deck_yaml = deck.to_yaml()
    deck_hash = compute_deck_hash(deck)
    basis = infer_deck_basis(deck) or body.basis
    mgr = _get_job_manager(request)
    # Scope in-process library:// resolution to the app's configured SpectatorLibrary & principal
    deck._spectator_library_override = request.app.state.spectator_library
    deck._spectator_library_owner = principal.subject

    def _run(job_id: str) -> Dict[str, Any]:
        from phatpsy.vb_driver import run_localized_vb

        state = run_localized_vb(deck, quiet=True, compare_regimes=body.compare_regimes)
        data = _serialize_via_save_results(state)
        if body.cube:
            from phatpsy.volumetric import compute_grid

            grid = compute_grid(state, grid_type="density")
            res_dir = mgr.results_dir
            if res_dir is not None:
                cube_path = res_dir / f"{job_id}.cube"
                grid.to_cube(str(cube_path))
                data["cube_file"] = f"results/{job_id}.cube"
            else:
                tmp_cube = Path(tempfile.gettempdir()) / f"phatpsy_{job_id}.cube"
                grid.to_cube(str(tmp_cube))
                data["cube_file"] = str(tmp_cube)
        data["provenance"] = build_provenance(
            method=str(state.get("method", deck.control.method)),
            basis=basis,
            deck_hash=deck_hash,
        )
        return data

    rec = mgr.submit(
        endpoint="/api/v1/vb",
        deck_yaml=deck_yaml,
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


@router.post(
    "/scan",
    status_code=202,
    summary="Submit a 1D or 2D Potential Energy Surface (PES) scan",
)
def post_scan(
    body: ScanRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)

    coord1: Any = None
    if body.bond:
        coord1 = _parse_bond_or_angle(body.bond, "bond", "bond")
    elif body.angle:
        coord1 = _parse_bond_or_angle(body.angle, "angle", "angle")
    elif body.coord is not None:
        coord1 = tuple(body.coord) if isinstance(body.coord, list) else body.coord

    if coord1 is None:
        raise APIError(
            status_code=422,
            code="MISSING_COORDINATE",
            message="Specify coordinate to scan via 'bond', 'angle', or 'coord'.",
            field="bond",
        )

    if body.values is not None:
        values1 = [float(v) for v in body.values]
    elif body.range is not None:
        values1 = _parse_range_str(body.range, "range")
    else:
        raise APIError(
            status_code=422,
            code="MISSING_RANGE",
            message="Specify scan points via 'range' ('start:stop:step') or 'values'.",
            field="range",
        )

    coord2: Any = None
    values2: Optional[List[float]] = None
    if body.bond2 or body.coord2 is not None:
        coord2 = (
            _parse_bond_or_angle(body.bond2, "bond", "bond2")
            if body.bond2
            else (tuple(body.coord2) if isinstance(body.coord2, list) else body.coord2)
        )
        if body.values2 is not None:
            values2 = [float(v) for v in body.values2]
        elif body.range2 is not None:
            values2 = _parse_range_str(body.range2, "range2")
        else:
            raise APIError(
                status_code=422,
                code="MISSING_RANGE2",
                message="Specify second scan points via 'range2' or 'values2' for 2D scan.",
                field="range2",
            )

    deck_yaml = deck.to_yaml()
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.pes import scan_1d, scan_2d

        if coord2 is not None and values2 is not None:
            res = scan_2d(
                deck, coord1, values1, coord2, values2, warm_restart=body.warm_restart, quiet=True
            )
        else:
            res = scan_1d(deck, coord1, values1, warm_restart=body.warm_restart, quiet=True)
        data = _serialize_via_save_json(res)
        data.setdefault("total_energy", float(res.min_energy))
        data["provenance"] = build_provenance(
            method=method_label,
            basis=basis,
            deck_hash=deck_hash,
        )
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/scan",
        deck_yaml=deck_yaml,
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


@router.post(
    "/opt",
    status_code=202,
    summary="Submit a BFGS ground-state geometry optimization",
)
def post_opt(
    body: OptRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)
    deck_yaml = deck.to_yaml()
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.optimize import optimize_geometry

        opt_kwargs: Dict[str, Any] = {
            "max_steps": body.max_steps,
            "grad_tol": body.grad_tol,
            "energy_tol": body.energy_tol,
            "warm_restart": body.warm_restart,
        }
        if body.step_limit is not None:
            opt_kwargs["step_limit"] = float(body.step_limit)
        opt = optimize_geometry(deck, **opt_kwargs)
        data = _serialize_via_save_json(opt)
        data.setdefault("total_energy", float(opt.final_energy))
        data["optimized_deck"] = opt.optimized_deck.to_dict()
        data["provenance"] = build_provenance(
            method=method_label,
            basis=basis,
            deck_hash=deck_hash,
        )
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/opt",
        deck_yaml=deck_yaml,
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)
