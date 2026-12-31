"""Extended REST API routes: 9 compute endpoints under /api/v1.

All 9 routes wrap existing PHATPSY Python functions behind the CLI handlers
(or tools/decompose_total_energy.py for /decompose):
  1. POST /api/v1/neb
  2. POST /api/v1/md
  3. POST /api/v1/freq
  4. POST /api/v1/irc
  5. POST /api/v1/dimer
  6. POST /api/v1/eom
  7. POST /api/v1/chemisorption
  8. POST /api/v1/cube        (async job with deck; sync 200 download/HTML with job_id)
  9. POST /api/v1/decompose
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request
from fastapi.responses import Response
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
    negotiate_format,
)
from phatpsy.api.routes import _parse_deck_from_payload
from phatpsy.api.routes_stage2 import _accepted_202, _get_job_manager, _serialize_via_save_json
from phatpsy.schema import CalculationDeck

router = APIRouter(prefix="/api/v1")

# Sentinel non-existent path so decompose_total_energy NEVER reads committed Stage 5 reports at runtime
_DISABLED_VIRIAL_REPORT = Path("__phatpsy_api_no_stage5_virial_lookup__.json")

# Stage 4 Ni(100) spectator coordinates (exact mirror of tools/decompose_total_energy.py)
_SURF_COORDS = [(4.70, 0.0, 0.0), (-4.70, 0.0, 0.0), (0.0, 4.70, 0.0), (0.0, -4.70, 0.0)]
_SUB_COORDS = [
    (2.35, 2.35, -3.32),
    (-2.35, 2.35, -3.32),
    (2.35, -2.35, -3.32),
    (-2.35, -2.35, -3.32),
]


# ---------------------------------------------------------------------------
# Request models (mirroring CLI flags & defaults)
# ---------------------------------------------------------------------------


class NEBRequest(BaseModel):
    initial: Union[Dict[str, Any], str] = Field(..., description="Reactant CalculationDeck.")
    final: Union[Dict[str, Any], str] = Field(..., description="Product CalculationDeck.")
    input_format: str = Field(default="yaml")
    images: int = Field(default=7, ge=3, description="Number of NEB images (CLI default: 7).")
    spring: float = Field(default=0.1, gt=0.0, description="Spring constant k (CLI default: 0.1).")
    max_iter: int = Field(default=40, ge=1, description="Maximum NEB iterations (CLI default: 40).")
    force_tol: float = Field(default=0.003, gt=0.0, description="Force tolerance (CLI default: 0.003).")
    climb: bool = Field(default=True, description="Enable Climbing-Image NEB (CLI default: True).")
    warm_restart: bool = Field(default=True, description="Reuse converged densities (CLI default: True).")


class MDRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(..., description="Initial CalculationDeck.")
    input_format: str = Field(default="yaml")
    steps: int = Field(default=50, ge=1, description="Number of MD steps (CLI default: 50).")
    dt: float = Field(default=0.5, gt=0.0, description="Time step in fs (CLI default: 0.5).")
    temp: float = Field(default=300.0, ge=0.0, description="Target temperature in K (CLI default: 300).")
    thermostat: Literal["nve", "berendsen", "rescale", "andersen"] = Field(
        default="nve", description="Thermostat ensemble (CLI default: nve)."
    )
    tau: float = Field(default=50.0, gt=0.0, description="Thermostat coupling time in fs (CLI default: 50).")
    no_com_removal: bool = Field(default=False, description="Disable COM drift removal.")
    warm_restart: bool = Field(default=True, description="Reuse converged densities.")


class FreqRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(..., description="CalculationDeck.")
    input_format: str = Field(default="yaml")
    step: float = Field(default=0.005, gt=0.0, description="Finite-difference step in Bohr (CLI default: 0.005).")
    method: Literal["central", "forward"] = Field(
        default="central", description="Differentiation method (CLI default: central)."
    )
    temp: float = Field(default=298.15, gt=0.0, description="Thermochemistry temperature in K (CLI default: 298.15).")
    pressure: float = Field(default=1.0, gt=0.0, description="Thermochemistry pressure in atm (CLI default: 1.0).")
    symmetry_number: int = Field(default=1, ge=1, description="Rotational symmetry number for RRHO entropy (default: 1).")
    no_project: bool = Field(default=False, description="Skip translational/rotational mode projection.")


class IRCRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(..., description="Transition-state CalculationDeck.")
    input_format: str = Field(default="yaml")
    step: float = Field(default=0.1, gt=0.0, description="IRC step size (CLI default: 0.1).")
    max_steps: int = Field(default=40, ge=1, description="Max steps per direction (CLI default: 40).")
    direction: Literal["both", "forward", "reverse"] = Field(
        default="both", description="IRC trace direction (CLI default: both)."
    )
    grad_tol: float = Field(default=1e-3, gt=0.0, description="Gradient tolerance (CLI default: 1e-3).")
    diff_step: float = Field(default=0.005, gt=0.0, description="Finite-difference step (CLI default: 0.005).")


class DimerRequest(BaseModel):
    deck: Optional[Union[Dict[str, Any], str]] = Field(
        default=None, description="Initial near-TS CalculationDeck."
    )
    neb_job_id: Optional[str] = Field(
        default=None, description="Completed /api/v1/neb job_id whose TS image seeds the Dimer search."
    )
    input_format: str = Field(default="yaml")
    method: Literal["dimer", "prfo"] = Field(
        default="dimer", description="Saddle refinement algorithm: 'dimer' (default) or 'prfo' (Baker/Bofill P-RFO)."
    )
    dimer_dist: float = Field(default=0.005, gt=0.0, description="Dimer separation in Bohr (CLI default: 0.005).")
    max_cycles: int = Field(default=40, ge=1, description="Maximum Dimer/P-RFO cycles (CLI default: 40).")
    force_tol: float = Field(default=1e-3, gt=0.0, description="Force tolerance (CLI default: 1e-3).")
    rot_tol: float = Field(default=1e-3, gt=0.0, description="Rotational tolerance (CLI default: 1e-3).")
    step_size: float = Field(default=0.005, gt=0.0, description="Hessian finite-difference step size in Bohr for P-RFO.")
    trust_radius: float = Field(default=0.15, gt=0.0, description="Initial trust radius in Bohr for P-RFO.")
    hessian_recalc: int = Field(default=5, ge=1, description="Cycles between exact Hessian recalculations for P-RFO.")
    hessian_method: Literal["forward", "central"] = Field(
        default="forward", description="Hessian differentiation method for P-RFO ('forward' or 'central')."
    )


class EOMRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(..., description="CalculationDeck.")
    input_format: str = Field(default="yaml")
    spacing: float = Field(default=0.25, gt=0.0, description="Grid spacing in Bohr (CLI default: 0.25).")
    temp: float = Field(default=298.15, gt=0.0, description="Temperature in K (CLI default: 298.15).")
    probe_wavelengths: Optional[Union[str, List[float]]] = Field(
        default="589.3,632.8", description="Probe wavelengths in nm (CLI default: '589.3,632.8')."
    )


class ChemisorptionRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(..., description="Slab+adsorbate CalculationDeck.")
    input_format: str = Field(default="yaml")
    mode: Literal["energy", "sites", "vib", "scls", "all"] = Field(
        default="energy", description="Chemisorption analysis mode (default: energy)."
    )
    site: Literal["top", "bridge", "hollow"] = Field(
        default="top", description="Adsorption site (CLI default: top)."
    )
    lattice: float = Field(default=4.71, gt=0.0, description="Surface lattice constant in Bohr (CLI default: 4.71).")
    atom: str = Field(default="Ni1", description="Target atom ID for C4v projection (CLI default: Ni1).")
    c4v: bool = Field(default=False, description="Include C4v d-band projection modifier.")


class CubeRequest(BaseModel):
    deck: Optional[Union[Dict[str, Any], str]] = Field(
        default=None, description="CalculationDeck for fresh volumetric grid evaluation (async job)."
    )
    job_id: Optional[str] = Field(
        default=None, description="Completed /vb (with cube=true) or /cube job_id for sync download/HTML."
    )
    input_format: str = Field(default="yaml")
    mo: Optional[int] = Field(default=None, description="1-based MO index.")
    ao: Optional[int] = Field(default=None, description="1-based AO index.")
    vb_orbital: Optional[int] = Field(default=None, description="1-based localized VB orbital index.")
    density: bool = Field(default=False, description="Evaluate total electron density rho(r).")
    spin_density: bool = Field(default=False, description="Evaluate spin density Delta rho_s(r).")
    deformation: bool = Field(default=False, description="Evaluate deformation density Delta rho(r).")
    esp: bool = Field(default=False, description="Evaluate molecular electrostatic potential (ESP).")
    isovalue: Optional[float] = Field(default=None, description="Optional isosurface contour value.")
    spacing: float = Field(default=0.2, gt=0.0, description="Grid voxel spacing in Bohr (CLI default: 0.2).")
    padding: float = Field(default=3.0, gt=0.0, description="Spatial padding in Bohr (CLI default: 3.0).")


class DecomposeRequest(BaseModel):
    deck: Optional[Union[Dict[str, Any], str]] = Field(
        default=None, description="YAML/JSON CalculationDeck to decompose."
    )
    system_name: Optional[str] = Field(
        default=None, description="Named validation system: 'CO/Ni(100)' or 'NO/Ni4Ni9(100)'."
    )
    input_format: str = Field(default="yaml")
    method: Literal["exact_joint_pk", "model_potential"] = Field(
        default="exact_joint_pk", description="Embedding method (default: exact_joint_pk)."
    )
    z_bohr: Optional[float] = Field(
        default=None, description="Adsorbate height z in Bohr (required when system_name is given)."
    )


# ---------------------------------------------------------------------------
# 1. POST /api/v1/neb
# ---------------------------------------------------------------------------


@router.post("/neb", status_code=202, summary="Submit a Climbing-Image NEB reaction pathway search")
def post_neb(
    body: NEBRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    initial_deck = _parse_deck_from_payload(body.initial, body.input_format)
    final_deck = _parse_deck_from_payload(body.final, body.input_format)
    init_hash = compute_deck_hash(initial_deck)
    final_hash = compute_deck_hash(final_deck)
    method_label = infer_deck_method(initial_deck)
    basis = infer_deck_basis(initial_deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.neb import neb_search

        res = neb_search(
            initial_deck=initial_deck,
            final_deck=final_deck,
            num_images=body.images,
            k_spring=body.spring,
            max_iterations=body.max_iter,
            force_tol=body.force_tol,
            climb=body.climb,
            warm_restart=body.warm_restart,
            quiet=True,
        )
        data = _serialize_via_save_json(res)
        data["transition_state_deck"] = res.transition_state_deck.to_dict()
        prov = build_provenance(method=method_label, basis=basis, deck_hash=init_hash)
        prov["initial_deck_hash"] = init_hash
        prov["final_deck_hash"] = final_hash
        data["provenance"] = prov
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/neb",
        deck_yaml=initial_deck.to_yaml(),
        deck_hash=init_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 2. POST /api/v1/md
# ---------------------------------------------------------------------------


@router.post("/md", status_code=202, summary="Submit a Born-Oppenheimer Molecular Dynamics (BOMD) simulation")
def post_md(
    body: MDRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.md import run_md

        res = run_md(
            deck=deck,
            time_step_fs=body.dt,
            num_steps=body.steps,
            temperature_k=body.temp,
            ensemble=body.thermostat,
            tau_fs=body.tau,
            remove_com_drift=not body.no_com_removal,
            warm_restart=body.warm_restart,
            quiet=True,
        )
        data = _serialize_via_save_json(res)
        data["provenance"] = build_provenance(
            method=method_label, basis=basis, deck_hash=deck_hash
        )
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/md",
        deck_yaml=deck.to_yaml(),
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 3. POST /api/v1/freq
# ---------------------------------------------------------------------------


@router.post("/freq", status_code=202, summary="Submit harmonic vibrational frequency and RRHO thermochemistry analysis")
def post_freq(
    body: FreqRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.driver import PhatpsyDriver
        from phatpsy.vibrations import compute_vibrations

        driver = PhatpsyDriver(quiet=True)
        vib_res = compute_vibrations(
            deck=deck,
            driver=driver,
            step_size=body.step,
            method=body.method,
            project_tr=not body.no_project,
            temperature_k=body.temp,
            pressure_atm=body.pressure,
            symmetry_number=body.symmetry_number,
            quiet=True,
        )
        data = _serialize_via_save_json(vib_res)
        data["provenance"] = build_provenance(
            method=method_label, basis=basis, deck_hash=deck_hash
        )
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/freq",
        deck_yaml=deck.to_yaml(),
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 4. POST /api/v1/irc
# ---------------------------------------------------------------------------


@router.post("/irc", status_code=202, summary="Submit an Intrinsic Reaction Coordinate (IRC) pathway trace")
def post_irc(
    body: IRCRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.driver import PhatpsyDriver
        from phatpsy.irc import compute_irc

        driver = PhatpsyDriver(quiet=True)
        irc_res = compute_irc(
            deck=deck,
            driver=driver,
            step_size=body.step,
            max_steps=body.max_steps,
            direction=body.direction,
            grad_tol=body.grad_tol,
            finite_diff_step=body.diff_step,
            quiet=True,
        )
        data = _serialize_via_save_json(irc_res)
        data["provenance"] = build_provenance(
            method=method_label, basis=basis, deck_hash=deck_hash
        )
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/irc",
        deck_yaml=deck.to_yaml(),
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 5. POST /api/v1/dimer
# ---------------------------------------------------------------------------


@router.post("/dimer", status_code=202, summary="Submit a Dimer transition-state saddle refinement")
def post_dimer(
    body: DimerRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    mgr = _get_job_manager(request)
    if body.deck is None and body.neb_job_id is None:
        raise APIError(
            status_code=422,
            code="MISSING_DECK",
            message="Provide either 'deck' or a completed 'neb_job_id'.",
            field="deck",
        )

    if body.neb_job_id is not None:
        neb_rec = mgr.store.get(body.neb_job_id)
        if neb_rec is None or neb_rec.owner_subject != principal.subject:
            raise APIError(
                status_code=404,
                code="JOB_NOT_FOUND",
                message=f"NEB job '{body.neb_job_id}' not found.",
                field="neb_job_id",
            )
        if neb_rec.status != "done":
            raise APIError(
                status_code=409,
                code="JOB_NOT_DONE",
                message=f"NEB job '{body.neb_job_id}' is '{neb_rec.status}', not 'done'.",
                field="neb_job_id",
            )
        neb_res = mgr.load_result(neb_rec) or {}
        ts_deck_dict = neb_res.get("transition_state_deck")
        if not ts_deck_dict:
            raise APIError(
                status_code=422,
                code="INVALID_NEB_RESULT",
                message=f"Job '{body.neb_job_id}' does not contain a transition_state_deck.",
                field="neb_job_id",
            )
        deck = CalculationDeck.from_dict(ts_deck_dict)
    else:
        deck = _parse_deck_from_payload(body.deck, body.input_format)  # type: ignore[arg-type]

    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.dimer import dimer_search, refine_saddle_prfo
        from phatpsy.driver import PhatpsyDriver

        driver = PhatpsyDriver(quiet=True)
        if body.method == "prfo":
            dimer_res = refine_saddle_prfo(
                deck=deck,
                driver=driver,
                max_cycles=body.max_cycles,
                force_tol=body.force_tol,
                step_size=body.step_size,
                trust_radius=body.trust_radius,
                hessian_recalc=body.hessian_recalc,
                hessian_method=body.hessian_method,
                quiet=True,
            )
        else:
            dimer_res = dimer_search(
                deck=deck,
                driver=driver,
                dimer_dist=body.dimer_dist,
                max_cycles=body.max_cycles,
                force_tol=body.force_tol,
                rot_tol=body.rot_tol,
                quiet=True,
            )
        data = _serialize_via_save_json(dimer_res)
        data["saddle_deck"] = dimer_res.saddle_deck.to_dict()
        data["provenance"] = build_provenance(
            method=method_label, basis=basis, deck_hash=deck_hash
        )
        return data

    rec = mgr.submit(
        endpoint="/api/v1/dimer",
        deck_yaml=deck.to_yaml(),
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 6. POST /api/v1/eom
# ---------------------------------------------------------------------------


@router.post("/eom", status_code=202, summary="Submit Electronic, Optical & Magnetic (EOM) response properties")
def post_eom(
    body: EOMRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    probe_wls: Optional[List[float]] = None
    if body.probe_wavelengths is not None:
        if isinstance(body.probe_wavelengths, str):
            try:
                probe_wls = [
                    float(w.strip()) for w in body.probe_wavelengths.split(",") if w.strip()
                ]
            except ValueError as exc:
                raise APIError(
                    status_code=422,
                    code="INVALID_WAVELENGTHS",
                    message=f"Invalid probe_wavelengths '{body.probe_wavelengths}'.",
                    field="probe_wavelengths",
                ) from exc
        else:
            probe_wls = [float(w) for w in body.probe_wavelengths]

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.driver import PhatpsyDriver
        from phatpsy.eom import compute_eom

        driver = PhatpsyDriver(quiet=True)
        eom_res = compute_eom(
            deck=deck,
            driver=driver,
            grid_spacing=body.spacing,
            temperature_k=body.temp,
            dynamic_wavelengths=probe_wls,
            quiet=True,
        )
        data = _serialize_via_save_json(eom_res)
        data["provenance"] = build_provenance(
            method=method_label, basis=basis, deck_hash=deck_hash
        )
        return data

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/eom",
        deck_yaml=deck.to_yaml(),
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 7. POST /api/v1/chemisorption
# ---------------------------------------------------------------------------


@router.post("/chemisorption", status_code=202, summary="Submit transition-metal chemisorption analysis")
def post_chemisorption(
    body: ChemisorptionRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    deck = _parse_deck_from_payload(body.deck, body.input_format)
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.chemisorption import (
            compute_chemisorption_vibrational_shift,
            compute_surface_core_level_shifts,
            evaluate_chemisorption_energy,
            project_c4v_dband,
            scan_lateral_chemisorption_pes,
        )
        from phatpsy.driver import PhatpsyDriver

        driver = PhatpsyDriver(quiet=True)
        res_dict: Dict[str, Any] = {"mode": body.mode, "site": body.site}

        if body.mode in ("energy", "all"):
            ads_e = evaluate_chemisorption_energy(deck, driver=driver, site_name=body.site)
            res_dict["chemisorption_energy"] = ads_e.to_dict()
        if body.c4v or body.mode == "all":
            c4v_proj = project_c4v_dband(deck, atom_id=body.atom, driver=driver)
            res_dict["c4v_dband_projection"] = c4v_proj.to_dict()
        if body.mode in ("sites", "all"):
            pes = scan_lateral_chemisorption_pes(deck, driver=driver, lattice_a=body.lattice)
            res_dict["lateral_pes"] = pes.to_dict()
        if body.mode in ("vib", "all"):
            vib_shift = compute_chemisorption_vibrational_shift(deck, driver=driver)
            res_dict["vibrational_shift"] = vib_shift.to_dict()
        if body.mode in ("scls", "all"):
            scls = compute_surface_core_level_shifts(deck, driver=driver)
            res_dict["scls"] = scls.to_dict()

        res_dict["provenance"] = build_provenance(
            method=method_label, basis=basis, deck_hash=deck_hash
        )
        return res_dict

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/chemisorption",
        deck_yaml=deck.to_yaml(),
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 8. POST /api/v1/cube (sync download/HTML with job_id; async job with deck)
# ---------------------------------------------------------------------------


def _resolve_cube_path(mgr: JobManager, cube_file: str) -> Path:
    p = Path(cube_file)
    if p.is_absolute():
        return p
    if mgr.data_dir is not None:
        return mgr.data_dir / cube_file
    return p


@router.post(
    "/cube",
    summary="Evaluate a 3D volumetric Gaussian Cube (job with deck) or serve a stored cube (sync with job_id)",
)
def post_cube(
    body: CubeRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    format: Optional[str] = Query(
        default=None, description="For job_id downloads: cube, html, json, or yaml."
    ),
    principal: Principal = Depends(require_principal),
):
    mgr = _get_job_manager(request)

    if body.job_id is None and body.deck is None:
        raise APIError(
            status_code=422,
            code="MISSING_INPUT",
            message="Provide either 'deck' (compute fresh cube job) or 'job_id' (serve stored cube).",
            field="deck",
        )

    # Form A: Synchronous serve of a stored .cube from a completed /vb or /cube job
    if body.job_id is not None:
        rec = mgr.store.get(body.job_id)
        if rec is None or rec.owner_subject != principal.subject:
            raise APIError(
                status_code=404,
                code="JOB_NOT_FOUND",
                message=f"Job '{body.job_id}' not found.",
                field="job_id",
            )
        if rec.status != "done":
            raise APIError(
                status_code=409,
                code="JOB_NOT_DONE",
                message=f"Job '{body.job_id}' has status '{rec.status}', not 'done'.",
                field="job_id",
            )
        res_data = mgr.load_result(rec) or {}
        cube_rel = res_data.get("cube_file")
        if not cube_rel:
            raise APIError(
                status_code=404,
                code="CUBE_NOT_FOUND",
                message=f"Job '{body.job_id}' did not produce a .cube file.",
                field="job_id",
            )
        cube_path = _resolve_cube_path(mgr, str(cube_rel))
        if not cube_path.is_file():
            raise APIError(
                status_code=404,
                code="CUBE_NOT_FOUND",
                message=f"Stored cube file for job '{body.job_id}' is missing on disk.",
                field="job_id",
            )

        accept = request.headers.get("accept", "").lower()
        fmt_req = format.strip().lower() if format is not None else None

        if fmt_req == "cube" or (fmt_req is None and "text/plain" in accept):
            cube_bytes = cube_path.read_bytes()
            return Response(
                content=cube_bytes,
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{body.job_id}.cube"'},
            )

        if fmt_req == "html" or (fmt_req is None and "text/html" in accept and "application/json" not in accept):
            viewer_html = res_data.get("viewer_html")
            if not viewer_html:
                from phatpsy.visualizer import visualize_grid
                from phatpsy.volumetric import load_cube

                grid = load_cube(str(cube_path))
                with tempfile.NamedTemporaryFile("w+", suffix=".html", encoding="utf-8", delete=True) as tf:
                    visualize_grid(grid, isovalue=body.isovalue, output_path=tf.name, auto_open=False)
                    tf.seek(0)
                    viewer_html = tf.read()
            return Response(content=viewer_html, media_type="text/html; charset=utf-8")

        payload = {
            "job_id": body.job_id,
            "cube_file": str(cube_rel),
            "cube_text": cube_path.read_text(encoding="utf-8"),
            "provenance": res_data.get("provenance") or build_provenance(deck_hash=rec.deck_hash),
        }
        return format_response(
            payload, request, format_param=format, title=f"PHATPSY 2.0 Cube ({body.job_id})"
        )

    # Form B: Async job computing fresh volumetric grid from deck
    deck = _parse_deck_from_payload(body.deck, body.input_format)  # type: ignore[arg-type]
    deck_hash = compute_deck_hash(deck)
    method_label = infer_deck_method(deck)
    basis = infer_deck_basis(deck)

    def _run(job_id: str) -> Dict[str, Any]:
        from phatpsy.driver import PhatpsyDriver
        from phatpsy.visualizer import visualize_grid
        from phatpsy.volumetric import compute_grid

        driver = PhatpsyDriver(quiet=True)
        res = driver.run_deck(deck, quiet=True)
        if res is None:
            raise RuntimeError("Calculation returned no results for cube evaluation.")

        property_grid = None
        if body.esp and (
            body.density
            or not (body.mo or body.ao or body.vb_orbital or body.spin_density or body.deformation)
        ):
            grid = compute_grid(res, grid_type="density", spacing=body.spacing, padding=body.padding)
            property_grid = compute_grid(res, grid_type="esp", spacing=body.spacing, padding=body.padding)
            grid_kind = "density+esp"
        elif body.vb_orbital is not None:
            grid = compute_grid(
                res, grid_type="vb_orbital", vb_orbital_index=body.vb_orbital,
                spacing=body.spacing, padding=body.padding,
            )
            grid_kind = "vb_orbital"
        elif body.ao is not None:
            grid = compute_grid(
                res, grid_type="ao", ao_index=body.ao,
                spacing=body.spacing, padding=body.padding,
            )
            grid_kind = "ao"
        elif body.mo is not None:
            grid = compute_grid(
                res, grid_type="mo", mo_index=body.mo,
                spacing=body.spacing, padding=body.padding,
            )
            grid_kind = "mo"
        elif body.spin_density:
            grid = compute_grid(res, grid_type="spin_density", spacing=body.spacing, padding=body.padding)
            grid_kind = "spin_density"
        elif body.deformation:
            grid = compute_grid(res, grid_type="deformation", spacing=body.spacing, padding=body.padding)
            grid_kind = "deformation"
        elif body.esp:
            grid = compute_grid(res, grid_type="esp", spacing=body.spacing, padding=body.padding)
            grid_kind = "esp"
        else:
            grid = compute_grid(res, grid_type="density", spacing=body.spacing, padding=body.padding)
            grid_kind = "density"

        res_dir = mgr.results_dir
        if res_dir is not None:
            cube_path = res_dir / f"{job_id}.cube"
            grid.to_cube(str(cube_path))
            cube_rel = f"results/{job_id}.cube"
        else:
            cube_path = Path(tempfile.gettempdir()) / f"phatpsy_{job_id}.cube"
            grid.to_cube(str(cube_path))
            cube_rel = str(cube_path)

        with tempfile.NamedTemporaryFile("w+", suffix=".html", encoding="utf-8", delete=True) as tf:
            visualize_grid(
                grid,
                isovalue=body.isovalue,
                property_grid=property_grid,
                output_path=tf.name,
                auto_open=False,
            )
            tf.seek(0)
            viewer_html = tf.read()

        return {
            "grid_type": grid_kind,
            "cube_file": cube_rel,
            "dimensions": list(grid.dimensions),
            "voxel_volume": float(grid.voxel_volume),
            "min_value": float(grid.min_value),
            "max_value": float(grid.max_value),
            "integral": float(grid.integrate()),
            "viewer_html": viewer_html,
            "provenance": build_provenance(
                method=method_label, basis=basis, deck_hash=deck_hash
            ),
        }

    rec = mgr.submit(
        endpoint="/api/v1/cube",
        deck_yaml=deck.to_yaml(),
        deck_hash=deck_hash,
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)


# ---------------------------------------------------------------------------
# 9. POST /api/v1/decompose
# ---------------------------------------------------------------------------


def _build_embedded_system_for_decompose(
    *,
    deck: Optional[CalculationDeck],
    system_name: Optional[str],
    z_bohr: Optional[float],
) -> Dict[str, Any]:
    """Build active AO integrals and frozen spectator environments using phatpsy primitives."""
    from phatpsy.embedding import FrozenEnvironmentAtom
    from phatpsy.localized_vb import atom_basis
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals

    if system_name is not None:
        from tools.validate_env_boundary_curves import _ni_spectator_env

        surf_envs = [_ni_spectator_env(c, "SZ") for c in _SURF_COORDS]
        if system_name == "CO/Ni(100)":
            cC = (0.0, 0.0, float(z_bohr))  # type: ignore[arg-type]
            cO = (0.0, 0.0, float(z_bohr) + 2.132)  # type: ignore[arg-type]
            bC, bO = atom_basis(cC, "C", "SZ"), atom_basis(cO, "O", "SZ")
            act_ints = sto_ng_ao_integrals([(6.0, cC, bC), (8.0, cO, bO)], n_prim=8)
            return {
                "system_name": "CO/Ni(100)",
                "act_ints": act_ints,
                "act_Z": [6.0, 8.0],
                "act_xyz": [cC, cO],
                "env_atoms": surf_envs,
                "n_alpha": 7,
                "n_beta": 7,
                "e3_kwargs": {"n_eta": 20, "n_phi": 10, "lmax_exch": 8},
            }
        if system_name == "NO/Ni4Ni9(100)":
            sub_envs = [_ni_spectator_env(c, "SZ") for c in _SUB_COORDS]
            ring8_envs = surf_envs + sub_envs
            cN = (0.0, 0.0, float(z_bohr))  # type: ignore[arg-type]
            cO = (0.0, 0.0, float(z_bohr) + 2.175)  # type: ignore[arg-type]
            bN, bO = atom_basis(cN, "N", "SZ"), atom_basis(cO, "O", "SZ")
            act_ints = sto_ng_ao_integrals([(7.0, cN, bN), (8.0, cO, bO)], n_prim=8)
            return {
                "system_name": "NO/Ni4Ni9(100)",
                "act_ints": act_ints,
                "act_Z": [7.0, 8.0],
                "act_xyz": [cN, cO],
                "env_atoms": ring8_envs,
                "n_alpha": 8,
                "n_beta": 7,
                "e3_kwargs": {"n_eta": 18, "n_phi": 8, "lmax_exch": 8},
            }
        raise ValueError(f"Unknown system_name '{system_name}'.")

    assert deck is not None
    basis_name = infer_deck_basis(deck) or "SZ"
    act_atoms = [a for a in deck.geometry if not getattr(a, "fixed", False)]
    env_raw = [a for a in deck.geometry if getattr(a, "fixed", False)]
    if not act_atoms:
        act_atoms = list(deck.geometry)
        env_raw = []

    from phatpsy.basis import get_element_basis

    act_spec = []
    act_Z: List[float] = []
    act_xyz: List[Tuple[float, float, float]] = []
    n_elec_act = 0
    for a in act_atoms:
        xyz = tuple(float(v) for v in a.xyz)
        el_basis = getattr(a, "basis", None) or basis_name
        bas = atom_basis(xyz, a.element, el_basis)
        z_nuc = float(get_element_basis(a.element, basis_name=el_basis).atomic_number)
        act_spec.append((z_nuc, xyz, bas))
        act_Z.append(z_nuc)
        act_xyz.append(xyz)
        n_elec_act += int(round(z_nuc))

    n_unpaired = abs(int(getattr(deck, "net_spin", 0) or 0))
    n_alpha = (n_elec_act + n_unpaired) // 2
    n_beta = n_elec_act - n_alpha

    act_ints = sto_ng_ao_integrals(act_spec, n_prim=8)
    env_atoms: List[FrozenEnvironmentAtom] = []
    for a in env_raw:
        xyz = tuple(float(v) for v in a.xyz)
        el_basis = getattr(a, "basis", None) or basis_name
        bas = atom_basis(xyz, a.element, el_basis)
        z_nuc = float(get_element_basis(a.element, basis_name=el_basis).atomic_number)
        env_atoms.append(
            FrozenEnvironmentAtom.from_atomic_rhf(
                z_nuc, xyz, bas, n_occ=int(round(z_nuc)) // 2
            )
        )

    return {
        "system_name": deck.title or "deck_system",
        "act_ints": act_ints,
        "act_Z": act_Z,
        "act_xyz": act_xyz,
        "env_atoms": env_atoms,
        "n_alpha": n_alpha,
        "n_beta": n_beta,
        "e3_kwargs": {"n_eta": 20, "n_phi": 10, "lmax_exch": 8},
    }


@router.post("/decompose", status_code=202, summary="Submit total-energy decomposition (ASCII + TeX term table)")
def post_decompose(
    body: DecomposeRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_principal),
):
    if body.deck is None and body.system_name is None:
        raise APIError(
            status_code=422,
            code="MISSING_INPUT",
            message="Provide either 'deck' or 'system_name' ('CO/Ni(100)' or 'NO/Ni4Ni9(100)').",
            field="deck",
        )
    if body.system_name is not None:
        if body.system_name not in ("CO/Ni(100)", "NO/Ni4Ni9(100)"):
            raise APIError(
                status_code=422,
                code="UNKNOWN_SYSTEM",
                message=f"Unknown system_name '{body.system_name}'. Expected 'CO/Ni(100)' or 'NO/Ni4Ni9(100)'.",
                field="system_name",
            )
        if body.z_bohr is None:
            raise APIError(
                status_code=422,
                code="MISSING_Z_BOHR",
                message="Parameter 'z_bohr' is required when 'system_name' is specified.",
                field="z_bohr",
            )

    deck: Optional[CalculationDeck] = (
        _parse_deck_from_payload(body.deck, body.input_format) if body.deck is not None else None
    )
    deck_yaml = deck.to_yaml() if deck is not None else f"system_name: {body.system_name}\nz_bohr: {body.z_bohr}\n"
    deck_hash = compute_deck_hash(deck) if deck is not None else None
    basis = infer_deck_basis(deck) if deck is not None else "SZ"

    def _run(_job_id: str) -> Dict[str, Any]:
        from phatpsy.energy_decomposition import (
            decompose_corrected_vb_energy,
            decompose_total_energy,
            render_decomposition_markdown,
            solve_embedded_uhf_densities,
        )

        # Dynamic-correlation VB path when deck enables MC-PDFT or Pair-Domain PT2
        if deck is not None and (
            deck.control.mc_pdft_functional is not None
            or deck.control.pt2_method is not None
        ):
            from phatpsy.vb_driver import run_localized_vb

            state = run_localized_vb(deck, quiet=True)
            decomp = state.get("energy_decomposition") or decompose_corrected_vb_energy(
                state, system_name=deck.title
            )
            md_ascii = render_decomposition_markdown(decomp, fmt="ascii")
            md_tex = render_decomposition_markdown(decomp, fmt="tex")
            md_both = render_decomposition_markdown(decomp, fmt="both")
            return {
                "system_name": decomp["system"],
                "method": decomp["method"],
                "z_bohr": body.z_bohr,
                "decomposition": decomp,
                "sum_rule_residual": float(decomp["sum_rule"]["residual_ha"]),
                "sum_rule_passed": bool(decomp["sum_rule"]["passed"]),
                "markdown_ascii": md_ascii,
                "markdown_tex": md_tex,
                "markdown_both": md_both,
                "provenance": build_provenance(
                    method=decomp["method"], basis=basis, deck_hash=deck_hash
                ),
            }

        from phatpsy.embedding import (
            embed_model_potential_spectators,
            embed_polyatomic_in_environment,
        )

        sys_cfg = _build_embedded_system_for_decompose(
            deck=deck, system_name=body.system_name, z_bohr=body.z_bohr
        )
        if body.method == "exact_joint_pk":
            kw = sys_cfg["e3_kwargs"]
            ints = embed_polyatomic_in_environment(
                sys_cfg["act_ints"],
                sys_cfg["act_Z"],
                sys_cfg["act_xyz"],
                sys_cfg["env_atoms"],
                n_eta=kw["n_eta"],
                n_phi=kw["n_phi"],
                lmax_exch=kw["lmax_exch"],
            )
        else:
            ints = embed_model_potential_spectators(
                sys_cfg["act_ints"],
                sys_cfg["act_Z"],
                sys_cfg["act_xyz"],
                sys_cfg["env_atoms"],
                spectator_model_potentials=None,
                include_exchange=True,
                include_internal_env_energy=True,
                ovlp_cutoff=12.0,
            )

        Da, Db, _, _ = solve_embedded_uhf_densities(ints, sys_cfg["n_alpha"], sys_cfg["n_beta"])
        decomp = decompose_total_energy(
            ints,
            Da,
            Db,
            body.method,
            system_name=sys_cfg["system_name"],
            z_bohr=body.z_bohr,
            act_Z=sys_cfg["act_Z"],
            act_xyz=sys_cfg["act_xyz"],
            env_atoms=sys_cfg["env_atoms"],
            virial_report_path=_DISABLED_VIRIAL_REPORT,
        )
        md_ascii = render_decomposition_markdown(decomp, fmt="ascii")
        md_tex = render_decomposition_markdown(decomp, fmt="tex")
        md_both = render_decomposition_markdown(decomp, fmt="both")

        return {
            "system_name": sys_cfg["system_name"],
            "method": body.method,
            "z_bohr": body.z_bohr,
            "decomposition": decomp,
            "sum_rule_residual": float(decomp["sum_rule"]["residual_ha"]),
            "sum_rule_passed": bool(decomp["sum_rule"]["passed"]),
            "markdown_ascii": md_ascii,
            "markdown_tex": md_tex,
            "markdown_both": md_both,
            "provenance": build_provenance(
                method=body.method, basis=basis, deck_hash=deck_hash
            ),
        }

    mgr = _get_job_manager(request)
    rec = mgr.submit(
        endpoint="/api/v1/decompose",
        deck_yaml=deck_yaml,
        deck_hash=deck_hash or f"system:{body.system_name}:{body.z_bohr}",
        runner=_run,
        background_tasks=background_tasks,
        request_json=body.model_dump(),
        owner_subject=principal.subject,
    )
    return _accepted_202(rec)
