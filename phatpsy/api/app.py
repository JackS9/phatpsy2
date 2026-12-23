"""FastAPI application factory and uvicorn server entry point for PHATPSY 2.0."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from phatpsy.api.auth import AuthProvider, LocalAllowAllAuthProvider, Principal, require_principal
from phatpsy.api.jobs import DEFAULT_DATA_DIR, JobManager
from phatpsy.api.responses import API_VERSION, ENGINE_VERSION, APIError, error_response
from phatpsy.api.routes import router as v1_router
from phatpsy.api.routes_stage2 import router as v1_stage2_router
from phatpsy.api.routes_stage3 import router as v1_stage3_router
from phatpsy.api.storage import InMemoryJobStore, JobStore, SQLiteJobStore


CONSOLE_DIABATIC_EXAMPLES: tuple[Dict[str, Any], ...] = (
    {
        "id": "lif_diabatic_crossing",
        "title": "LiF Diabatic vs Adiabatic Crossing",
        "dataset": "data/diagnostics/lif_diabatic_series.json",
        "default_deck": "LiF_ionic_localized_vb.yaml",
        "reference_decks": {
            "ionic": "examples/LiF_ionic_localized_vb.yaml",
            "covalent": "examples/LiF_covalent_localized_vb.yaml",
        },
    },
)

CONSOLE_TUTORIAL_EXAMPLES: tuple[Dict[str, Any], ...] = (
    {
        "id": "n2_dinitrogen_lvb",
        "rung": "1a",
        "title": "N2 Dinitrogen Triple Bond (Localized VB)",
        "default_deck": "N2_localized_vb.yaml",
        "reference_deck": "examples/N2_localized_vb.yaml",
        "dataset": "data/showcase/n2_showcase.json",
        "recommended_endpoint": "/api/v1/vb",
        "basis": "DZP",
        "bond_length_bohr": 2.0744,
        "spin_note": "Closed-shell singlet (CAS(6e,6o), 400 dets, science-only YAML inheriting DZP default): top converged rung mc_pdft_dzp (ftPBE, grid 4) r_e=2.0920 Bohr (expt 2.0744), omega_e=2316.14 cm^-1 (expt 2358.57), D_0=9.6306 eV vs ATcT 9.75429+/-0.00049 eV (D_e=9.7742 vs 9.91 eV), mu=0.0 D. Mutually exclusive pt2_dzp: D_0=8.4553 eV (MC-PDFT and PT2 are never summed). Localization price lvb_dzp vs oo_cas_dzp: +1.0683 mHa. Use preset lvb_sz (~1 s) for fast live runs.",
        "docs_path": "docs/user/n2_co_diatomics.md",
    },
    {
        "id": "co_carbon_monoxide_lvb",
        "rung": "1b",
        "title": "CO Carbon Monoxide Dative-π Bond (Localized VB)",
        "default_deck": "CO_localized_vb.yaml",
        "reference_deck": "examples/CO_localized_vb.yaml",
        "dataset": "data/showcase/co_showcase.json",
        "recommended_endpoint": "/api/v1/vb",
        "basis": "DZP",
        "bond_length_bohr": 2.132,
        "spin_note": "Closed-shell singlet (neutral dative-π valence_config with zero formal charges, CAS(6e,6o), 400 dets, DZP default): top converged rung mc_pdft_dzp (ftPBE, grid 4) r_e=2.1500 Bohr (expt 2.132), omega_e=2128.96 cm^-1 (expt 2169.81), D_0=10.8273 eV vs ATcT 11.11092+/-0.00057 eV (D_e=10.9593 vs 11.23 eV), mu_e=0.4398 D (C(-) O(+); expt mu_e~0.123 D, mu(v=0)=0.10980+/-0.00003 D). Mutually exclusive pt2_dzp: D_0=10.2929 eV (never summed). Localization price: +1.0559 mHa. Use preset lvb_sz (~1.5 s) for fast live runs.",
        "docs_path": "docs/user/n2_co_diatomics.md",
    },
    {
        "id": "no_open_shell_radical",
        "rung": "2a",
        "title": "NO Open-Shell Doublet Radical (X²Π)",
        "default_deck": "NO_localized_vb.yaml",
        "reference_deck": "examples/NO_localized_vb.yaml",
        "dataset": "data/showcase/no_showcase.json",
        "recommended_endpoint": "/api/v1/vb",
        "basis": "DZP",
        "bond_length_bohr": 2.1747,
        "spin_note": "Open-shell doublet (2S=1, net_spin=1, physical_net_spin=1, CAS(7e,6o), 300 dets, 2S+1=2, DZP default): top converged rung mc_pdft_dzp (ftPBE, grid 4) r_e=2.2071 Bohr (expt 2.1747), omega_e=1866.42 cm^-1 (expt 1904.2), D_0=6.3770 eV vs Mar 2026 6.496391+/-0.000025 eV (D_e=6.4927 vs 6.61 eV), mu_e=0.2436 D (N(-) O(+); expt mu(v=0)=0.15872 D), Lowdin spins N1=0.6666/O1=0.3334. Mutually exclusive pt2_dzp: D_0=5.3447 eV (never summed). Localization price: +2.1003 mHa. Use preset lvb_sz (~1 s) for fast live runs.",
        "docs_path": "docs/user/no_open_shell_radical.md",
    },
    {
        "id": "eo_to_aa_isomerization",
        "rung": "3",
        "title": "EO → AA Stepwise Isomerization (Localized VB CAS(4e,4o))",
        "default_deck": "EO_localized_vb.yaml",
        "reference_deck": "examples/EO_localized_vb.yaml",
        "reference_decks": {
            "EO": "examples/EO_localized_vb.yaml",
            "TS1": "examples/EO_to_Biradical_TS1_localized_vb.yaml",
            "BIRAD": "examples/EO_Biradical_localized_vb.yaml",
            "TS2": "examples/EO_to_AA_TS_localized_vb.yaml",
            "AA": "examples/AA_localized_vb.yaml",
        },
        "legacy_deck": "examples/EO.yaml",
        "dataset": "data/eo_to_aa_localized_vb/summary.json",
        "recommended_endpoint": "/api/v1/vb",
        "basis": "SZ",
        "spin_note": "Closed-shell singlet (net_spin=0, spin_unrestricted=false, CAS(4e,4o), 10 inactive + 4 active on {C1,C2,O1,H3}, bond_local, explicit SZ/STO-6G vs. ADF-TZP API default): EO E=-152.295193 Ha (-V/T=2.0152), TS1 +25.64 kcal/mol (-318.24 cm^-1), BIRAD +22.43 kcal/mol (N_imag=0, NOONs [1.973, 1.000, 1.000, 0.027]), TS2 +55.88 kcal/mol (ΔG‡_298=49.50, -2261.53 cm^-1; CCSD(T)/CBS ~53.0 kcal/mol, gas-phase expt ~52-57 kcal/mol), AA -26.89 kcal/mol (ΔH°_298=-27.28). Caveat: minimal SZ/STO-6G bare CAS omits dynamic correlation (partial error cancellation vs. expt; DZ/DZP OO-PT2 and OO-MC-PDFT shift EO→TS1 substantially). All 5 stationary decks are in examples/.",
        "docs_path": "docs/user/eo_to_aa.md",
    },
    {
        "id": "h2o_orbital_optimized_correlation",
        "rung": "4",
        "title": "H2O Orbital-Optimized Dynamic Correlation (OO-MC-PDFT / OO-PT2)",
        "default_deck": "H2O_localized_vb.yaml",
        "reference_deck": "examples/H2O_localized_vb.yaml",
        "legacy_deck": "examples/H2O.yaml",
        "dataset": "data/diagnostics/notebook_03_h2o_prestash.json",
        "recommended_endpoint": "/api/v1/vb",
        "basis": "DZ",
        "bond_length_bohr": 1.810,
        "bond_angle_deg": 104.48,
        "molecular_plane": "yz",
        "spin_note": "Closed-shell singlet (net_spin=0, physical_net_spin=0, yz-plane, R=1.810 Bohr, theta=104.48 deg, CAS(4e,4o), explicit DZ/STO-6G vs. ADF-TZP API default): bare MaskedVB E=-75.959079 Ha (-V/T=1.9984, mu=2.166 D vs. expt 1.855 D, NOONs [1.977, 1.975, 0.024, 0.024], +0.402 mHa loc. price). Mutually exclusive C1 alternatives (never summed): OO-MC-PDFT (mc_pdft_functional: ftpbe, mc_pdft_optimize_orbitals: true; strict -76.253350 Ha / 1-hop -76.253345 Ha, mean_act=0.0071) OR OO-PT2 (pt2_method: pair_domain_pt2, pt2_orbital_feedback: true; -76.084186 Ha, ref_rise_guard, 6 iters). Caveat: unpolarized DZ/STO-6G sits above exact -76.438 Ha. Enable OO options directly in the YAML Deck Editor — Console OO remains YAML-configured.",
        "oo_yaml_only": True,
        "docs_path": "docs/user/h2o_orbital_optimized_correlation.md",
    },
)


def _load_console_diabatic_example(
    example_id: str, repo_root: Path
) -> tuple[Dict[str, Any], Dict[str, Any], Any]:
    """Resolve and validate a registered Console diabatic-crossing example."""
    from phatpsy.diabatic_series import extract_diabatic_series

    entry = next((item for item in CONSOLE_DIABATIC_EXAMPLES if item["id"] == example_id), None)
    if entry is None:
        raise APIError(
            status_code=404,
            code="DIABATIC_EXAMPLE_NOT_FOUND",
            message=f"Diabatic example '{example_id}' is not registered.",
            field="id",
        )
    dataset_path = repo_root / entry["dataset"]
    if not dataset_path.is_file():
        raise APIError(
            status_code=404,
            code="DIABATIC_EXAMPLE_NOT_FOUND",
            message=f"Dataset file '{entry['dataset']}' for '{example_id}' not found.",
            field="id",
        )
    try:
        raw_payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        series = extract_diabatic_series(raw_payload)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise APIError(
            status_code=422,
            code="INVALID_DIABATIC_SERIES",
            message=f"Failed to validate diabatic series '{example_id}': {exc}",
            field="id",
        ) from exc
    if series is None:
        raise APIError(
            status_code=422,
            code="INVALID_DIABATIC_SERIES",
            message=f"Dataset '{entry['dataset']}' does not contain a valid diabatic_series block.",
            field="id",
        )
    return entry, raw_payload, series


def _pin_single_thread_env() -> None:
    """Pin BLAS/OMP threads to 1 for deterministic calculations (mirrors CLI)."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")


def _extract_validation_field(errors: list) -> Optional[str]:
    if not errors:
        return None
    loc = errors[0].get("loc", ())
    parts = [str(p) for p in loc if p not in ("body", "query", "path")]
    return ".".join(parts) if parts else (str(loc[-1]) if loc else None)


def create_app(
    *,
    job_store: Optional[JobStore] = None,
    auth_provider: Optional[AuthProvider] = None,
    data_dir: Optional[Union[str, Path]] = None,
) -> FastAPI:
    """Construct the PHATPSY 2.0 FastAPI application."""
    _pin_single_thread_env()

    fastapi_kwargs: Dict[str, Any] = {
        "title": "PHATPSY 2.0 REST API",
        "version": API_VERSION,
        "description": (
            "REST API mirroring the PHATPSY 2.0 CLI over the Python API. "
            "Stage 2 exposes the 9 sync routes, 3 job-management routes, and "
            "4 core asynchronous compute endpoints."
        ),
    }
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        fastapi_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

    app = FastAPI(**fastapi_kwargs)

    store = job_store if job_store is not None else InMemoryJobStore()
    app.state.job_store = store
    app.state.job_manager = JobManager(store, data_dir=data_dir)
    app.state.auth_provider = (
        auth_provider if auth_provider is not None else LocalAllowAllAuthProvider()
    )

    @app.exception_handler(APIError)
    async def _handle_api_error(request: Request, exc: APIError):
        return error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            field=exc.field,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(request: Request, exc: RequestValidationError):
        errs = exc.errors()
        field = _extract_validation_field(errs)
        msg = errs[0].get("msg", "Request validation failed.") if errs else "Request validation failed."
        return error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message=f"Validation error{f' on {field}' if field else ''}: {msg}",
            field=field,
        )

    @app.exception_handler(ValidationError)
    async def _handle_pydantic_validation(request: Request, exc: ValidationError):
        errs = exc.errors()
        field = _extract_validation_field(errs)
        msg = errs[0].get("msg", "Validation failed.") if errs else "Validation failed."
        return error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message=f"Validation error{f' on {field}' if field else ''}: {msg}",
            field=field,
        )

    app.include_router(v1_router)
    app.include_router(v1_stage2_router)
    app.include_router(v1_stage3_router)

    # Stage 4: Phase 1 Test Console (page + static assets; excluded from OpenAPI schema)
    repo_root = Path(__file__).resolve().parents[2]
    docs_assets_dir = repo_root / "docs" / "assets"
    if docs_assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(docs_assets_dir)), name="console-assets")
        favicon_path = docs_assets_dir / "favicon.ico"
        if favicon_path.is_file():

            @app.get("/favicon.ico", include_in_schema=False)
            async def _serve_favicon():
                return FileResponse(str(favicon_path), media_type="image/x-icon")

    console_dir = Path(__file__).resolve().parent / "console"
    if console_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(console_dir)), name="console-static")

        @app.get("/", include_in_schema=False)
        async def _serve_console_index():
            return FileResponse(str(console_dir / "index.html"), media_type="text/html")

        @app.get("/console/tutorial-examples", include_in_schema=False)
        async def _list_or_get_console_tutorial_examples(
            id: Optional[str] = Query(
                default=None, description="Optional registered tutorial example ID."
            ),
            principal: Principal = Depends(require_principal),
        ):
            if id is not None:
                entry = next(
                    (item for item in CONSOLE_TUTORIAL_EXAMPLES if item["id"] == id), None
                )
                if entry is None:
                    raise APIError(
                        status_code=404,
                        code="TUTORIAL_EXAMPLE_NOT_FOUND",
                        message=f"Tutorial example '{id}' is not registered.",
                        field="id",
                    )
                if not (repo_root / entry["reference_deck"]).is_file():
                    raise APIError(
                        status_code=404,
                        code="TUTORIAL_EXAMPLE_NOT_FOUND",
                        message=f"Reference deck '{entry['reference_deck']}' not found.",
                        field="id",
                    )
                return dict(entry)

            items = [
                dict(item)
                for item in CONSOLE_TUTORIAL_EXAMPLES
                if (repo_root / item["reference_deck"]).is_file()
            ]
            return {"count": len(items), "examples": items}

        @app.get("/console/presets", include_in_schema=False)
        async def _list_console_presets(
            principal: Principal = Depends(require_principal),
        ):
            from phatpsy.presets import PRESETS_VERSION, list_presets

            presets = [p.to_metadata_dict() for p in list_presets()]
            return {
                "version": PRESETS_VERSION,
                "count": len(presets),
                "presets": presets,
            }

        @app.post("/console/apply-preset", include_in_schema=False)
        async def _apply_console_preset(
            request: Request,
            principal: Principal = Depends(require_principal),
        ):
            from phatpsy.presets import apply_preset
            from phatpsy.schema import CalculationDeck

            try:
                body = await request.json()
            except Exception as exc:
                raise APIError(
                    status_code=400,
                    code="INVALID_JSON",
                    message=f"Invalid JSON payload: {exc}",
                )
            if not isinstance(body, dict):
                raise APIError(
                    status_code=400,
                    code="INVALID_PAYLOAD",
                    message="Request body must be a JSON object with 'yaml' and 'preset'.",
                )
            raw_yaml = body.get("yaml")
            preset_name = body.get("preset")
            basis_override = body.get("basis")
            extra_overrides = body.get("extra_overrides")
            if not isinstance(raw_yaml, str) or not raw_yaml.strip():
                raise APIError(
                    status_code=400,
                    code="INVALID_YAML",
                    message="Field 'yaml' must be a non-empty YAML CalculationDeck string.",
                    field="yaml",
                )
            if not isinstance(preset_name, str) or not preset_name.strip():
                raise APIError(
                    status_code=400,
                    code="INVALID_PRESET",
                    message="Field 'preset' must be a non-empty preset name.",
                    field="preset",
                )
            try:
                deck = CalculationDeck.from_yaml(raw_yaml)
            except Exception as exc:
                raise APIError(
                    status_code=400,
                    code="INVALID_YAML",
                    message=f"Failed to parse CalculationDeck YAML: {exc}",
                    field="yaml",
                )
            try:
                result = apply_preset(
                    deck,
                    preset_name,
                    basis=basis_override,
                    extra_overrides=extra_overrides if isinstance(extra_overrides, dict) else None,
                )
            except KeyError as exc:
                raise APIError(
                    status_code=404,
                    code="UNKNOWN_PRESET",
                    message=str(exc),
                    field="preset",
                )
            except ValueError as exc:
                raise APIError(
                    status_code=400,
                    code="INVALID_PRESET_COMBINATION",
                    message=str(exc),
                    field="preset",
                )
            return result.to_dict()

        @app.get("/console/diabatic-examples", include_in_schema=False)
        async def _list_or_get_console_diabatic_examples(
            id: Optional[str] = Query(
                default=None, description="Optional registered diabatic example ID."
            ),
            principal: Principal = Depends(require_principal),
        ):
            if id is not None:
                entry, raw_payload, series = _load_console_diabatic_example(id, repo_root)
                resp: Dict[str, Any] = {
                    "id": entry["id"],
                    "title": entry["title"],
                    "dataset": entry["dataset"],
                    "default_deck": entry.get("default_deck"),
                    "reference_decks": dict(entry.get("reference_decks", {})),
                    "viewer_url": f"/console/diabatic-viewer?id={entry['id']}",
                    "schema_version": series.schema_version,
                    "num_points": len(series.points),
                    "coordinate_label": series.coordinate_label,
                    "coordinate_units": series.coordinate_units,
                    "energy_units": series.energy_units,
                    "minimum_adiabatic_gap": series.minimum_adiabatic_gap(),
                    "provenance": raw_payload.get("provenance", {}),
                }
                if "diabatic_crossing_bohr" in raw_payload:
                    resp["diabatic_crossing_bohr"] = raw_payload["diabatic_crossing_bohr"]
                if "description" in raw_payload:
                    resp["description"] = raw_payload["description"]
                return resp

            items = [
                {
                    "id": item["id"],
                    "title": item["title"],
                    "dataset": item["dataset"],
                    "default_deck": item.get("default_deck"),
                    "reference_decks": dict(item.get("reference_decks", {})),
                    "viewer_url": f"/console/diabatic-viewer?id={item['id']}",
                }
                for item in CONSOLE_DIABATIC_EXAMPLES
                if (repo_root / item["dataset"]).is_file()
            ]
            return {"count": len(items), "examples": items}

        @app.get("/console/diabatic-viewer", include_in_schema=False)
        async def _render_console_diabatic_viewer(
            id: str = Query(..., description="Registered diabatic example ID."),
            principal: Principal = Depends(require_principal),
        ):
            from phatpsy.visualizer import visualize_diabatic_crossing

            entry, raw_payload, _series = _load_console_diabatic_example(id, repo_root)
            html_str = visualize_diabatic_crossing(
                raw_payload,
                output_path=None,
                open_browser=False,
                title=entry["title"],
            )
            return HTMLResponse(content=html_str)

        @app.post("/console/viewer", include_in_schema=False)
        async def _render_console_structure_viewer(
            request: Request,
            principal: Principal = Depends(require_principal),
        ):
            from phatpsy.api.routes import _parse_deck_from_payload
            from phatpsy.visualizer import visualize_deck

            body = await request.json()
            deck = _parse_deck_from_payload(
                body.get("deck", ""), str(body.get("input_format", "yaml"))
            )
            html_str = visualize_deck(deck, output_path=None, auto_open=False)
            return HTMLResponse(content=html_str)

        @app.get("/console/assembler", include_in_schema=False)
        async def _render_console_assembler(
            root: str = Query(default="C", description="Root atom element symbol."),
            hybridization: str = Query(
                default="sp3", description="Root hybridization (e.g. sp3, sp2, sp, sp3_bent)."
            ),
            principal: Principal = Depends(require_principal),
        ):
            from phatpsy.assembler import HybridAssembler
            from phatpsy.visualizer import visualize_assembler

            try:
                asm = HybridAssembler(root=root, hybridization=hybridization)
                html_str = visualize_assembler(asm, output_path=None, auto_open=False)
            except (ValueError, KeyError, TypeError) as exc:
                raise APIError(
                    status_code=422,
                    code="ASSEMBLE_FAILED",
                    message=str(exc),
                    field="hybridization",
                ) from exc
            return HTMLResponse(content=html_str)

        @app.get("/console/job-viz", include_in_schema=False)
        async def _render_console_job_viz(
            job_id: str = Query(..., description="Completed job ID."),
            kind: str = Query(
                ..., description="Visualization kind: grid, pathway, trajectory, or vibrations."
            ),
            principal: Principal = Depends(require_principal),
        ):
            from types import SimpleNamespace
            from phatpsy.api.routes_stage3 import _resolve_cube_path
            from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
            from phatpsy.visualizer import (
                visualize_grid,
                visualize_pathway,
                visualize_trajectory,
                visualize_vibrations,
            )

            mgr: JobManager = app.state.job_manager
            rec = mgr.store.get(job_id)
            if rec is None:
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
                    message=f"Job '{job_id}' is '{rec.status}', not 'done'.",
                    field="job_id",
                )
            result = mgr.load_result(rec)
            if not isinstance(result, dict):
                raise APIError(
                    status_code=422,
                    code="VISUALIZATION_UNAVAILABLE",
                    message=f"No result payload found for job '{job_id}'.",
                    field="job_id",
                )

            k = kind.strip().lower()
            if k == "grid":
                cube_file = result.get("cube_file")
                if cube_file:
                    cube_path = _resolve_cube_path(mgr, str(cube_file))
                    if cube_path.is_file():
                        from phatpsy.volumetric import VolumetricGrid

                        grid = VolumetricGrid.from_cube(str(cube_path))
                        html_str = visualize_grid(grid, output_path=None, auto_open=False)
                        return HTMLResponse(content=html_str)
                if isinstance(result.get("viewer_html"), str) and result["viewer_html"]:
                    return HTMLResponse(content=result["viewer_html"])
                raise APIError(
                    status_code=422,
                    code="VISUALIZATION_UNAVAILABLE",
                    message=f"Job '{job_id}' has no volumetric cube file or viewer_html.",
                    field="kind",
                )

            if k == "pathway":
                raw_images = result.get("images")
                raw_energies = result.get("energies_hartree")
                if not raw_images or not raw_energies:
                    raise APIError(
                        status_code=422,
                        code="VISUALIZATION_UNAVAILABLE",
                        message=f"Job '{job_id}' does not contain NEB images/energies.",
                        field="kind",
                    )
                base_ctrl = ControlConfig(spin_unrestricted=False)
                images = [
                    CalculationDeck(
                        control=base_ctrl,
                        geometry=[
                            AtomConfig(
                                element=str(a["element"]),
                                xyz=[float(c) for c in a["xyz"]],
                                fixed=bool(a.get("fixed", False)),
                                virtual=bool(a.get("virtual", False)),
                            )
                            for a in img.get("atoms", [])
                        ],
                    )
                    for img in raw_images
                ]
                energies = [float(e) for e in raw_energies]
                ts_idx = next(
                    (i for i, img in enumerate(raw_images) if img.get("is_transition_state")),
                    int(max(range(len(energies)), key=lambda i: energies[i])),
                )
                adapter = SimpleNamespace(
                    images=images,
                    energies=energies,
                    transition_state_index=ts_idx,
                    barrier_forward_kcal=float(
                        result.get(
                            "barrier_forward_kcal", (energies[ts_idx] - energies[0]) * 627.509474
                        )
                    ),
                    reaction_energy_kcal=float(
                        result.get(
                            "reaction_energy_kcal", (energies[-1] - energies[0]) * 627.509474
                        )
                    ),
                )
                return HTMLResponse(
                    content=visualize_pathway(adapter, output_path=None, open_browser=False)
                )

            if k == "trajectory":
                raw_traj = result.get("trajectory")
                if not raw_traj:
                    raise APIError(
                        status_code=422,
                        code="VISUALIZATION_UNAVAILABLE",
                        message=f"Job '{job_id}' does not contain MD trajectory frames.",
                        field="kind",
                    )
                if rec.deck_yaml:
                    final_deck = CalculationDeck.from_yaml(rec.deck_yaml)
                else:
                    final_deck = CalculationDeck(
                        control=ControlConfig(spin_unrestricted=False),
                        geometry=[
                            AtomConfig(
                                element=str(a["element"]),
                                xyz=[float(c) for c in a.get("xyz", [0.0, 0.0, 0.0])],
                            )
                            for a in result.get("atoms", [])
                        ],
                    )
                steps = [
                    SimpleNamespace(
                        step=int(s["step"]),
                        time_fs=float(s["time_fs"]),
                        potential_energy=float(s["potential_energy"]),
                        kinetic_energy=float(s["kinetic_energy"]),
                        total_energy=float(s["total_energy"]),
                        temperature=float(s["temperature"]),
                        virial_ratio=float(s["virial_ratio"]),
                        coordinates=s["coordinates_bohr"],
                    )
                    for s in raw_traj
                ]
                adapter = SimpleNamespace(
                    trajectory=steps,
                    final_deck=final_deck,
                    ensemble=str(result.get("ensemble", "nve")),
                    time_step_fs=float(result.get("time_step_fs", 0.5)),
                    total_time_fs=float(result.get("total_time_fs", 0.0)),
                    average_temperature=float(result.get("average_temperature_k", 0.0)),
                    energy_drift=float(result.get("energy_drift_hartree", 0.0)),
                )
                return HTMLResponse(
                    content=visualize_trajectory(adapter, output_path=None, open_browser=False)
                )

            if k == "vibrations":
                if not result.get("modes") or not result.get("atoms"):
                    raise APIError(
                        status_code=422,
                        code="VISUALIZATION_UNAVAILABLE",
                        message=f"Job '{job_id}' does not contain vibrational modes/atoms.",
                        field="kind",
                    )
                return HTMLResponse(
                    content=visualize_vibrations(result, output_path=None, open_browser=False)
                )

            raise APIError(
                status_code=422,
                code="INVALID_VIZ_KIND",
                message=f"Unsupported visualization kind '{kind}'. Expected grid, pathway, trajectory, or vibrations.",
                field="kind",
            )

    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    data_dir: Optional[Union[str, Path]] = None,
) -> int:
    """Launch uvicorn serving the PHATPSY 2.0 REST API with SQLite job persistence."""
    _pin_single_thread_env()
    import uvicorn

    resolved_dir = Path(data_dir).expanduser() if data_dir is not None else DEFAULT_DATA_DIR
    store = SQLiteJobStore(resolved_dir / "jobs.db")
    app = create_app(job_store=store, data_dir=resolved_dir)
    try:
        uvicorn.run(app, host=host, port=port)
    finally:
        store.close()
    return 0
