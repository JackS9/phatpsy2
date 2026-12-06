"""FastAPI application factory and uvicorn server entry point for PHATPSY 2.0."""

from __future__ import annotations

import inspect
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
    """Construct the PHATPSY 2.0 FastAPI application (Stage 2: 16 routes)."""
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
    console_dir = Path(__file__).resolve().parent / "console"
    if console_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(console_dir)), name="console-static")

        @app.get("/", include_in_schema=False)
        async def _serve_console_index():
            return FileResponse(str(console_dir / "index.html"), media_type="text/html")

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
