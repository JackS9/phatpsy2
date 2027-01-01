"""Headless worker entry point for ``phatpsy worker --job-id <id>``.

Executes a single persisted ``JobRecord`` from ``JobStore`` (SQLite or
Firestore), persists its result JSON (and optional cube artifacts) into
``ArtifactStore`` (local or GCS), and handles ``SIGTERM`` for real
cancellation in both local subprocesses and Cloud Run Jobs (ROADMAP:246).
"""

from __future__ import annotations

import inspect
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

from phatpsy.api.artifacts import ArtifactStore, build_artifact_store
from phatpsy.api.config import APIConfig
from phatpsy.api.responses import (
    build_provenance,
    compute_deck_hash,
    infer_deck_basis,
    infer_deck_method,
)
from phatpsy.api.storage import JobRecord, JobStore, build_job_store
from phatpsy.schema import CalculationDeck


def _pin_single_thread_env() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")


def run_job_record(
    rec: JobRecord,
    *,
    artifact_store: Optional[ArtifactStore] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute a persisted ``JobRecord`` and return its JSON-serializable result payload."""
    from phatpsy.api.routes_stage2 import (
        OptRequest,
        ScanRequest,
        VBRequest,
        _parse_bond_or_angle,
        _parse_range_str,
        _serialize_via_save_json,
        _serialize_via_save_results,
    )

    req = rec.request_json if isinstance(rec.request_json, dict) else {}
    deck = CalculationDeck.from_yaml(rec.deck_yaml)
    deck_hash = rec.deck_hash or compute_deck_hash(deck)
    basis = infer_deck_basis(deck)
    endpoint = rec.endpoint

    if endpoint == "/api/v1/calculations":
        from phatpsy.driver import PhatpsyDriver

        driver = PhatpsyDriver(quiet=True)
        res = driver.run_deck(deck, quiet=True)
        data = _serialize_via_save_results(res)
        data["provenance"] = build_provenance(
            method="phatpsy_scf (legacy)",
            basis=basis,
            deck_hash=deck_hash,
            include_peak_rss=True,
        )
        return data

    if endpoint == "/api/v1/vb":
        from phatpsy.vb_driver import run_localized_vb

        body = VBRequest.model_validate(
            {**req, "deck": rec.deck_yaml, "input_format": "yaml"}
        )
        raw_env_fci = os.environ.get("PHATPSY_FCI_THREADS", "").strip()
        if raw_env_fci and body.fci_n_threads is None and int(getattr(deck.control, "fci_n_threads", 1) or 1) <= 1:
            try:
                env_fci_threads = int(raw_env_fci)
            except ValueError:
                env_fci_threads = 0
            if env_fci_threads >= 1:
                deck.control.fci_n_threads = env_fci_threads
        vb_kwargs: Dict[str, Any] = {
            "quiet": True,
            "compare_regimes": body.compare_regimes,
        }
        if progress_callback is not None:
            vb_kwargs["progress_callback"] = progress_callback
        state = run_localized_vb(deck, **vb_kwargs)
        data = _serialize_via_save_results(state)
        if body.cube:
            import tempfile
            from phatpsy.volumetric import compute_grid

            grid = compute_grid(state, grid_type="density")
            with tempfile.NamedTemporaryFile("w+", suffix=".cube", encoding="utf-8", delete=True) as tf:
                grid.to_cube(tf.name)
                tf.seek(0)
                cube_text = tf.read()
            if artifact_store is not None:
                cube_ref = artifact_store.put_text(
                    f"results/{rec.job_id}.cube",
                    cube_text,
                    content_type="text/plain; charset=utf-8",
                )
                data["cube_file"] = cube_ref
        data["provenance"] = build_provenance(
            method=str(state.get("method", deck.control.method)),
            basis=basis or body.basis,
            deck_hash=deck_hash,
            eri_storage=getattr(deck.control, "eri_storage", None),
            include_peak_rss=True,
        )
        return data

    if endpoint == "/api/v1/opt":
        from phatpsy.optimize import optimize_geometry

        body = OptRequest.model_validate(
            {**req, "deck": rec.deck_yaml, "input_format": "yaml"}
        )
        opt_kwargs: Dict[str, Any] = {
            "max_steps": body.max_steps,
            "grad_tol": body.grad_tol,
            "energy_tol": body.energy_tol,
            "warm_restart": body.warm_restart,
        }
        if body.step_limit is not None:
            opt_kwargs["step_limit"] = float(body.step_limit)
        if progress_callback is not None:
            opt_kwargs["progress_callback"] = progress_callback
        opt = optimize_geometry(deck, **opt_kwargs)
        data = _serialize_via_save_json(opt)
        data.setdefault("total_energy", float(opt.final_energy))
        data["optimized_deck"] = opt.optimized_deck.to_dict()
        data["provenance"] = build_provenance(
            method=infer_deck_method(deck),
            basis=basis,
            deck_hash=deck_hash,
            include_peak_rss=True,
        )
        return data

    if endpoint == "/api/v1/scan":
        from phatpsy.pes import scan_1d, scan_2d

        body = ScanRequest.model_validate(
            {**req, "deck": rec.deck_yaml, "input_format": "yaml"}
        )
        if body.bond:
            coord1: Any = _parse_bond_or_angle(body.bond, "bond", "bond")
        elif body.angle:
            coord1 = _parse_bond_or_angle(body.angle, "angle", "angle")
        else:
            coord1 = tuple(body.coord) if isinstance(body.coord, list) else body.coord
        values1 = (
            [float(v) for v in body.values]
            if body.values is not None
            else _parse_range_str(str(body.range), "range")
        )
        if body.bond2 or body.coord2 is not None:
            coord2: Any = (
                _parse_bond_or_angle(body.bond2, "bond", "bond2")
                if body.bond2
                else (tuple(body.coord2) if isinstance(body.coord2, list) else body.coord2)
            )
            values2 = (
                [float(v) for v in body.values2]
                if body.values2 is not None
                else _parse_range_str(str(body.range2), "range2")
            )
            res = scan_2d(
                deck, coord1, values1, coord2, values2, warm_restart=body.warm_restart, quiet=True
            )
        else:
            res = scan_1d(deck, coord1, values1, warm_restart=body.warm_restart, quiet=True)
        data = _serialize_via_save_json(res)
        data.setdefault("total_energy", float(res.min_energy))
        data["provenance"] = build_provenance(
            method=infer_deck_method(deck),
            basis=basis,
            deck_hash=deck_hash,
            include_peak_rss=True,
        )
        return data

    if endpoint == "/api/v1/freq":
        from phatpsy.api.routes_stage3 import FreqRequest
        from phatpsy.driver import PhatpsyDriver
        from phatpsy.vibrations import compute_vibrations

        body = FreqRequest.model_validate(
            {**req, "deck": rec.deck_yaml, "input_format": "yaml"}
        )
        driver = PhatpsyDriver(quiet=True)
        res = compute_vibrations(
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
        data = _serialize_via_save_json(res)
        data["provenance"] = build_provenance(
            method=infer_deck_method(deck),
            basis=basis,
            deck_hash=deck_hash,
            include_peak_rss=True,
        )
        return data

    if endpoint == "/api/v1/dimer":
        from phatpsy.api.routes_stage3 import DimerRequest
        from phatpsy.dimer import dimer_search, refine_saddle_prfo
        from phatpsy.driver import PhatpsyDriver

        body = DimerRequest.model_validate(
            {**req, "deck": rec.deck_yaml, "input_format": "yaml"}
        )
        driver = PhatpsyDriver(quiet=True)
        if body.method == "prfo":
            prfo_kwargs: Dict[str, Any] = {
                "deck": deck,
                "driver": driver,
                "max_cycles": body.max_cycles,
                "force_tol": body.force_tol,
                "step_size": body.step_size,
                "trust_radius": body.trust_radius,
                "hessian_recalc": body.hessian_recalc,
                "hessian_method": body.hessian_method,
                "quiet": True,
            }
            if progress_callback is not None:
                prfo_kwargs["progress_callback"] = progress_callback
            dimer_res = refine_saddle_prfo(**prfo_kwargs)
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
            method=infer_deck_method(deck),
            basis=basis,
            deck_hash=deck_hash,
            include_peak_rss=True,
        )
        return data

    if endpoint == "/api/v1/neb":
        from phatpsy.api.routes import _parse_deck_from_payload
        from phatpsy.api.routes_stage3 import NEBRequest
        from phatpsy.neb import neb_search

        body = NEBRequest.model_validate(req)
        initial_deck = deck
        final_deck = _parse_deck_from_payload(body.final, body.input_format)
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
        prov = build_provenance(
            method=infer_deck_method(initial_deck),
            basis=basis,
            deck_hash=deck_hash,
            include_peak_rss=True,
        )
        prov["initial_deck_hash"] = deck_hash
        prov["final_deck_hash"] = compute_deck_hash(final_deck)
        data["provenance"] = prov
        return data

    raise ValueError(f"Unsupported worker endpoint: {endpoint!r}")


def run_worker(
    job_id: str,
    *,
    store: JobStore,
    artifact_store: ArtifactStore,
    executor: Optional[Any] = None,
) -> int:
    """Execute one persisted job by ``job_id``.

    Returns ``0`` on completion or prior cancellation, ``1`` on job failure,
    ``2`` if ``job_id`` is not found, and ``143`` if terminated by ``SIGTERM``.
    """
    _pin_single_thread_env()

    rec = store.get(job_id)
    if rec is None:
        print(f"ERROR: Job '{job_id}' not found in job store.", file=sys.stderr)
        return 2
    if rec.status == "cancelled":
        return 0

    terminated = False
    prev_sigterm = None
    is_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        nonlocal terminated
        terminated = True
        cur = store.get(job_id)
        if cur is not None and cur.status not in ("done", "failed", "cancelled"):
            store.update(
                job_id,
                status="cancelled",
                progress={"stage": "cancelled"},
                result_path=None,
            )
        raise SystemExit(128 + signum)

    if is_main_thread:
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    def _report_progress(payload: Dict[str, Any]) -> None:
        if terminated:
            return
        try:
            cur_p = store.get(job_id)
            if cur_p is not None and cur_p.status == "cancelled":
                return
            merged: Dict[str, Any] = {}
            if cur_p is not None and isinstance(cur_p.progress, dict):
                merged.update(cur_p.progress)
            merged.update(payload)
            if "stage" in payload and payload["stage"] != "running":
                merged["substage"] = str(payload["stage"])
            merged["stage"] = "running"
            store.update(job_id, progress=merged)
        except Exception:
            # Progress updates are best-effort telemetry and must never abort compute.
            pass

    try:
        cur0 = store.get(job_id)
        init_prog: Dict[str, Any] = {}
        if cur0 is not None and isinstance(cur0.progress, dict):
            init_prog.update(cur0.progress)
        init_prog["stage"] = "running"
        store.update(job_id, status="running", progress=init_prog)
        run_fn = executor if executor is not None else run_job_record
        exec_kwargs: Dict[str, Any] = {"artifact_store": artifact_store}
        try:
            if "progress_callback" in inspect.signature(run_fn).parameters:
                exec_kwargs["progress_callback"] = _report_progress
        except (TypeError, ValueError):
            pass
        result_payload = run_fn(rec, **exec_kwargs)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 143
        return code
    except Exception as exc:
        cur = store.get(job_id)
        if terminated or cur is None or cur.status == "cancelled":
            return 0
        store.update(
            job_id,
            status="failed",
            progress={"stage": "failed"},
            error={"code": type(exc).__name__.upper(), "message": str(exc)},
        )
        return 1
    finally:
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    cur = store.get(job_id)
    if terminated or cur is None or cur.status == "cancelled":
        return 0

    result_uri = artifact_store.put_json(f"results/{job_id}.json", result_payload)
    store.update(
        job_id,
        status="done",
        progress={"stage": "done"},
        result_path=result_uri,
    )
    return 0


def run_worker_from_env(
    job_id: Optional[str] = None,
    *,
    data_dir: Optional[Union[str, Path]] = None,
    config: Optional[APIConfig] = None,
) -> int:
    """Resolve config from environment/flags and execute a single job."""
    resolved_job_id = (job_id or os.environ.get("PHATPSY_JOB_ID", "")).strip()
    if not resolved_job_id:
        print(
            "ERROR: --job-id or PHATPSY_JOB_ID is required for 'phatpsy worker'.",
            file=sys.stderr,
        )
        return 2

    cfg = config if config is not None else APIConfig.from_env()
    store = build_job_store(cfg, data_dir=data_dir)
    artifact_store = build_artifact_store(cfg, data_dir=data_dir)
    try:
        return run_worker(resolved_job_id, store=store, artifact_store=artifact_store)
    finally:
        store.close()
