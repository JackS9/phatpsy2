#!/usr/bin/env python3
"""Run EO -> AA DZP/STO-6G (C2b close-out) on live GCP phatpsy-worker.

Executes three waves against the authenticated PHATPSY Cloud Run API:
  Wave 1 (5 concurrent): DZP/STO-6G MaskedVB CAS(4,4) stationary-point optimizations
      - EO, AA: BFGS (max_steps=40, grad_tol=2e-4, energy_tol=1e-7, step_limit=0.12)
      - BIRAD:  BFGS (max_steps=60, grad_tol=2e-4, energy_tol=1e-7, step_limit=0.12)
      - TS1:    Baker/Bofill P-RFO via /api/v1/dimer (method='prfo', max_cycles=25,
                force_tol=2e-4, step_size=0.004, trust_radius=0.06,
                hessian_recalc=3, hessian_method='central')
      - TS2:    Baker/Bofill P-RFO via /api/v1/dimer (method='prfo', max_cycles=25,
                force_tol=2e-4, step_size=0.005, trust_radius=0.10,
                hessian_recalc=4, hessian_method='forward')
  Wave 2 (5 concurrent): Central harmonic Hessians & RRHO thermochemistry (298.15 K, 1 atm)
      - symmetry_number=2 for EO, 1 for TS1/BIRAD/TS2/AA
  Wave 3 (5 concurrent batches, 25 jobs total, strictly Contract C1 — never summed):
      - oo_cas_dzp, mc_pdft_dzp, oo_mc_pdft_1hop_dzp, pt2_dzp, oo_pt2_dzp

Reads the API key strictly at runtime from Secret Manager (`phatpsy-api-keys`)
and never logs, prints, or persists the key. Writes complete telemetry and
results to `data/diagnostics/eo_to_aa_gcp_dzp_run.json` without modifying
`data/showcase/eo_to_aa_showcase.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        for ca_path in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
            if Path(ca_path).is_file():
                return ssl.create_default_context(cafile=ca_path)
        return ssl.create_default_context()


_SSL_CTX = _build_ssl_context()

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig

API_URL_DEFAULT = "https://phatpsy-api-o3cf5hzumq-uc.a.run.app"
PROJECT_ID_DEFAULT = "phatpsy2-prod"
SECRET_NAME_DEFAULT = "phatpsy-api-keys"
SHOWCASE_PATH = REPO_ROOT / "data" / "showcase" / "eo_to_aa_showcase.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "eo_to_aa_gcp_dzp_run.json"

# Cloud Run Job billing estimate: 4 vCPU / 8 GiB in us-central1 (~$0.000116/s ~= $0.4176/hr)
GCP_USD_PER_SECOND = 0.000116
HARTREE_TO_KCAL = 627.5094740631
RT_298_KCAL = 1.98720425864083e-3 * 298.15
EXPT_EA_TS2_KCAL = 57.2
EXPT_ATCT_DH_298_KCAL = -27.03
EXPT_ATCT_UNCERT_KCAL = 0.10

SP_ORDER: Tuple[str, ...] = ("EO", "TS1", "BIRAD", "TS2", "AA")
ATOM_ORDER: Tuple[Tuple[str, str], ...] = (
    ("C1", "C"),
    ("C2", "C"),
    ("O1", "O"),
    ("H1", "H"),
    ("H2", "H"),
    ("H3", "H"),
    ("H4", "H"),
)
ALL_ATOM_IDS: List[str] = [aid for aid, _ in ATOM_ORDER]

CAS44_VB_SPECS: List[Dict[str, Any]] = [
    {"role": "inactive", "atoms": ["C1"]},
    {"role": "inactive", "atoms": ["C2"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["C1", "H1"]},
    {"role": "inactive", "atoms": ["C1", "H2"]},
    {"role": "inactive", "atoms": ["C2", "H4"]},
    {"role": "inactive", "atoms": ["C1", "C2"]},
    {"role": "inactive", "atoms": ["C2", "O1"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
]

DELOC_CAS44_VB_SPECS: List[Dict[str, Any]] = [
    {"role": "inactive", "atoms": list(ALL_ATOM_IDS)} for _ in range(10)
] + [
    {"role": "active", "atoms": list(ALL_ATOM_IDS)} for _ in range(4)
]


def _log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _fetch_api_key(project_id: str, secret_name: str) -> str:
    raw = subprocess.check_output(
        [
            "gcloud",
            "secrets",
            "versions",
            "access",
            "latest",
            f"--secret={secret_name}",
            f"--project={project_id}",
        ],
        text=True,
    ).strip()
    if ":" in raw:
        raw = raw.split(":", 1)[1].strip()
    if not raw:
        raise RuntimeError("Retrieved empty API key from Secret Manager.")
    return raw


def _http_json(
    method: str,
    url: str,
    api_key: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    headers = {
        "X-API-Key": api_key,
        "Accept": "application/json",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {body[:800]}") from exc


def _parse_iso(ts: Optional[str]) -> Optional[dt.datetime]:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _build_dzp_deck(
    coords_bohr: Sequence[Sequence[float]],
    title: str,
    *,
    vb_specs: Optional[List[Dict[str, Any]]] = None,
    mc_pdft_functional: Optional[str] = None,
    mc_pdft_optimize_orbitals: bool = False,
    mc_pdft_grid_level: int = 4,
    mask_hops: int = 0,
    pt2_method: Optional[str] = None,
    pt2_domain_tier: str = "tier_1",
    pt2_domain_mode: str = "fixed_path",
    pt2_integral_mode: str = "exact",
    pt2_orbital_feedback: bool = False,
    pt2_max_ref_rise_ha: float = 0.05,
    max_cycles: int = 200,
    convergence: float = 1e-6,
) -> CalculationDeck:
    atoms = [
        AtomConfig(id=aid, element=el, xyz=[float(c) for c in xyz], basis="DZP", active=True)
        for (aid, el), xyz in zip(ATOM_ORDER, coords_bohr)
    ]
    ctrl = ControlConfig(
        method="masked_vb",
        default_basis="DZP",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        core_embedding="all_electron",
        spin_unrestricted=False,
        vb_orbital_specs=list(vb_specs if vb_specs is not None else CAS44_VB_SPECS),
        optimize_orbitals=True,
        max_cycles=max_cycles,
        convergence=convergence,
        mask_hops=mask_hops,
        mc_pdft_functional=mc_pdft_functional,
        mc_pdft_optimize_orbitals=mc_pdft_optimize_orbitals,
        mc_pdft_grid_level=mc_pdft_grid_level,
        pt2_method=pt2_method,
        pt2_domain_tier=pt2_domain_tier,
        pt2_domain_mode=pt2_domain_mode,
        pt2_integral_mode=pt2_integral_mode,
        pt2_orbital_feedback=pt2_orbital_feedback,
        pt2_max_ref_rise_ha=pt2_max_ref_rise_ha,
    )
    return CalculationDeck(title=title, geometry=atoms, control=ctrl, net_spin=0)


def _deck_coords(deck_dict: Mapping[str, Any]) -> List[List[float]]:
    by_id = {a["id"]: [float(c) for c in a["xyz"]] for a in deck_dict["geometry"]}
    return [by_id[aid] for aid, _ in ATOM_ORDER]


def _submit_and_wait_batch(
    api_url: str,
    api_key: str,
    specs: List[Tuple[str, str, Dict[str, Any]]],
    *,
    poll_s: float = 20.0,
    attach_job_ids: Optional[Mapping[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Submit (or attach to) a batch of jobs concurrently and poll until all reach terminal state."""
    jobs: Dict[str, Dict[str, Any]] = {}
    attach_map = dict(attach_job_ids or {})
    for label, endpoint, payload in specs:
        t_sub = time.monotonic()
        if label in attach_map:
            job_id = attach_map[label]
            resp = _http_json("GET", f"{api_url}/api/v1/jobs/{job_id}", api_key)
            t_c = _parse_iso(resp.get("created_at"))
            if t_c is not None:
                elapsed_already = max((dt.datetime.now(dt.timezone.utc) - t_c).total_seconds(), 0.0)
                t_sub = time.monotonic() - elapsed_already
            jobs[label] = {
                "label": label,
                "endpoint": endpoint,
                "job_id": job_id,
                "submit_mono": t_sub,
                "submit_utc": resp.get("created_at") or dt.datetime.now(dt.timezone.utc).isoformat(),
                "status": resp.get("status", "queued"),
                "first_running_utc": None,
                "first_running_mono": None,
                "attached": True,
            }
            _log(f"  attached  {label:28s} -> {endpoint} job_id={job_id} (status={resp.get('status')})")
        else:
            resp = _http_json("POST", f"{api_url}{endpoint}", api_key, payload=payload)
            job_id = resp["job_id"]
            jobs[label] = {
                "label": label,
                "endpoint": endpoint,
                "job_id": job_id,
                "submit_mono": t_sub,
                "submit_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "status": resp.get("status", "queued"),
                "first_running_utc": None,
                "first_running_mono": None,
                "attached": False,
            }
            _log(f"  submitted {label:28s} -> {endpoint} job_id={job_id}")

    pending = set(jobs.keys())
    first_poll = True
    while pending:
        if not first_poll:
            time.sleep(poll_s)
        first_poll = False
        for label in sorted(list(pending)):
            entry = jobs[label]
            jid = entry["job_id"]
            st = _http_json("GET", f"{api_url}/api/v1/jobs/{jid}", api_key, timeout=180.0)
            status = st.get("status", "unknown")
            entry["status"] = status
            if status == "running" and entry["first_running_mono"] is None:
                entry["first_running_mono"] = time.monotonic()
                entry["first_running_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                if not entry.get("attached"):
                    entry["queue_cold_start_s"] = round(entry["first_running_mono"] - entry["submit_mono"], 2)
            if status in ("done", "failed", "cancelled"):
                entry["done_mono"] = time.monotonic()
                entry["done_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                entry["client_wall_s"] = round(entry["done_mono"] - entry["submit_mono"], 2)
                entry["created_at"] = st.get("created_at")
                entry["progress"] = st.get("progress")
                entry["error"] = st.get("error")
                if entry["first_running_mono"] is not None:
                    entry["active_wall_s_est"] = round(entry["done_mono"] - entry["first_running_mono"], 2)
                else:
                    entry["active_wall_s_est"] = entry["client_wall_s"]
                entry["cost_usd_est"] = round(entry["client_wall_s"] * GCP_USD_PER_SECOND, 5)
                if status == "done":
                    res = st.get("result")
                    if not isinstance(res, dict):
                        raise RuntimeError(f"Job {jid} ({label}) marked done but inline 'result' is missing!")
                    entry["result"] = res
                    prov = res.get("provenance") or st.get("provenance") or {}
                    wr = prov.get("where_ran") or {}
                    entry["where_ran"] = wr
                    entry["peak_rss_mb"] = wr.get("peak_rss_mb")
                pending.remove(label)
                _log(
                    f"  finished  {label:28s} status={status} "
                    f"client_wall={entry['client_wall_s']:.1f}s "
                    f"cold_start={entry.get('queue_cold_start_s', '?')}s "
                    f"rss={entry.get('peak_rss_mb', '?')}MB "
                    f"est=${entry['cost_usd_est']:.4f}"
                )
    return jobs


def _summarize_job_meta(entry: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        k: v
        for k, v in entry.items()
        if k not in ("result", "submit_mono", "first_running_mono", "done_mono")
    }


def _extract_energy(res: Mapping[str, Any], rung_id: str) -> Optional[float]:
    if rung_id.startswith("oo_mc_pdft") or rung_id.startswith("mc_pdft"):
        mp = res.get("mc_pdft") or {}
        if isinstance(mp, Mapping):
            for k in ("energy_ha", "energy_total", "e_total_ha"):
                if mp.get(k) is not None:
                    return float(mp[k])
        if res.get("mc_pdft_energy") is not None:
            return float(res["mc_pdft_energy"])
    if rung_id.startswith("pt2") or rung_id.startswith("oo_pt2"):
        p2 = res.get("pair_domain_pt2") or res.get("pt2") or {}
        if isinstance(p2, Mapping):
            for k in ("e_tot_ha", "energy_total", "e_total_ha", "total_energy"):
                if p2.get(k) is not None:
                    return float(p2[k])
        if res.get("pt2_energy") is not None:
            return float(res["pt2_energy"])
    for k in ("total_energy", "energy_ha", "final_energy", "saddle_energy"):
        if res.get(k) is not None:
            return float(res[k])
    return None


def _save_progress(output_path: Path, payload: Dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EO->AA DZP/STO-6G C2b close-out on GCP phatpsy-worker.")
    parser.add_argument("--api-url", default=API_URL_DEFAULT)
    parser.add_argument("--project", default=PROJECT_ID_DEFAULT)
    parser.add_argument("--secret", default=SECRET_NAME_DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--poll-s", type=float, default=20.0)
    parser.add_argument("--cost-guard-usd", type=float, default=15.0)
    parser.add_argument(
        "--attach-wave1",
        default="",
        help="Optional comma-separated SP=JOB_ID pairs to attach to already-submitted Wave 1 jobs.",
    )
    args = parser.parse_args()

    attach_w1: Dict[str, str] = {}
    if args.attach_wave1.strip():
        for part in args.attach_wave1.split(","):
            part = part.strip()
            if not part:
                continue
            sp_k, jid_v = part.split("=", 1)
            attach_w1[f"w1_opt_{sp_k.strip()}"] = jid_v.strip()

    api_key = _fetch_api_key(args.project, args.secret)
    showcase = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
    dz_sps = showcase["provenance"]["dz_stationary_points"]
    c2b_rungs = {r["rung_id"]: r["observables"] for r in showcase["rungs"]}

    health = _http_json("GET", f"{args.api_url}/api/v1/health", api_key)
    _log(f"Connected to {args.api_url} (/api/v1/health={health.get('status')}, revision={((health.get('provenance') or {}).get('where_ran') or {}).get('machine_profile', {}).get('cloud_run_revision')})")

    out: Dict[str, Any] = {
        "schema_version": "1.0",
        "study": "EO -> AA DZP/STO-6G full re-optimization, central Hessians, and C1-separated correlated single points (C2b close-out)",
        "api_url": args.api_url,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gcp_usd_per_second_est": GCP_USD_PER_SECOND,
        "combination_contract_c1_enforced": True,
        "healthz": health,
        "waves": {},
        "dzp_stationary_points": {},
        "dzp_frequencies": {},
        "wave3_rungs": {},
        "total_jobs": 0,
        "total_cost_usd_est": 0.0,
        "total_worker_wall_s_est": 0.0,
    }
    _save_progress(args.output, out)

    # ------------------------------------------------------------------
    # Wave 1: 5 concurrent DZP/STO-6G stationary-point optimizations
    # ------------------------------------------------------------------
    _log("=== Wave 1: 5 concurrent DZP/STO-6G stationary-point optimizations ===")
    w1_specs: List[Tuple[str, str, Dict[str, Any]]] = []
    for sp in SP_ORDER:
        dk = _build_dzp_deck(dz_sps[sp]["coords_bohr"], f"EO->AA DZP opt {sp}")
        if sp in ("EO", "AA"):
            w1_specs.append((
                f"w1_opt_{sp}",
                "/api/v1/opt",
                {
                    "deck": dk.to_yaml(),
                    "input_format": "yaml",
                    "max_steps": 40,
                    "grad_tol": 2.0e-4,
                    "energy_tol": 1.0e-7,
                    "step_limit": 0.12,
                    "warm_restart": True,
                },
            ))
        elif sp == "BIRAD":
            w1_specs.append((
                f"w1_opt_{sp}",
                "/api/v1/opt",
                {
                    "deck": dk.to_yaml(),
                    "input_format": "yaml",
                    "max_steps": 60,
                    "grad_tol": 2.0e-4,
                    "energy_tol": 1.0e-7,
                    "step_limit": 0.12,
                    "warm_restart": True,
                },
            ))
        elif sp == "TS1":
            w1_specs.append((
                "w1_opt_TS1",
                "/api/v1/dimer",
                {
                    "deck": dk.to_yaml(),
                    "input_format": "yaml",
                    "method": "prfo",
                    "max_cycles": 25,
                    "force_tol": 2.0e-4,
                    "step_size": 0.004,
                    "trust_radius": 0.06,
                    "hessian_recalc": 3,
                    "hessian_method": "central",
                },
            ))
        elif sp == "TS2":
            w1_specs.append((
                "w1_opt_TS2",
                "/api/v1/dimer",
                {
                    "deck": dk.to_yaml(),
                    "input_format": "yaml",
                    "method": "prfo",
                    "max_cycles": 25,
                    "force_tol": 2.0e-4,
                    "step_size": 0.005,
                    "trust_radius": 0.10,
                    "hessian_recalc": 4,
                    "hessian_method": "forward",
                },
            ))

    w1 = _submit_and_wait_batch(
        args.api_url,
        api_key,
        w1_specs,
        poll_s=args.poll_s,
        attach_job_ids=attach_w1 or None,
    )
    out["waves"]["wave1_opt"] = {k: _summarize_job_meta(v) for k, v in w1.items()}
    dzp_coords: Dict[str, List[List[float]]] = {}
    w1_ok = True
    for sp in SP_ORDER:
        entry = w1[f"w1_opt_{sp}"]
        out["total_jobs"] += 1
        out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + entry.get("cost_usd_est", 0.0), 5)
        out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + entry.get("client_wall_s", 0.0), 2)
        if entry["status"] != "done":
            _log(f"ERROR: Wave 1 {sp} status={entry['status']} error={entry.get('error')}")
            w1_ok = False
            continue
        res = entry["result"]
        deck_key = "saddle_deck" if sp in ("TS1", "TS2") else "optimized_deck"
        coords = _deck_coords(res[deck_key])
        dzp_coords[sp] = coords
        conv = bool(res.get("converged", False))
        energy_ha = float(res.get("saddle_energy", res.get("final_energy", res.get("total_energy", 0.0))))
        traj = res.get("trajectory") or []
        final_gnorm = res.get("final_force_norm")
        if final_gnorm is None and traj:
            final_gnorm = traj[-1].get("grad_norm")
        out["dzp_stationary_points"][sp] = {
            "converged": conv,
            "energy_ha": energy_ha,
            "coords_bohr": coords,
            "num_steps": res.get("num_steps", res.get("num_cycles")),
            "final_force_norm": final_gnorm,
            "final_curvature": res.get("final_curvature"),
            "client_wall_s": entry["client_wall_s"],
            "active_wall_s_est": entry["active_wall_s_est"],
            "queue_cold_start_s": entry.get("queue_cold_start_s"),
            "peak_rss_mb": entry.get("peak_rss_mb"),
            "cost_usd_est": entry["cost_usd_est"],
            "raw_keys": sorted(list(res.keys())),
        }
        if not conv:
            _log(f"WARNING: Wave 1 {sp} did not converge! energy={energy_ha:.8f} Ha")
            w1_ok = False
    _save_progress(args.output, out)

    if not w1_ok:
        out["stopped_reason"] = "wave1_incomplete_or_unconverged"
        out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _save_progress(args.output, out)
        _log("STOPPING after Wave 1: one or more stationary points failed or did not converge.")
        return 2

    # ------------------------------------------------------------------
    # Wave 2: 5 concurrent DZP central harmonic Hessians & RRHO thermochemistry
    # ------------------------------------------------------------------
    _log("=== Wave 2: 5 concurrent DZP/STO-6G central harmonic Hessians ===")
    w2_specs: List[Tuple[str, str, Dict[str, Any]]] = []
    for sp in SP_ORDER:
        dk = _build_dzp_deck(dzp_coords[sp], f"EO->AA DZP freq {sp}")
        w2_specs.append((
            f"w2_freq_{sp}",
            "/api/v1/freq",
            {
                "deck": dk.to_yaml(),
                "input_format": "yaml",
                "method": "central",
                "step": 0.005,
                "temp": 298.15,
                "pressure": 1.0,
                "symmetry_number": 2 if sp == "EO" else 1,
            },
        ))
    w2 = _submit_and_wait_batch(args.api_url, api_key, w2_specs, poll_s=args.poll_s)
    out["waves"]["wave2_freq"] = {k: _summarize_job_meta(v) for k, v in w2.items()}
    w2_ok = True
    expected_nimag = {"EO": 0, "TS1": 1, "BIRAD": 0, "TS2": 1, "AA": 0}
    for sp in SP_ORDER:
        entry = w2[f"w2_freq_{sp}"]
        out["total_jobs"] += 1
        out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + entry.get("cost_usd_est", 0.0), 5)
        out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + entry.get("client_wall_s", 0.0), 2)
        if entry["status"] != "done":
            _log(f"ERROR: Wave 2 {sp} status={entry['status']} error={entry.get('error')}")
            w2_ok = False
            continue
        res = entry["result"]
        n_imag = int(res.get("num_imaginary", -1))
        modes = res.get("modes") or []
        vib_modes = [m for m in modes if not m.get("is_tr_mode", False)]
        freqs_cm = [m.get("frequency_cm") for m in vib_modes]
        imag_modes = [m for m in vib_modes if m.get("is_imaginary", False)]
        out["dzp_frequencies"][sp] = {
            "num_imaginary": n_imag,
            "expected_num_imaginary": expected_nimag[sp],
            "matches_character": n_imag == expected_nimag[sp],
            "frequencies_cm": freqs_cm,
            "imaginary_modes": imag_modes,
            "thermochemistry": res.get("thermochemistry"),
            "client_wall_s": entry["client_wall_s"],
            "cost_usd_est": entry["cost_usd_est"],
        }
        if n_imag != expected_nimag[sp]:
            _log(f"WARNING: Wave 2 {sp} n_imag={n_imag} != expected {expected_nimag[sp]}!")
            w2_ok = False
    _save_progress(args.output, out)

    if not w2_ok:
        out["stopped_reason"] = "wave2_hessian_character_mismatch"
        out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _save_progress(args.output, out)
        _log("STOPPING after Wave 2: Hessian check failed.")
        return 3

    if out["total_cost_usd_est"] > args.cost_guard_usd:
        out["stopped_reason"] = "cost_guard_exceeded_before_wave3"
        out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _save_progress(args.output, out)
        _log(f"STOPPING before Wave 3: est cost ${out['total_cost_usd_est']:.2f} > guard ${args.cost_guard_usd:.2f}")
        return 4

    # ------------------------------------------------------------------
    # Wave 3: C1-separated correlated DZP single points (5 concurrent per rung)
    # ------------------------------------------------------------------
    rung_defs: List[Tuple[str, Dict[str, Any]]] = [
        ("oo_cas_dzp", {"vb_specs": DELOC_CAS44_VB_SPECS}),
        ("mc_pdft_dzp", {"mc_pdft_functional": "ftpbe", "mc_pdft_grid_level": 4, "mc_pdft_optimize_orbitals": False}),
        ("oo_mc_pdft_1hop_dzp", {"mc_pdft_functional": "ftpbe", "mc_pdft_grid_level": 4, "mc_pdft_optimize_orbitals": True, "mask_hops": 1}),
        ("pt2_dzp", {"pt2_method": "pair_domain_pt2", "pt2_domain_tier": "tier_1", "pt2_domain_mode": "fixed_path", "pt2_integral_mode": "exact", "pt2_orbital_feedback": False}),
        ("oo_pt2_dzp", {"pt2_method": "pair_domain_pt2", "pt2_domain_tier": "tier_1", "pt2_domain_mode": "fixed_path", "pt2_integral_mode": "exact", "pt2_orbital_feedback": True, "mask_hops": 0, "pt2_max_ref_rise_ha": 0.05}),
    ]

    # Compute DZP RRHO corrections from Wave 2
    def _th_val(sp: str, keys: Sequence[str]) -> Optional[float]:
        th = (out["dzp_frequencies"][sp].get("thermochemistry") or {})
        for k in keys:
            if th.get(k) is not None:
                return float(th[k])
        return None

    zpe = {sp: _th_val(sp, ("zero_point_energy_kcal", "zpe_kcal_mol")) for sp in SP_ORDER}
    h_corr = {sp: _th_val(sp, ("thermal_enthalpy_kcal", "enthalpy_correction_kcal", "thermal_enthalpy_kcal_mol", "h_corr_kcal_mol")) for sp in SP_ORDER}
    out["dzp_rrho_kcal_mol"] = {"zpe": zpe, "h_corr_298": h_corr}

    for rung_id, kwargs in rung_defs:
        if out["total_cost_usd_est"] > args.cost_guard_usd:
            _log(f"STOPPING before {rung_id}: est cost ${out['total_cost_usd_est']:.2f} > guard ${args.cost_guard_usd:.2f}")
            out["stopped_reason"] = f"cost_guard_exceeded_before_{rung_id}"
            break
        _log(f"=== Wave 3 ({rung_id}): 5 concurrent DZP/STO-6G single points ===")
        specs: List[Tuple[str, str, Dict[str, Any]]] = []
        for sp in SP_ORDER:
            dk = _build_dzp_deck(dzp_coords[sp], f"EO->AA {rung_id} {sp}", **kwargs)
            specs.append((
                f"w3_{rung_id}_{sp}",
                "/api/v1/vb",
                {
                    "deck": dk.to_yaml(),
                    "input_format": "yaml",
                },
            ))
        batch = _submit_and_wait_batch(args.api_url, api_key, specs, poll_s=args.poll_s)
        out["waves"][f"wave3_{rung_id}"] = {k: _summarize_job_meta(v) for k, v in batch.items()}
        energies: Dict[str, float] = {}
        stop_reasons: Dict[str, Any] = {}
        tail_weights: Dict[str, Any] = {}
        for sp in SP_ORDER:
            entry = batch[f"w3_{rung_id}_{sp}"]
            out["total_jobs"] += 1
            out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + entry.get("cost_usd_est", 0.0), 5)
            out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + entry.get("client_wall_s", 0.0), 2)
            if entry["status"] != "done":
                _log(f"ERROR: {rung_id} {sp} failed: {entry.get('error')}")
                continue
            res = entry["result"]
            e_val = _extract_energy(res, rung_id)
            if e_val is not None:
                energies[sp] = e_val
            if rung_id.startswith("oo_mc_pdft"):
                mp = res.get("mc_pdft") or {}
                stop_reasons[sp] = mp.get("stop_reason") or (mp.get("safeguards") or {}).get("stop_reason") or res.get("stop_reason")
            elif rung_id.startswith("oo_pt2"):
                p2 = res.get("pt2") or {}
                stop_reasons[sp] = p2.get("stop_reason") or res.get("stop_reason")
            else:
                stop_reasons[sp] = res.get("stop_reason") or ("converged" if res.get("converged", True) else "unknown")
            if res.get("tail_weights"):
                tail_weights[sp] = res["tail_weights"]

        rung_summary: Dict[str, Any] = {
            "energies_ha": energies,
            "stop_reasons": stop_reasons,
            "tail_weights": tail_weights,
        }
        if all(sp in energies for sp in SP_ORDER):
            barriers = {
                "eo_to_ts1": round((energies["TS1"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
                "eo_to_birad": round((energies["BIRAD"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
                "eo_to_ts2": round((energies["TS2"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
                "birad_to_ts2": round((energies["TS2"] - energies["BIRAD"]) * HARTREE_TO_KCAL, 3),
                "eo_to_aa": round((energies["AA"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
            }
            rung_summary["barriers_electronic_kcal_mol"] = barriers
            rung_summary["birad_below_ts1"] = bool(energies["BIRAD"] < energies["TS1"])
            if all(zpe[s] is not None and h_corr[s] is not None for s in ("EO", "TS2", "AA")):
                dzpe_ts2 = float(zpe["TS2"]) - float(zpe["EO"])
                dh_corr_ts2 = float(h_corr["TS2"]) - float(h_corr["EO"])
                dh_298_ts2 = barriers["eo_to_ts2"] + dh_corr_ts2
                ea_298_ts2 = dh_298_ts2 + RT_298_KCAL
                dzpe_aa = float(zpe["AA"]) - float(zpe["EO"])
                dh_corr_aa = float(h_corr["AA"]) - float(h_corr["EO"])
                dh_298_aa = barriers["eo_to_aa"] + dh_corr_aa
                rung_summary["rate_determining_eo_to_ts2_vs_experiment"] = {
                    "delta_e_elec_kcal_mol": barriers["eo_to_ts2"],
                    "delta_zpe_kcal_mol": round(dzpe_ts2, 3),
                    "delta_h_corr_298_kcal_mol": round(dh_corr_ts2, 3),
                    "delta_h_298_kcal_mol": round(dh_298_ts2, 3),
                    "ea_rrho_298_kcal_mol": round(ea_298_ts2, 3),
                    "expt_ea_fwd_kcal_mol": EXPT_EA_TS2_KCAL,
                    "error_vs_expt_kcal_mol": round(ea_298_ts2 - EXPT_EA_TS2_KCAL, 3),
                }
                rung_summary["reaction_enthalpy_eo_to_aa_vs_experiment"] = {
                    "delta_e_elec_kcal_mol": barriers["eo_to_aa"],
                    "delta_zpe_kcal_mol": round(dzpe_aa, 3),
                    "delta_h_corr_298_kcal_mol": round(dh_corr_aa, 3),
                    "delta_h_298_kcal_mol": round(dh_298_aa, 3),
                    "expt_atct_delta_h_298_kcal_mol": EXPT_ATCT_DH_298_KCAL,
                    "expt_atct_uncertainty_kcal_mol": EXPT_ATCT_UNCERT_KCAL,
                    "error_vs_expt_kcal_mol": round(dh_298_aa - EXPT_ATCT_DH_298_KCAL, 3),
                }
            # Delta vs C2b frozen-DZ-geometry showcase
            if rung_id in c2b_rungs:
                c2b_b = c2b_rungs[rung_id].get("barriers_electronic_kcal_mol") or {}
                rung_summary["delta_vs_c2b_frozen_dz_kcal_mol"] = {
                    k: round(barriers[k] - float(c2b_b[k]), 3)
                    for k in barriers
                    if k in c2b_b
                }
        out["wave3_rungs"][rung_id] = rung_summary
        _save_progress(args.output, out)

    out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _save_progress(args.output, out)
    _log(
        f"=== COMPLETE: {out['total_jobs']} jobs, "
        f"total_worker_wall={out['total_worker_wall_s_est']:.1f}s, "
        f"est_cost=${out['total_cost_usd_est']:.4f} -> {args.output} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
