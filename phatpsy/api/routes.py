"""Stage 1 synchronous REST API routes (exactly 9 routes under /api/v1)."""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from phatpsy.api.auth import Principal, require_principal
from phatpsy.api.responses import (
    API_VERSION,
    ENGINE_VERSION,
    APIError,
    build_provenance,
    compute_deck_hash,
    format_response,
    get_build_commit,
    infer_deck_basis,
    infer_deck_method,
)
from phatpsy.schema import CalculationDeck

router = APIRouter(prefix="/api/v1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLES_DIR = _REPO_ROOT / "examples"


# ---------------------------------------------------------------------------
# Request models (mirroring CLI flags; YAML/JSON decks validated via schema)
# ---------------------------------------------------------------------------


class ConvertRequest(BaseModel):
    deck: Union[Dict[str, Any], str] = Field(
        ..., description="CalculationDeck as a dict, YAML string, JSON string, or legacy .stdin text."
    )
    input_format: str = Field(
        default="yaml",
        description="Input representation when `deck` is a string: yaml, json, or stdin.",
    )
    target_format: str = Field(
        default="yaml",
        description="Target format: yaml, json, stdin, mol2, cml, xyz, cif, poscar, vasp, gro, mol.",
    )


class BuildRequest(BaseModel):
    xyz: Optional[str] = Field(default=None, description="XYZ file text.")
    geometry: Optional[List[List[Any]]] = Field(
        default=None, description="Inline geometry list: [[element, [x, y, z]], ...]."
    )
    basis: str = Field(default="DZP", description="STO basis set (e.g. DZP, DZ, SZ, ADF-TZP).")
    title: Optional[str] = Field(default=None, description="Calculation title.")
    units: str = Field(default="angstrom", description="Coordinate units: angstrom or bohr.")
    spins: Optional[Union[str, List[str]]] = Field(
        default=None, description="Per-atom spins (list or comma-separated string)."
    )
    net_spin: Optional[int] = Field(default=None, description="Total net spin (2S).")
    localized_vb: bool = Field(
        default=False, description="Build a closed-shell Localized VB deck."
    )


class SupercellRequest(BaseModel):
    element: str = Field(default="Ni", description="Metal/crystal element symbol.")
    crystal: str = Field(default="fcc", description="Crystal structure (fcc, bcc, hcp, sc).")
    lattice_constant: Optional[float] = Field(
        default=None, description="Lattice constant in Bohr (defaults to library value)."
    )
    bulk: bool = Field(default=False, description="Build a 3D bulk supercell instead of a slab.")
    miller: str = Field(default="1,0,0", description="Miller index for slab (e.g. '1,0,0' or '111').")
    layers: int = Field(default=3, ge=1, description="Number of slab layers.")
    vacuum: float = Field(default=15.0, ge=0.0, description="Vacuum gap in Bohr.")
    repeat: Optional[str] = Field(
        default=None, description="Supercell repeat (e.g. '2,2' for slab or '2,2,2' for bulk)."
    )
    fixed_layers: int = Field(default=1, ge=0, description="Number of bottom fixed layers.")
    virtual_perimeter: bool = Field(default=False, description="Add virtual perimeter atoms.")
    auto_spin: bool = Field(default=False, description="Assign alternating spins on bulk supercell.")
    adsorbate: Optional[str] = Field(default=None, description="Optional adsorbate (e.g. 'CO', 'NO').")
    site: str = Field(default="top", description="Adsorption site (top, bridge, hollow).")
    height: float = Field(default=3.5, gt=0.0, description="Adsorbate height above surface in Bohr.")
    tilt: float = Field(default=0.0, description="Adsorbate tilt angle in degrees.")
    basis: str = Field(default="DZP", description="STO basis set for deck export.")
    output_format: str = Field(
        default="yaml", description="Export format: yaml, json, stdin, poscar, cif, xyz."
    )


class AssembleRequest(BaseModel):
    root: str = Field(default="C", description="Root atom element symbol.")
    hybridization: str = Field(
        default="sp3", description="Root hybridization (sp3, sp2, sp, sp3_bent, delta, etc.)."
    )
    cap: Optional[str] = Field(default="H", description="Terminal capping element (None to leave uncapped).")
    localized_vb: bool = Field(
        default=False, description="Export closed-shell Localized VB deck via to_localized_vb_deck()."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_deck_from_payload(raw_deck: Union[Dict[str, Any], str], input_format: str) -> CalculationDeck:
    """Validate and construct a ``CalculationDeck`` with field-named 422 errors."""
    try:
        if isinstance(raw_deck, dict):
            return CalculationDeck.from_dict(raw_deck)
        fmt = input_format.strip().lower()
        if fmt in ("yaml", "yml"):
            parsed = yaml.safe_load(raw_deck)
            if not isinstance(parsed, dict):
                raise APIError(
                    status_code=422,
                    code="INVALID_DECK",
                    message="YAML deck payload must deserialize to a mapping.",
                    field="deck",
                )
            return CalculationDeck.from_dict(parsed)
        if fmt == "json":
            return CalculationDeck.from_json(raw_deck)
        if fmt == "stdin":
            return CalculationDeck.from_stdin(raw_deck)
        raise APIError(
            status_code=422,
            code="INVALID_INPUT_FORMAT",
            message=f"Unsupported input_format '{input_format}'. Expected yaml, json, or stdin.",
            field="input_format",
        )
    except APIError:
        raise
    except (KeyError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        msg = str(exc)
        field = "deck"
        for candidate in ("geometry", "element", "xyz", "control", "basis", "spin", "valence_config"):
            if candidate in msg.lower():
                field = f"deck.{candidate}"
                break
        raise APIError(
            status_code=422,
            code="INVALID_DECK",
            message=f"Invalid calculation deck: {msg}",
            field=field,
        ) from exc


def _check_fortran_core() -> bool:
    try:
        import _phatpsy_core  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. GET /api/v1/health
# ---------------------------------------------------------------------------


@router.get("/health", summary="Server health and Fortran core readiness")
def get_health(
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    core_ok = _check_fortran_core()
    payload = {
        "status": "ok" if core_ok else "degraded",
        "fortran_core_available": core_ok,
        "threads": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "unset"),
        },
        "auth_scheme": principal.auth_scheme,
        "provenance": build_provenance(),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 API Health")


# ---------------------------------------------------------------------------
# 2. GET /api/v1/version
# ---------------------------------------------------------------------------


@router.get("/version", summary="API version, engine version, and build commit")
def get_version(
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    commit = get_build_commit()
    payload = {
        "api_version": API_VERSION,
        "engine_version": ENGINE_VERSION,
        "build_commit": commit,
        "python_version": sys.version.split()[0],
        "provenance": build_provenance(),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 API Version")


# ---------------------------------------------------------------------------
# 3. GET /api/v1/elements
# ---------------------------------------------------------------------------


@router.get("/elements", summary="List available elements and basis sets")
def get_elements(
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    from phatpsy.basis import list_available_elements

    elems = list_available_elements()
    payload = {
        "count": len(elems),
        "elements": elems,
        "provenance": build_provenance(),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 Element Library")


# ---------------------------------------------------------------------------
# 4. GET /api/v1/elements/{symbol}
# ---------------------------------------------------------------------------


@router.get("/elements/{symbol}", summary="Inspect STO basis functions for an element")
def get_element_detail(
    symbol: str,
    request: Request,
    basis: Optional[str] = Query(default=None, description="Basis set name (e.g. DZP, DZ, SZ)"),
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    from phatpsy.basis import get_element_basis

    sym = symbol.strip().capitalize()
    try:
        ed = get_element_basis(sym, basis_name=basis) if basis else get_element_basis(sym)
    except KeyError as exc:
        raise APIError(
            status_code=404,
            code="ELEMENT_NOT_FOUND",
            message=str(exc),
            field="symbol",
        ) from exc

    payload = {
        "symbol": ed.symbol,
        "atomic_number": ed.atomic_number,
        "basis_name": ed.basis_name,
        "description": ed.description,
        "nsto": ed.nsto,
        "msto": ed.msto,
        "functions": [
            {"n": f.n, "l": f.l, "zeta": float(f.zeta)} for f in ed.functions
        ],
        "default_orbitals": [
            {
                "eigval": list(orb.eigval) if orb.eigval else None,
                "occno": list(orb.occno) if orb.occno else None,
            }
            for orb in (ed.default_orbitals or [])
        ],
        "provenance": build_provenance(basis=ed.basis_name),
    }
    return format_response(
        payload, request, format_param=format, title=f"PHATPSY 2.0 Basis: {ed.symbol} ({ed.basis_name})"
    )


# ---------------------------------------------------------------------------
# 5. GET /api/v1/examples
# ---------------------------------------------------------------------------


@router.get("/examples", summary="List top-level bundled example YAML decks (never backup_yaml)")
def get_examples(
    request: Request,
    name: Optional[str] = Query(
        default=None, description="Optional example filename (e.g. 'n2.yaml') to include its full deck."
    ),
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    # Top-level examples/*.yaml ONLY — never recurse into examples/backup_yaml/
    yaml_files = sorted(
        p for p in _EXAMPLES_DIR.glob("*.yaml") if p.is_file()
    )

    if name is not None:
        clean_name = Path(name).name
        if clean_name != name or not clean_name.endswith(".yaml"):
            raise APIError(
                status_code=404,
                code="EXAMPLE_NOT_FOUND",
                message=f"Example deck '{name}' not found in top-level examples/.",
                field="name",
            )
        target = _EXAMPLES_DIR / clean_name
        if not target.is_file():
            raise APIError(
                status_code=404,
                code="EXAMPLE_NOT_FOUND",
                message=f"Example deck '{clean_name}' not found in top-level examples/.",
                field="name",
            )
        deck = CalculationDeck.from_yaml(target)
        payload = {
            "name": clean_name,
            "path": f"examples/{clean_name}",
            "title": deck.title,
            "num_atoms": len(deck.geometry),
            "deck": deck.to_dict(),
            "yaml": target.read_text(encoding="utf-8"),
            "provenance": build_provenance(
                method=infer_deck_method(deck),
                basis=infer_deck_basis(deck),
                deck_hash=compute_deck_hash(deck),
            ),
        }
        return format_response(
            payload, request, format_param=format, title=f"PHATPSY 2.0 Example: {clean_name}"
        )

    items = []
    for p in yaml_files:
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            title = raw.get("title", "")
            n_atoms = len(raw.get("geometry", []))
        except Exception:
            title = ""
            n_atoms = 0
        items.append(
            {
                "name": p.name,
                "path": f"examples/{p.name}",
                "title": title,
                "num_atoms": n_atoms,
            }
        )

    payload = {
        "count": len(items),
        "examples": items,
        "provenance": build_provenance(),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 Example Decks")


# ---------------------------------------------------------------------------
# 6. POST /api/v1/convert
# ---------------------------------------------------------------------------


@router.post("/convert", summary="Convert a CalculationDeck between YAML, JSON, stdin, MOL2, CML, and ASE formats")
async def post_convert(
    request: Request,
    target_format: Optional[str] = Query(
        default=None, description="Override target format (yaml, json, stdin, mol2, cml, xyz, cif, poscar)."
    ),
    format: Optional[str] = Query(default=None, description="Response envelope format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    content_type = request.headers.get("content-type", "").lower()
    if "yaml" in content_type:
        raw_body = (await request.body()).decode("utf-8")
        deck = _parse_deck_from_payload(raw_body, "yaml")
        tgt = (target_format or "yaml").strip().lower()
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
        req_model = ConvertRequest.model_validate(body_json)
        deck = _parse_deck_from_payload(req_model.deck, req_model.input_format)
        tgt = (target_format or req_model.target_format).strip().lower()

    if tgt in ("yaml", "yml"):
        converted = deck.to_yaml()
    elif tgt == "json":
        converted = deck.to_json()
    elif tgt == "stdin":
        converted = deck.to_stdin_text()
    elif tgt == "mol2":
        from phatpsy.formats import to_mol2
        converted = to_mol2(deck)
    elif tgt == "cml":
        from phatpsy.formats import to_cml
        converted = to_cml(deck)
    elif tgt in ("cif", "gro", "mol", "xyz", "poscar", "vasp"):
        from phatpsy.formats import HAS_ASE
        if not HAS_ASE:
            raise APIError(
                status_code=501,
                code="ASE_UNAVAILABLE",
                message=f"Exporting to '{tgt}' requires 'ase'.",
                field="target_format",
            )
        import ase.io

        ase_atoms = deck.to_ase()
        buf = io.StringIO()
        ase_fmt = "vasp" if tgt in ("poscar", "vasp") else tgt
        ase.io.write(buf, ase_atoms, format=ase_fmt)
        converted = buf.getvalue()
    else:
        raise APIError(
            status_code=422,
            code="INVALID_TARGET_FORMAT",
            message=f"Unsupported target_format '{tgt}'.",
            field="target_format",
        )

    payload = {
        "target_format": tgt,
        "content": converted,
        "deck": deck.to_dict(),
        "provenance": build_provenance(
            method=infer_deck_method(deck),
            basis=infer_deck_basis(deck),
            deck_hash=compute_deck_hash(deck),
        ),
    }
    return format_response(payload, request, format_param=format, title=f"PHATPSY 2.0 Deck Convert ({tgt})")


# ---------------------------------------------------------------------------
# 7. POST /api/v1/build
# ---------------------------------------------------------------------------


@router.post("/build", summary="Build a CalculationDeck from XYZ text or inline geometry")
def post_build(
    body: BuildRequest,
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    from phatpsy.builder import build_molecule
    from phatpsy.schema import ControlConfig

    if body.xyz is None and body.geometry is None:
        raise APIError(
            status_code=422,
            code="MISSING_GEOMETRY",
            message="Provide either 'xyz' (XYZ text) or 'geometry' (list of [element, [x, y, z]]).",
            field="xyz",
        )

    spins_val = None
    if body.spins is not None:
        if isinstance(body.spins, str):
            spins_val = (
                [s.strip() for s in body.spins.split(",")]
                if "," in body.spins
                else body.spins.strip()
            )
        else:
            spins_val = list(body.spins)

    ctrl = ControlConfig.localized_vb(basis=body.basis) if body.localized_vb else None
    net_spin_val = 0 if (body.localized_vb and body.net_spin is None) else body.net_spin

    tmp_path: Optional[Path] = None
    try:
        if body.xyz is not None:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".xyz", delete=False, encoding="utf-8"
            ) as tmp:
                tmp.write(body.xyz)
                tmp_path = Path(tmp.name)
            geom_arg: Any = str(tmp_path)
        else:
            geom_arg = [(str(item[0]), [float(c) for c in item[1]]) for item in body.geometry or []]

        deck = build_molecule(
            geom_arg,
            basis=body.basis,
            title=body.title,
            control=ctrl,
            units=body.units,
            spin_unrestricted=not body.localized_vb,
            spins=spins_val,
            net_spin=net_spin_val,
        )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise APIError(
            status_code=422,
            code="BUILD_FAILED",
            message=str(exc),
            field="xyz" if body.xyz is not None else "geometry",
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    payload = {
        "num_atoms": len(deck.geometry),
        "deck": deck.to_dict(),
        "yaml": deck.to_yaml(),
        "provenance": build_provenance(
            method=infer_deck_method(deck),
            basis=infer_deck_basis(deck) or body.basis,
            deck_hash=compute_deck_hash(deck),
        ),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 Built Deck")


# ---------------------------------------------------------------------------
# 8. POST /api/v1/supercell
# ---------------------------------------------------------------------------


@router.post("/supercell", summary="Generate a periodic bulk supercell or surface slab with optional adsorbate")
def post_supercell(
    body: SupercellRequest,
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    from phatpsy.supercell import PeriodicCell, attach_adsorbate, build_slab

    repeat_str = body.repeat or ("2,2,2" if body.bulk else "2,2")
    try:
        rep_parts = [
            int(p) for p in repeat_str.lower().replace("x", " ").replace(",", " ").split() if p
        ]
    except ValueError as exc:
        raise APIError(
            status_code=422,
            code="INVALID_REPEAT",
            message=f"Invalid repeat specification '{repeat_str}'.",
            field="repeat",
        ) from exc

    try:
        if body.bulk:
            if len(rep_parts) == 1:
                repeat_3d = (rep_parts[0], rep_parts[0], rep_parts[0])
            elif len(rep_parts) == 3:
                repeat_3d = (rep_parts[0], rep_parts[1], rep_parts[2])
            else:
                repeat_3d = (2, 2, 2)
            cell = PeriodicCell.bulk(
                element=body.element,
                crystal_structure=body.crystal,
                a=body.lattice_constant,
            )
            cell = cell.build_supercell(repeat=repeat_3d, auto_spin=body.auto_spin)
        else:
            m_str = body.miller.replace(",", " ").replace("-", " -").strip()
            m_parts = [int(p) for p in m_str.split() if p]
            if len(m_parts) == 1 and len(m_str) == 3:
                m_parts = [int(c) for c in m_str]
            if len(m_parts) != 3:
                raise APIError(
                    status_code=422,
                    code="INVALID_MILLER",
                    message=f"Invalid Miller index '{body.miller}'. Expected 3 integers (e.g. '1,0,0' or '111').",
                    field="miller",
                )
            repeat_2d = (rep_parts[0], rep_parts[0]) if len(rep_parts) == 1 else (
                (rep_parts[0], rep_parts[1]) if len(rep_parts) >= 2 else (2, 2)
            )
            cell = build_slab(
                element=body.element,
                crystal_structure=body.crystal,
                a=body.lattice_constant,
                miller_index=(m_parts[0], m_parts[1], m_parts[2]),
                layers=body.layers,
                vacuum=body.vacuum,
                repeat=repeat_2d,
                fixed_layers=body.fixed_layers,
                add_virtual_perimeter=body.virtual_perimeter,
            )

        if body.adsorbate:
            cell = attach_adsorbate(
                cell,
                adsorbate=body.adsorbate,
                site_type=body.site,
                height=body.height,
                tilt_deg=body.tilt,
            )

        deck = cell.to_deck(basis=body.basis)
        out_fmt = body.output_format.strip().lower()
        if out_fmt == "poscar":
            content = cell.to_poscar()
        elif out_fmt == "cif":
            content = cell.to_cif()
        elif out_fmt == "xyz":
            content = cell.to_xyz()
        elif out_fmt == "stdin":
            content = deck.to_stdin_text()
        elif out_fmt == "json":
            content = deck.to_json()
        elif out_fmt in ("yaml", "yml"):
            content = deck.to_yaml()
        else:
            raise APIError(
                status_code=422,
                code="INVALID_OUTPUT_FORMAT",
                message=f"Unsupported output_format '{body.output_format}'.",
                field="output_format",
            )
    except APIError:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise APIError(
            status_code=422,
            code="SUPERCELL_FAILED",
            message=str(exc),
            field="element",
        ) from exc

    payload = {
        "num_atoms": len(cell.atoms),
        "output_format": out_fmt,
        "content": content,
        "deck": deck.to_dict(),
        "provenance": build_provenance(
            method=infer_deck_method(deck),
            basis=infer_deck_basis(deck) or body.basis,
            deck_hash=compute_deck_hash(deck),
        ),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 Supercell / Slab")


# ---------------------------------------------------------------------------
# 9. POST /api/v1/assemble
# ---------------------------------------------------------------------------


@router.post("/assemble", summary="Assemble a hybridized valence-bond structure into a CalculationDeck")
def post_assemble(
    body: AssembleRequest,
    request: Request,
    format: Optional[str] = Query(default=None, description="Response format: json, yaml, html"),
    principal: Principal = Depends(require_principal),
):
    from phatpsy.assembler import HybridAssembler

    try:
        asm = HybridAssembler(root=body.root, hybridization=body.hybridization)
        if body.cap:
            asm.cap_all(body.cap)
        deck = asm.to_localized_vb_deck() if body.localized_vb else asm.to_deck()
    except (ValueError, KeyError, TypeError) as exc:
        raise APIError(
            status_code=422,
            code="ASSEMBLE_FAILED",
            message=str(exc),
            field="hybridization",
        ) from exc

    payload = {
        "num_atoms": len(deck.geometry),
        "deck": deck.to_dict(),
        "yaml": deck.to_yaml(),
        "provenance": build_provenance(
            method=infer_deck_method(deck),
            basis=infer_deck_basis(deck),
            deck_hash=compute_deck_hash(deck),
        ),
    }
    return format_response(payload, request, format_param=format, title="PHATPSY 2.0 Assembled Deck")
