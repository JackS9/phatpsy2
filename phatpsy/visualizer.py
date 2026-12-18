# phatpsy/visualizer.py
"""
Interactive 3D WebGL visualizer for PHATPSY molecules and calculation decks.
Provides color-coded 3D representations of:
- Spin states: Spin Up (alpha, cyan) vs Spin Down (beta/flipped, orange)
- Virtual (Ghost) atoms: Translucent wireframe spheres
- Fixed (Frozen) atoms: Bounding metallic cages
- Symmetry elements: Mirror planes (ISYM=-1), rotation axes (ISYM=N), inversion centers,
  and generator-to-equivalent connector lines.
"""
from typing import List, Dict, Optional, Union, Any, Tuple, Sequence

from pathlib import Path
import json
import webbrowser
import tempfile
import copy
import numpy as np

from phatpsy.schema import CalculationDeck, AtomConfig, SymmetrySpec
from phatpsy.spin import build_connectivity_graph, BOHR_PER_ANGSTROM, get_covalent_radius_bohr

CPK_COLORS: Dict[str, str] = {
    "H": "#FFFFFF", "HE": "#D9FFFF",
    "LI": "#CC80FF", "BE": "#C2FF00", "B": "#FFB5B5", "C": "#808080", "N": "#3050F8", "O": "#FF0D0D", "F": "#90E050", "NE": "#B3E3F5",
    "NA": "#AB5CF2", "MG": "#8AFF00", "AL": "#BFA6A6", "SI": "#F0C8A0", "P": "#FF8000", "S": "#FFFF30", "CL": "#1FF01F", "AR": "#80D1E3",
    "K": "#8F40D4", "CA": "#3DFF00", "SC": "#E6E6E6", "TI": "#BFC2C7", "V": "#A6A6AB", "CR": "#8A99C7", "MN": "#9C7AC7", "FE": "#E06633",
    "CO": "#F090A0", "NI": "#50D050", "CU": "#C88033", "ZN": "#7D80B0", "GA": "#C28F8F", "GE": "#668F8F", "AS": "#BD80E3", "SE": "#FFA100",
    "BR": "#A62929", "KR": "#5CB8D1",
    "RB": "#702EB0", "SR": "#00FF00", "Y": "#94FFFF", "ZR": "#94E0E0", "NB": "#73C2C9", "MO": "#54B5B5", "TC": "#3B9E9E", "RU": "#248F8F",
    "RH": "#0A7D8C", "PD": "#006985", "AG": "#C0C0C0", "CD": "#FFD98F", "IN": "#A67573", "SN": "#668080", "SB": "#9E63B5", "TE": "#D47A00",
    "I": "#940094", "XE": "#429EB0",
    "PT": "#D0D0E0", "AU": "#FFD123", "HG": "#B8B8D0", "PB": "#575961", "BI": "#9E4FB5",
}


def get_atom_color(element: str) -> str:
    """Returns hexadecimal CPK color for an element."""
    return CPK_COLORS.get(element.strip().upper(), "#A0A0A0")


Z_TO_ELEMENT: Dict[int, str] = {
    1: "H", 2: "HE", 3: "LI", 4: "BE", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "NE",
    11: "NA", 12: "MG", 13: "AL", 14: "SI", 15: "P", 16: "S", 17: "CL", 18: "AR",
    19: "K", 20: "CA", 21: "SC", 22: "TI", 23: "V", 24: "CR", 25: "MN", 26: "FE",
    27: "CO", 28: "NI", 29: "CU", 30: "ZN", 31: "GA", 32: "GE", 33: "AS", 34: "SE",
    35: "BR", 36: "KR", 42: "MO", 46: "PD", 47: "AG", 78: "PT", 79: "AU",
}


def map_rwb_colors(values: Any, v_max: Optional[float] = None) -> Tuple[List[float], float]:
    """
    Maps 1D scalar property values onto a smooth Red-White-Blue RGB colormap:
    - Red (< 0, electron-rich / nucleophilic / negative charge)
    - White (~ 0, neutral)
    - Blue (> 0, electron-deficient / electrophilic / positive charge)
    """
    import numpy as np
    vals = np.asarray(values, dtype=np.float64)
    if v_max is None or v_max <= 0:
        if len(vals) > 0:
            v_max = float(np.percentile(np.abs(vals), 98))
            if v_max < 1e-6:
                v_max = float(np.max(np.abs(vals)))
        else:
            v_max = 1.0
        if v_max < 1e-6:
            v_max = 1.0

    norm_vals = np.clip(vals / v_max, -1.0, 1.0)
    flat_colors: List[float] = []
    for val in norm_vals:
        if val < 0.0:
            # Negative: White (1,1,1) -> Red (0.95, 0.15, 0.15)
            u = -val
            r = 1.0
            g = 1.0 - 0.85 * u
            b = 1.0 - 0.85 * u
        else:
            # Positive: White (1,1,1) -> Blue (0.15, 0.40, 0.95)
            u = val
            r = 1.0 - 0.85 * u
            g = 1.0 - 0.60 * u
            b = 1.0
        flat_colors.extend([round(float(r), 4), round(float(g), 4), round(float(b), 4)])
    return flat_colors, float(v_max)


def generate_grid_visualization_data(
    grid: Any,
    isovalue: Optional[float] = None,
    property_grid: Optional[Any] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extracts 3D isosurface meshes and generates visualization data for a VolumetricGrid.
    """
    import numpy as np
    atom_data = []
    atom_configs = []
    atoms = getattr(grid, "atoms", [])
    for idx, a in enumerate(atoms):
        z_nuc = int(round(a.get("z", 1)))
        elem = a.get("element", "X")
        if elem == "X" or elem.upper().startswith("Z"):
            elem = Z_TO_ELEMENT.get(z_nuc, elem)

        xyz_bohr = a.get("xyz", [0.0, 0.0, 0.0])
        x_bohr, y_bohr, z_bohr = xyz_bohr[0], xyz_bohr[1], xyz_bohr[2]
        x_aa = x_bohr / BOHR_PER_ANGSTROM
        y_aa = y_bohr / BOHR_PER_ANGSTROM
        z_aa = z_bohr / BOHR_PER_ANGSTROM
        r_bohr = get_covalent_radius_bohr(elem)
        r_aa = r_bohr / BOHR_PER_ANGSTROM

        atom_configs.append(AtomConfig(id=f"{elem}{idx+1}", element=elem, xyz=[x_bohr, y_bohr, z_bohr]))
        atom_data.append({
            "index": idx,
            "id": f"{elem}{idx+1}",
            "element": elem,
            "equivalent_to": None,
            "x": round(x_aa, 4),
            "y": round(y_aa, 4),
            "z": round(z_aa, 4),
            "x_bohr": round(x_bohr, 4),
            "y_bohr": round(y_bohr, 4),
            "z_bohr": round(z_bohr, 4),
            "radius": round(r_aa, 3),
            "color": get_atom_color(elem),
            "spin": "none",
            "fixed": False,
            "virtual": False,
            "symmetry": None,
        })

    bond_data = []
    if len(atom_configs) > 1:
        adj = build_connectivity_graph(atom_configs, tolerance=1.25)
        for i in range(len(atom_configs)):
            for j in adj[i]:
                if j > i:
                    bond_data.append([i, j])


    # Determine default isovalue if not provided
    max_abs = float(np.max(np.abs(grid.data)))
    if isovalue is None:
        if max_abs > 1e-4:
            if grid.min_value >= -1e-6:
                isovalue = min(0.02, 0.05 * max_abs)
            else:
                isovalue = 0.15 * max_abs
        else:
            isovalue = 0.02

    surfaces = []
    v_max_prop = 0.0
    has_prop = property_grid is not None

    if property_grid is not None:
        iso = abs(isovalue)
        mesh = grid.extract_isosurface(iso, property_grid=property_grid)
        v_bohr = mesh["vertices"]
        if len(v_bohr) > 0:
            v_aa = np.round(v_bohr / BOHR_PER_ANGSTROM, 3).tolist()
            faces = mesh["faces"].tolist()
            normals = np.round(mesh["normals"], 3).tolist()
            prop_vals = mesh.get("property_values", np.zeros(len(v_bohr)))
            colors, v_max_prop = map_rwb_colors(prop_vals)
            surfaces.append({
                "name": f"Isosurface ({iso:.4f}) with {property_grid.title}",
                "isovalue": iso,
                "color": "#ffffff",
                "opacity": 0.35,
                "vertices": v_aa,
                "faces": faces,
                "normals": normals,
                "colors": colors,
            })
    elif grid.min_value < -1e-5 and grid.max_value > 1e-5:
        # Dual-phase orbital / deformation (+ and - lobes)
        iso = abs(isovalue)
        mesh_pos = grid.extract_isosurface(+iso)
        if len(mesh_pos["vertices"]) > 0:
            surfaces.append({
                "name": f"Positive Phase (+{iso:.4f})",
                "isovalue": +iso,
                "color": "#00e5ff",
                "opacity": 0.35,
                "vertices": np.round(mesh_pos["vertices"] / BOHR_PER_ANGSTROM, 3).tolist(),
                "faces": mesh_pos["faces"].tolist(),
                "normals": np.round(mesh_pos["normals"], 3).tolist(),
                "colors": None,
            })
        mesh_neg = grid.extract_isosurface(-iso)
        if len(mesh_neg["vertices"]) > 0:
            surfaces.append({
                "name": f"Negative Phase (-{iso:.4f})",
                "isovalue": -iso,
                "color": "#ff9100",
                "opacity": 0.35,
                "vertices": np.round(mesh_neg["vertices"] / BOHR_PER_ANGSTROM, 3).tolist(),
                "faces": mesh_neg["faces"].tolist(),
                "normals": np.round(mesh_neg["normals"], 3).tolist(),
                "colors": None,
            })
    else:
        # Single envelope
        iso = abs(isovalue)
        mesh = grid.extract_isosurface(iso)
        if len(mesh["vertices"]) > 0:
            surfaces.append({
                "name": f"Isosurface ({iso:.4f})",
                "isovalue": iso,
                "color": "#38bdf8",
                "opacity": 0.35,
                "vertices": np.round(mesh["vertices"] / BOHR_PER_ANGSTROM, 3).tolist(),
                "faces": mesh["faces"].tolist(),
                "normals": np.round(mesh["normals"], 3).tolist(),
                "colors": None,
            })

    stats = {
        "total_atoms": len(atom_data),
        "spin_up": 0,
        "spin_down": 0,
        "virtual": 0,
        "fixed": 0,
        "grid_shape": list(grid.dimensions),
        "voxel_volume": grid.voxel_volume,
        "surfaces": len(surfaces),
    }

    return {
        "title": title or getattr(grid, "title", "PHATPSY Volumetric Field"),
        "field_type": "orbital" if (grid.min_value < -1e-5 and grid.max_value > 1e-5 and not has_prop) else "density",
        "isovalue": isovalue,
        "has_property": has_prop,
        "property_title": getattr(property_grid, "title", "Property Field") if property_grid else None,
        "v_max": v_max_prop,
        "atoms": atom_data,
        "bonds": bond_data,
        "surfaces": surfaces,
        "symmetry_planes": [],
        "symmetry_axes": [],
        "inversion_centers": [],
        "stats": stats,
    }


def generate_visualization_data(deck_or_atoms: Any) -> Dict[str, Any]:
    """Prepares structured JSON data for 3D rendering."""
    if isinstance(deck_or_atoms, dict) and "atoms" in deck_or_atoms:
        return deck_or_atoms
    if hasattr(deck_or_atoms, "data") and hasattr(deck_or_atoms, "voxel_steps"):
        return generate_grid_visualization_data(deck_or_atoms)

    if hasattr(deck_or_atoms, "resolve_coordinates"):
        deck_or_atoms.resolve_coordinates()
        atoms = deck_or_atoms.geometry
        title = getattr(deck_or_atoms, "title", "PHATPSY Molecule")
    elif hasattr(deck_or_atoms, "geometry"):
        atoms = deck_or_atoms.geometry
        title = getattr(deck_or_atoms, "title", "PHATPSY Molecule")
    else:
        atoms = deck_or_atoms
        title = "PHATPSY Molecule"

    from phatpsy.schema import resolve_atom_coordinates
    resolve_atom_coordinates(atoms)

    if hasattr(deck_or_atoms, "control"):
        control_dict = deck_or_atoms.control.to_dict()
        default_basis = deck_or_atoms.control.default_basis or getattr(deck_or_atoms, "basis", None) or "DZP"
    else:
        control_dict = {
            "spin_unrestricted": True,
            "max_cycles": 200,
            "convergence": 1.0e-6,
            "charge_damp": 0.5,
            "potential_damp": 0.5,
            "exchange_kernel": "hartree-fock",
            "use_dispersion": False,
            "default_basis": "DZP",
        }
        default_basis = "DZP"

    available_bases = [
        "ADF-TZP", "ADF-DZ", "ADF-TZ2P", "ADF-QZ4P",
        "DZ", "SZ", "DZP", "SZP", "THAKKAR"
    ]

    atom_data = []
    # Identify symmetry generator mapping using explicit equivalent_to or fallback
    id_to_idx = {a.id: idx for idx, a in enumerate(atoms) if a.id}
    generator_map: Dict[int, int] = {}
    current_primary_idx: Optional[int] = None
    for idx, a in enumerate(atoms):
        if a.equivalent_to and a.equivalent_to in id_to_idx:
            generator_map[idx] = id_to_idx[a.equivalent_to]
        elif a.symmetry is None:
            current_primary_idx = idx
        else:
            if current_primary_idx is not None:
                generator_map[idx] = current_primary_idx

    for idx, a in enumerate(atoms):
        x_bohr, y_bohr, z_bohr = a.xyz
        x_aa = x_bohr / BOHR_PER_ANGSTROM
        y_aa = y_bohr / BOHR_PER_ANGSTROM
        z_aa = z_bohr / BOHR_PER_ANGSTROM
        r_bohr = get_covalent_radius_bohr(a.element)
        r_aa = r_bohr / BOHR_PER_ANGSTROM

        sym_dict = None
        if a.symmetry:
            sym_dict = {
                "ixyz": a.symmetry.ixyz,
                "isym": a.symmetry.isym,
                "qflip": a.symmetry.qflip,
                "generator_idx": generator_map.get(idx),
            }

        a_basis = getattr(a, "basis", None)
        if hasattr(deck_or_atoms, "get_effective_basis_for_atom"):
            eff_basis = deck_or_atoms.get_effective_basis_for_atom(a)
        else:
            eff_basis = a_basis or default_basis

        atom_data.append({
            "index": idx,
            "id": a.id or f"{a.element}{idx+1}",
            "element": a.element,
            "equivalent_to": a.equivalent_to,
            "basis": a_basis,
            "effective_basis": eff_basis,
            "charge": getattr(a, "charge", 0.0),
            "x": x_aa,
            "y": y_aa,
            "z": z_aa,
            "x_bohr": x_bohr,
            "y_bohr": y_bohr,
            "z_bohr": z_bohr,
            "radius": round(r_aa, 3),
            "color": get_atom_color(a.element),
            "spin": a.spin or ("down" if a.spin_flip else "none"),
            "fixed": a.fixed,
            "virtual": a.virtual,
            "active": getattr(a, "is_active", getattr(a, "active", True)),
            "symmetry": sym_dict,
        })

    # Bonds
    adj = build_connectivity_graph(atoms, tolerance=1.25)
    bonds = []
    for i in range(len(atoms)):
        for j in adj[i]:
            if j > i:
                bonds.append([i, j])

    # Summary statistics
    n_up = sum(1 for a in atoms if a.is_spin_up)
    n_down = sum(1 for a in atoms if a.is_spin_down)
    n_virt = sum(1 for a in atoms if a.virtual)
    n_fixed = sum(1 for a in atoms if a.fixed)
    n_act = sum(1 for a in atoms if getattr(a, "is_active", getattr(a, "active", True)) and not a.virtual)
    n_spec = sum(1 for a in atoms if not getattr(a, "is_active", getattr(a, "active", True)) and not a.virtual)

    return {
        "title": title,
        "atoms": atom_data,
        "bonds": bonds,
        "control": control_dict,
        "default_basis": default_basis,
        "available_bases": available_bases,
        "is_deck": hasattr(deck_or_atoms, "control"),
        "stats": {
            "total_atoms": len(atoms),
            "spin_up": n_up,
            "spin_down": n_down,
            "virtual": n_virt,
            "fixed": n_fixed,
            "active_atoms": n_act,
            "spectator_atoms": n_spec,
        }
    }


def generate_html(
    deck_or_atoms: Any,
    title: Optional[str] = None,
    isovalue: Optional[float] = None,
    property_grid: Optional[Any] = None,
    edit_mode: bool = False,
) -> str:
    """Generates a complete, interactive standalone HTML5 WebGL viewer & parameter editor using Three.js."""
    if isinstance(deck_or_atoms, dict) and "atoms" in deck_or_atoms:
        data = deck_or_atoms
    elif hasattr(deck_or_atoms, "data") and hasattr(deck_or_atoms, "voxel_steps"):
        data = generate_grid_visualization_data(deck_or_atoms, isovalue=isovalue, property_grid=property_grid, title=title)
    else:
        data = generate_visualization_data(deck_or_atoms)
    if title:
        data["title"] = title

    if not isinstance(data.get("control"), dict):
        data["control"] = {}
    if not data.get("default_basis"):
        data["default_basis"] = "DZP"
    if not data.get("available_bases"):
        data["available_bases"] = [
            "ADF-TZP", "ADF-DZ", "ADF-TZ2P", "ADF-QZ4P",
            "DZ", "SZ", "DZP", "SZP", "THAKKAR"
        ]
    cdamp = float(data["control"].get("charge_damp") if data["control"].get("charge_damp") is not None else 0.5)
    vdamp = float(data["control"].get("potential_damp") if data["control"].get("potential_damp") is not None else 0.5)

    json_payload = json.dumps(data)

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{data['title']} - PHATPSY 3D Viewer &amp; Editor</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      display: flex;
      flex-direction: column;
    }}
    #stage-wrap {{
      position: relative;
      flex: 1 1 auto;
      min-height: 0;
      width: 100%;
      overflow: hidden;
    }}
    #canvas-container {{
      width: 100%;
      height: 100%;
      position: absolute;
      top: 0;
      left: 0;
    }}
    #top-bar {{
      position: relative;
      flex: 0 0 auto;
      width: 100%;
      min-height: 44px;
      background: rgba(15, 23, 42, 0.94);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border-bottom: 1px solid rgba(255, 255, 255, 0.12);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 6px 10px;
      padding: 6px 12px;
      z-index: 500;
    }}
    .brand-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }}
    .brand-logo {{
      font-weight: 800;
      font-size: 0.92rem;
      letter-spacing: -0.02em;
      background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      white-space: nowrap;
    }}
    .deck-title {{
      font-size: 0.84rem;
      font-weight: 600;
      color: #f1f5f9;
      max-width: min(260px, 50vw);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .top-actions {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      min-width: 0;
    }}
    .nav-btn {{
      background: rgba(30, 41, 59, 0.85);
      color: #e2e8f0;
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      transition: all 0.15s ease;
    }}
    .nav-btn:hover {{
      background: rgba(51, 65, 85, 0.95);
      border-color: #38bdf8;
      color: #ffffff;
    }}
    .nav-btn-primary {{
      background: #0284c7;
      border-color: #38bdf8;
      color: white;
    }}
    .nav-btn-primary:hover {{
      background: #0369a1;
    }}
    .nav-dropdown {{
      position: relative;
      display: inline-block;
    }}
    .dropdown-menu {{
      display: none;
      position: absolute;
      right: 0;
      top: 100%;
      margin-top: 4px;
      background: rgba(15, 23, 42, 0.95);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 8px;
      box-shadow: 0 10px 25px rgba(0,0,0,0.5);
      min-width: 210px;
      z-index: 1000;
      overflow: hidden;
    }}
    .nav-dropdown:hover .dropdown-menu {{
      display: block;
    }}
    .dropdown-menu a {{
      display: block;
      padding: 8px 12px;
      color: #e2e8f0;
      font-size: 0.78rem;
      text-decoration: none;
      transition: background 0.15s;
    }}
    .dropdown-menu a:hover {{
      background: rgba(56, 189, 248, 0.15);
      color: #38bdf8;
    }}
    .editor-panel {{
      position: absolute;
      top: 10px;
      background: rgba(15, 23, 42, 0.94);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55);
      z-index: 200;
      flex-direction: column;
      max-height: calc(100% - 20px);
      max-width: calc(100% - 20px);
      overflow-y: auto;
    }}
    #system-panel {{
      right: 12px;
      width: min(330px, calc(100% - 24px));
    }}
    #atom-panel {{
      right: 356px;
      width: min(320px, calc(100% - 24px));
    }}
    @media (max-width: 760px) {{
      #atom-panel {{
        right: 12px;
      }}
    }}
    .panel-header {{
      padding: 12px 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .panel-header h2 {{
      font-size: 0.92rem;
      font-weight: 700;
      color: #38bdf8;
      margin: 0;
    }}
    .close-btn {{
      background: none;
      border: none;
      color: #94a3b8;
      font-size: 1.2rem;
      cursor: pointer;
      line-height: 1;
    }}
    .close-btn:hover {{ color: #f87171; }}
    .panel-body {{
      padding: 12px 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      font-size: 0.8rem;
    }}
    .form-section {{
      display: flex;
      flex-direction: column;
      gap: 6px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      padding-bottom: 10px;
    }}
    .section-label {{
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94a3b8;
      margin-bottom: 2px;
    }}
    .form-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .text-input, .num-input {{
      background: rgba(30, 41, 59, 0.85);
      color: #f1f5f9;
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 0.78rem;
      outline: none;
    }}
    .text-input:focus, .num-input:focus {{
      border-color: #38bdf8;
    }}
    .full-width {{
      width: 100%;
    }}
    .coord-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 6px;
    }}
    .coord-col {{
      display: flex;
      align-items: center;
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 6px;
      padding: 2px 6px;
    }}
    .coord-tag {{
      font-size: 0.7rem;
      font-weight: 700;
      color: #38bdf8;
      margin-right: 4px;
    }}
    .coord-input {{
      width: 100%;
      background: transparent;
      border: none;
      color: #f1f5f9;
      font-size: 0.78rem;
      outline: none;
    }}
    .spin-segmented-control {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 4px;
      background: rgba(30, 41, 59, 0.85);
      padding: 3px;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.1);
    }}
    .spin-btn {{
      background: transparent;
      border: none;
      color: #94a3b8;
      border-radius: 6px;
      padding: 4px 0;
      font-size: 0.72rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s;
    }}
    .spin-btn.active {{
      background: #0284c7;
      color: white;
    }}
    .spin-btn[data-spin="up"].active {{
      background: #0284c7;
      color: white;
    }}
    .spin-btn[data-spin="down"].active {{
      background: #ea580c;
      color: white;
    }}
    .slider-val-box {{
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    .slider-val-box input[type="range"] {{
      width: 110px;
      accent-color: #38bdf8;
      cursor: pointer;
    }}
    .slider-val-box span {{
      font-size: 0.75rem;
      color: #cbd5e1;
      min-width: 32px;
      text-align: right;
    }}
    .panel-footer-link {{
      margin-top: 4px;
      font-size: 0.72rem;
    }}
    .panel-footer-link a {{
      color: #38bdf8;
      text-decoration: none;
    }}
    .panel-footer-link a:hover {{
      text-decoration: underline;
    }}
    .field-hint {{
      font-size: 0.68rem;
      color: #94a3b8;
      margin-top: 2px;
    }}
    .btn-xs {{
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #38bdf8;
      border-radius: 4px;
      padding: 2px 6px;
      font-size: 0.68rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .btn-xs:hover {{ background: rgba(56, 189, 248, 0.2); }}

    #left-overlay-stack {{
      position: absolute;
      top: 10px;
      left: 10px;
      bottom: 10px;
      display: flex;
      flex-direction: column;
      justify-content: flex-start;
      gap: 8px;
      max-width: min(350px, calc(100% - 20px));
      max-height: calc(100% - 20px);
      overflow-y: auto;
      pointer-events: none;
      z-index: 100;
    }}
    .ui-panel {{
      position: static;
      pointer-events: auto;
      background: rgba(15, 23, 42, 0.88);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 10px;
      padding: 12px 14px;
      width: 100%;
      box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }}
    .ui-panel.collapsed {{
      display: none;
    }}
    .ui-panel-header {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 8px;
    }}
    .ui-panel h1 {{
      font-size: 1rem;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: #38bdf8;
      margin-bottom: 4px;
      overflow-wrap: anywhere;
    }}
    .badge-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
      margin-bottom: 12px;
    }}
    .badge {{
      font-size: 0.72rem;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 9999px;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }}
    .badge-blue {{ background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }}
    .badge-orange {{ background: rgba(251, 146, 60, 0.2); color: #fb923c; border: 1px solid rgba(251, 146, 60, 0.4); }}
    .badge-violet {{ background: rgba(192, 132, 252, 0.2); color: #c084fc; border: 1px solid rgba(192, 132, 252, 0.4); }}
    .badge-gray {{ background: rgba(148, 163, 184, 0.2); color: #94a3b8; border: 1px solid rgba(148, 163, 184, 0.4); }}
    
    .controls {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 0.82rem;
      margin-top: 10px;
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      padding-top: 10px;
    }}
    .control-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .control-row label {{
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
      user-select: none;
    }}
    input[type="checkbox"] {{
      accent-color: #38bdf8;
      cursor: pointer;
    }}
    .select-input {{
      background: rgba(30, 41, 59, 0.85);
      color: #f1f5f9;
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 0.78rem;
      outline: none;
      cursor: pointer;
    }}
    .select-input:focus {{
      border-color: #38bdf8;
    }}
    .btn {{
      background: #0284c7;
      color: white;
      border: none;
      border-radius: 6px;
      padding: 6px 12px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      margin-top: 8px;
      transition: background 0.15s;
    }}
    .btn:hover {{ background: #0369a1; }}
    
    .legend-box {{
      position: static;
      pointer-events: auto;
      background: rgba(15, 23, 42, 0.88);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 10px;
      padding: 10px 14px;
      font-size: 0.76rem;
      display: flex;
      flex-direction: column;
      gap: 5px;
      width: 100%;
    }}
    .legend-box.collapsed {{
      display: none;
    }}
    .legend-box:empty {{
      display: none;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .dot {{
      width: 12px;
      height: 12px;
      border-radius: 50%;
      display: inline-block;
    }}
    
    #tooltip {{
      position: absolute;
      display: none;
      background: rgba(30, 41, 59, 0.95);
      border: 1px solid rgba(56, 189, 248, 0.4);
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 0.82rem;
      color: #f1f5f9;
      pointer-events: none;
      box-shadow: 0 10px 20px rgba(0,0,0,0.4);
      z-index: 1000;
      min-width: 180px;
    }}
    #tooltip b {{ color: #38bdf8; }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <header id="top-bar">
    <div class="brand-group">
      <span class="brand-logo">PHATPSY 2.0</span>
      <span class="deck-title">{data['title']}</span>
      <span id="badge-sys-basis" class="badge badge-blue">Basis: {data.get('default_basis', 'DZ')}</span>
    </div>
    <div class="top-actions">
      <button id="btn-toggle-ui" class="nav-btn" title="Show or Hide Display Controls">🎛️ Controls</button>
      <button id="btn-toggle-legend" class="nav-btn" title="Show or Hide Legend">🏷️ Legend</button>
      <button id="btn-toggle-system" class="nav-btn" title="Edit System &amp; Basis Parameters">⚙️ System Controls</button>
      <button id="btn-toggle-atom" class="nav-btn" title="Inspect &amp; Edit Selected Atom">🔬 Atom Inspector</button>
      <button id="btn-export-yaml" class="nav-btn nav-btn-primary" title="Export CalculationDeck as YAML">💾 Export YAML</button>
      <button id="btn-export-json" class="nav-btn" title="Export CalculationDeck as JSON">📄 Export JSON</button>
      <div class="nav-dropdown">
        <button class="nav-btn nav-btn-docs">📚 Docs &blacktriangledown;</button>
        <div class="dropdown-menu">
          <a href="https://jacks9.github.io/phatpsy2/science/methodology_overview/" target="_blank">🔬 Science &amp; Theory</a>
          <a href="https://jacks9.github.io/phatpsy2/science/model_potentials/" target="_blank">⚛️ Basis Sets &amp; Potentials</a>
          <a href="https://jacks9.github.io/phatpsy2/development/architecture/" target="_blank">⚙️ Configuration &amp; Controls</a>
          <a href="https://github.com/JackS9/phatpsy2" target="_blank">🐙 GitHub Repository</a>
        </div>
      </div>
    </div>
  </header>

  <div id="stage-wrap">
  <div id="canvas-container">
    <div id="loading-msg" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); color: #94a3b8; font-size: 0.9rem; text-align: center; pointer-events: none; z-index: 10;">
      Loading 3D WebGL Scene...
    </div>
  </div>

  <!-- System Settings Panel -->
  <div id="system-panel" class="editor-panel" style="{ 'display: flex;' if edit_mode else 'display: none;' }">
    <div class="panel-header">
      <h2>⚙️ System Controls &amp; Basis</h2>
      <button class="close-btn" id="close-system-panel">&times;</button>
    </div>
    <div class="panel-body">
      <div class="form-section">
        <label class="section-label">Default Basis Set</label>
        <select id="sys-default-basis" class="select-input full-width">
        </select>
        <span class="field-hint">Cascades to all atoms unless overridden at atom level.</span>
      </div>

      <div class="form-section">
        <label class="section-label">SCF &amp; Convergence</label>
        <div class="form-row">
          <label for="sys-max-cycles">Max Cycles:</label>
          <input type="number" id="sys-max-cycles" class="num-input" value="{data['control'].get('max_cycles', 200)}" min="1" max="1000" style="width: 80px;">
        </div>
        <div class="form-row" style="margin-top: 4px;">
          <label for="sys-convergence">Convergence:</label>
          <input type="text" id="sys-convergence" class="text-input" value="{data['control'].get('convergence', 1e-6)}" style="width: 90px;">
        </div>
        <div class="form-row" style="margin-top: 4px;">
          <label><input type="checkbox" id="sys-spin-unrestricted" { 'checked' if data['control'].get('spin_unrestricted', True) else '' }> Spin Unrestricted (UHF)</label>
        </div>
      </div>

      <div class="form-section">
        <label class="section-label">Damping &amp; Mixing</label>
        <div class="form-row">
          <label for="sys-cdamp">Charge Damping:</label>
          <div class="slider-val-box">
            <input type="range" id="sys-cdamp" min="0.0" max="1.0" step="0.05" value="{cdamp}">
            <span id="sys-cdamp-val">{cdamp:.2f}</span>
          </div>
        </div>
        <div class="form-row" style="margin-top: 4px;">
          <label for="sys-vdamp">Potential Damping:</label>
          <div class="slider-val-box">
            <input type="range" id="sys-vdamp" min="0.0" max="1.0" step="0.05" value="{vdamp}">
            <span id="sys-vdamp-val">{vdamp:.2f}</span>
          </div>
        </div>
      </div>

      <div class="form-section">
        <label class="section-label">Hamiltonian &amp; Dispersion</label>
        <div class="form-row">
          <label for="sys-exchange">Exchange:</label>
          <select id="sys-exchange" class="select-input" style="width: 120px;">
            <option value="hartree-fock" { 'selected' if str(data['control'].get('exchange_kernel', '')).lower() in ('hf', 'hartree-fock') else '' }>Hartree-Fock</option>
            <option value="slater" { 'selected' if str(data['control'].get('exchange_kernel', '')).lower() in ('slater', 'lda') else '' }>Slater (LDA)</option>
            <option value="becke88" { 'selected' if str(data['control'].get('exchange_kernel', '')).lower() in ('becke88', 'b88') else '' }>Becke 88</option>
            <option value="pbe" { 'selected' if str(data['control'].get('exchange_kernel', '')).lower() == 'pbe' else '' }>PBE</option>
          </select>
        </div>
        <div class="form-row" style="margin-top: 4px;">
          <label><input type="checkbox" id="sys-dispersion" { 'checked' if data['control'].get('use_dispersion', False) else '' }> Grimme D3-BJ Dispersion</label>
        </div>
      </div>

      <div class="panel-footer-link">
        <a href="https://jacks9.github.io/phatpsy2/development/architecture/" target="_blank">📖 Controls &amp; Namelist Reference &nearr;</a>
      </div>
    </div>
  </div>

  <!-- Atom Inspector Panel -->
  <div id="atom-panel" class="editor-panel" style="{ 'display: flex;' if edit_mode else 'display: none;' }">
    <div class="panel-header">
      <h2>🔬 Atom Inspector</h2>
      <button class="close-btn" id="close-atom-panel">&times;</button>
    </div>
    <div class="panel-body">
      <div class="form-section">
        <label class="section-label">Selected Atom</label>
        <select id="atom-select" class="select-input full-width">
        </select>
      </div>

      <div class="form-section">
        <div class="form-row">
          <label for="atom-elem">Element Symbol:</label>
          <input type="text" id="atom-elem" class="text-input" style="width: 80px; text-transform: capitalize;">
        </div>
        <div class="form-row" style="margin-top: 4px;">
          <label for="atom-basis">Basis Set Override:</label>
          <select id="atom-basis" class="select-input" style="max-width: 140px;">
            <option value="">(Inherit Default)</option>
          </select>
        </div>
        <div style="margin-top: 4px; display: flex; justify-content: flex-end;">
          <span id="atom-eff-basis-badge" class="badge badge-blue">Active: DZ</span>
        </div>
      </div>

      <div class="form-section">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
          <label class="section-label" style="margin-bottom:0;">Coordinates</label>
          <button id="unit-toggle" class="btn-xs" title="Switch coordinate display unit">Units: Bohr</button>
        </div>
        <div class="coord-grid">
          <div class="coord-col">
            <span class="coord-tag">X</span>
            <input type="number" id="atom-coord-x" step="0.01" class="coord-input">
          </div>
          <div class="coord-col">
            <span class="coord-tag">Y</span>
            <input type="number" id="atom-coord-y" step="0.01" class="coord-input">
          </div>
          <div class="coord-col">
            <span class="coord-tag">Z</span>
            <input type="number" id="atom-coord-z" step="0.01" class="coord-input">
          </div>
        </div>
      </div>

      <div class="form-section">
        <label class="section-label">Local Spin Channel</label>
        <div class="spin-segmented-control">
          <button type="button" class="spin-btn active" data-spin="none">None</button>
          <button type="button" class="spin-btn" data-spin="up">&uarr; Up (&alpha;)</button>
          <button type="button" class="spin-btn" data-spin="down">&darr; Down (&beta;)</button>
        </div>
      </div>

      <div class="form-section">
        <label class="section-label">State Flags &amp; Charge</label>
        <div class="form-row">
          <label><input type="checkbox" id="atom-virtual"> Virtual / Ghost Center</label>
        </div>
        <div class="form-row" style="margin-top: 4px;">
          <label><input type="checkbox" id="atom-fixed"> Fixed / Frozen Substrate</label>
        </div>
        <div class="form-row" style="margin-top: 4px;">
          <label for="atom-charge">Formal Charge:</label>
          <input type="number" id="atom-charge" step="0.1" class="num-input" style="width: 80px;">
        </div>
        <div id="atom-sym-info" style="font-size: 0.72rem; color: #94a3b8; margin-top: 6px; display: none;">
        </div>
      </div>

      <div class="panel-footer-link">
        <a href="https://jacks9.github.io/phatpsy2/science/model_potentials/" target="_blank">📖 Basis Sets &amp; Theory Reference &nearr;</a>
      </div>
    </div>
  </div>
  
  <div id="left-overlay-stack">
  <div class="ui-panel" id="ui-controls-panel">
    <div class="ui-panel-header">
      <h1>{data['title']}</h1>
      <button class="close-btn" id="close-ui-panel" title="Collapse Display Controls">&times;</button>
    </div>
    <div class="badge-bar">
      <span class="badge badge-blue">Total: {data['stats']['total_atoms']}</span>
      {f'<span class="badge badge-blue">Field: {data.get("field_type", "3D Grid").capitalize()}</span>' if data.get('surfaces') else ''}
      {f'<span class="badge badge-violet">Iso: &plusmn;{data.get("isovalue", 0.02):.4f}</span>' if data.get('surfaces') else ''}
      {f'<span class="badge badge-orange">Property: {data.get("property_title", "ESP")}</span>' if data.get('has_property') else ''}
      <span id="badge-stat-up" class="badge badge-blue" style="{'display: inline-flex;' if data['stats'].get('spin_up', 0) > 0 else 'display: none;'}">Spin Up &uarr;: <span id="val-stat-up">{data['stats'].get('spin_up', 0)}</span></span>
      <span id="badge-stat-down" class="badge badge-orange" style="{'display: inline-flex;' if data['stats'].get('spin_down', 0) > 0 else 'display: none;'}">Spin Down &darr;: <span id="val-stat-down">{data['stats'].get('spin_down', 0)}</span></span>
      <span id="badge-stat-virt" class="badge badge-violet" style="{'display: inline-flex;' if data['stats'].get('virtual', 0) > 0 else 'display: none;'}">Virtual: <span id="val-stat-virt">{data['stats'].get('virtual', 0)}</span></span>
      <span id="badge-stat-fixed" class="badge badge-gray" style="{'display: inline-flex;' if data['stats'].get('fixed', 0) > 0 else 'display: none;'}">Fixed: <span id="val-stat-fixed">{data['stats'].get('fixed', 0)}</span></span>
      {f'<span class="badge badge-violet">Method: {data.get("control", {}).get("method", "phatpsy_scf")} ({data.get("control", {}).get("domain_mode", "bond_local")})</span>' if data.get("control", {}).get("method") in ("localized_vb", "masked_vb") else ''}
      {f'<span class="badge badge-blue">Active / Spectator: {data["stats"].get("active_atoms", data["stats"]["total_atoms"])} / {data["stats"].get("spectator_atoms", 0)}</span>' if (data["stats"].get("spectator_atoms", 0) > 0 or data.get("control", {}).get("method") in ("localized_vb", "masked_vb")) else ''}
    </div>
    
    <div class="controls">
      {'''
      <div class="control-row">
        <label><input type="checkbox" id="toggle-surfaces" checked> 3D Isosurface Envelope</label>
      </div>
      <div class="control-row">
        <label for="surface-opacity">Mesh Opacity:</label>
        <input type="range" id="surface-opacity" min="0.1" max="1.0" step="0.05" value="0.35" style="width: 120px; accent-color: #38bdf8; cursor: pointer;">
      </div>
      <div class="control-row">
        <label><input type="checkbox" id="toggle-wireframe" checked> Wireframe Mode</label>
      </div>
      ''' if data.get('surfaces') else ''}
      {f'''
      <div id="vb-orbital-list" style="margin-top: 6px; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 6px; max-height: 140px; overflow-y: auto;">
        <div style="font-size: 0.72rem; color: #94a3b8; margin-bottom: 4px; font-weight: 600;">Localized VB Orbitals (&plusmn; phase)</div>
        {''.join(
            f'<div class="control-row" style="margin-bottom:2px;"><label style="font-size:0.73rem;"><input type="checkbox" class="vb-orb-toggle" data-orbital-idx="{item["index"]}" {"checked" if item.get("visible", True) else ""}> {item["label"]}</label></div>'
            for item in data.get("vb_orbital_items", [])
        )}
      </div>
      ''' if data.get('vb_orbital_items') else ''}
      {f'''
      <div style="margin-top: 8px; border-top: 1px solid rgba(255, 255, 255, 0.1); padding-top: 8px;">
        <div style="font-size: 0.74rem; color: #94a3b8; margin-bottom: 4px; display: flex; justify-content: space-between;">
          <span>Mapped Property: <b style="color:#f1f5f9;">{data.get('property_title', 'ESP')}</b></span>
          <span style="color:#38bdf8;">&plusmn;{data.get('v_max', 0.0):.3f} au</span>
        </div>
        <div style="height: 12px; border-radius: 4px; background: linear-gradient(90deg, #ef4444 0%, #ffffff 50%, #3b82f6 100%); border: 1px solid rgba(255,255,255,0.2);"></div>
        <div style="display: flex; justify-content: space-between; font-size: 0.68rem; color: #cbd5e1; margin-top: 3px;">
          <span style="color: #f87171;">&minus;{data.get('v_max', 0.0):.2f} (Red/Nucleophilic)</span>
          <span style="color: #e2e8f0;">0.0 (Neutral)</span>
          <span style="color: #60a5fa;">&plus;{data.get('v_max', 0.0):.2f} (Blue/Electrophilic)</span>
        </div>
      </div>
      ''' if data.get('has_property') else ''}
      <div class="control-row">
        <label for="color-mode-select">Color Scheme:</label>
        <select id="color-mode-select" class="select-input">
          <option value="hybrid" selected>Hybrid (CPK + Spin Glow)</option>
          <option value="spin">Color by Spin Channel</option>
          <option value="cpk">Pure Element CPK</option>
        </select>
      </div>
      <div class="control-row">
        <label><input type="checkbox" id="toggle-spin" checked> Localized VB Spin Halos &amp; Glow (&uarr; / &darr;)<span style="display:none">Localized VB Spin Arrows</span></label>
      </div>
      <div class="control-row">
        <label><input type="checkbox" id="toggle-bonds" checked> Covalent Bonds</label>
      </div>
      <div class="control-row">
        <label><input type="checkbox" id="toggle-symmetry" checked> Symmetry Operations & Links</label>
      </div>
      <div class="control-row">
        <label><input type="checkbox" id="toggle-ghosts" checked> Virtual (Ghost) Centers</label>
      </div>
      <div class="control-row">
        <label><input type="checkbox" id="toggle-cages" checked> Fixed Atom Cages</label>
      </div>
      <button class="btn" id="btn-reset">Reset Camera</button>
    </div>
  </div>

  <div class="legend-box" id="legend-box">
    {f'''
    <div class="legend-item"><span class="dot" style="background: #ef4444; box-shadow: 0 0 6px #ef4444;"></span> <b>Red</b>: Negative / Electron-Rich (Nucleophilic)</div>
    <div class="legend-item"><span class="dot" style="background: #ffffff; box-shadow: 0 0 6px #ffffff;"></span> <b>White</b>: Neutral Potential</div>
    <div class="legend-item"><span class="dot" style="background: #3b82f6; box-shadow: 0 0 6px #3b82f6;"></span> <b>Blue</b>: Positive / Electron-Deficient (Electrophilic)</div>
    ''' if data.get('has_property') else (
      f'''
      <div class="legend-item"><span class="dot" style="background: #00e5ff; box-shadow: 0 0 6px #00e5ff;"></span> <b>Positive Phase (+)</b>: +{data.get('isovalue', 0.02):.4f} au (Cyan)</div>
      <div class="legend-item"><span class="dot" style="background: #ff9100; box-shadow: 0 0 6px #ff9100;"></span> <b>Negative Phase (-)</b>: -{data.get('isovalue', 0.02):.4f} au (Orange)</div>
      ''' if data.get('field_type') == 'orbital' and data.get('surfaces') else ''
    )}
    {'''
    <div class="legend-item"><span class="dot" style="background: #38bdf8; box-shadow: 0 0 8px #38bdf8;"></span> <b>Spin Up (&uarr;)</b>: Alpha-dominant (Cyan glow &amp; halo ring)</div>
    <div class="legend-item"><span class="dot" style="background: #fb923c; box-shadow: 0 0 8px #fb923c;"></span> <b>Spin Down (&darr;)</b>: Beta-dominant (Orange glow &amp; halo ring, QFLIP=T)</div>
    ''' if data['stats'].get('spin_up', 0) > 0 or data['stats'].get('spin_down', 0) > 0 else ''}
    {f'<div class="legend-item"><span class="dot" style="background: transparent; border: 2px dashed #c084fc;"></span> <b>Virtual Center</b>: Ghost basis / external probe</div>' if data['stats'].get('virtual', 0) > 0 else ''}
    {f'<div class="legend-item"><span class="dot" style="background: transparent; border: 2px solid #94a3b8;"></span> <b>Fixed Atom</b>: Frozen orbitals & potential</div>' if data['stats'].get('fixed', 0) > 0 else ''}
  </div>
  </div>

  <div id="tooltip"></div>
  </div>

  <script>
    const MOL_DATA = {json_payload};

    const container = document.getElementById('canvas-container');
    const tooltip = document.getElementById('tooltip');
    const loadingMsg = document.getElementById('loading-msg');

    if (typeof THREE === 'undefined') {{
      if (loadingMsg) {{
        loadingMsg.innerHTML = '<b style="color:#f87171;font-size:1rem;">Three.js WebGL library not loaded</b><br><span style="font-size:0.8rem;color:#94a3b8;margin-top:6px;display:inline-block;">Ensure the notebook is marked <b>Trusted</b> in VS Code, or check network access to CDN.</span>';
      }}
    }} else {{
      if (loadingMsg) loadingMsg.style.display = 'none';

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0f172a);

      function getW() {{ return container.clientWidth || window.innerWidth || 800; }}
      function getH() {{ return container.clientHeight || window.innerHeight || 600; }}

      let curW = getW();
      let curH = getH();
      const camera = new THREE.PerspectiveCamera(45, (curW / (curH || 1)) || 1.33, 0.1, 1000);
      const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
      renderer.setPixelRatio(window.devicePixelRatio || 1);
      renderer.setSize(curW, curH);
      renderer.shadowMap.enabled = true;
      container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.85);
    dirLight1.position.set(10, 20, 15);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x38bdf8, 0.35);
    dirLight2.position.set(-15, -10, -10);
    scene.add(dirLight2);

    // Groups
    const atomGroup = new THREE.Group();
    const bondGroup = new THREE.Group();
    const spinGroup = new THREE.Group();
    const symmetryGroup = new THREE.Group();
    const ghostGroup = new THREE.Group();
    const cageGroup = new THREE.Group();
    const surfaceGroup = new THREE.Group();

    scene.add(atomGroup);
    scene.add(bondGroup);
    scene.add(spinGroup);
    scene.add(symmetryGroup);
    scene.add(ghostGroup);
    scene.add(cageGroup);
    scene.add(surfaceGroup);


    // Compute center of mass
    let cx = 0, cy = 0, cz = 0;
    const atoms = MOL_DATA.atoms;
    const n = atoms.length;
    atoms.forEach(a => {{ cx += a.x; cy += a.y; cz += a.z; }});
    if (n > 0) {{ cx /= n; cy /= n; cz /= n; }}

    const atomMeshes = [];
    const spinRings = [];

    // Sphere geometry cache
    const sphereGeo = new THREE.SphereGeometry(1, 32, 32);

    atoms.forEach(a => {{
      const pos = new THREE.Vector3(a.x - cx, a.y - cy, a.z - cz);
      const r = Math.max(0.35, a.radius * 0.45);

      // Material
      let mat;
      if (a.virtual) {{
        mat = new THREE.MeshStandardMaterial({{
          color: 0xc084fc,
          wireframe: true,
          transparent: true,
          opacity: 0.45,
        }});
      }} else if (a.active === false) {{
        mat = new THREE.MeshStandardMaterial({{
          color: 0x64748b,
          transparent: true,
          opacity: 0.45,
          roughness: 0.7,
          metalness: 0.1,
        }});
      }} else {{
        const isUp = (a.spin === 'up');
        const isDown = (a.spin === 'down');
        const emissiveColor = isUp ? 0x0284c7 : (isDown ? 0xea580c : 0x000000);
        const emissiveInt = (isUp || isDown) ? 0.45 : 0.0;
        mat = new THREE.MeshStandardMaterial({{
          color: a.color,
          roughness: 0.35,
          metalness: 0.15,
          emissive: emissiveColor,
          emissiveIntensity: emissiveInt,
        }});
      }}

      const mesh = new THREE.Mesh(sphereGeo, mat);
      mesh.scale.set(r, r, r);
      mesh.position.copy(pos);
      mesh.userData = a;

      if (a.virtual) {{
        ghostGroup.add(mesh);
      }} else {{
        atomGroup.add(mesh);
      }}
      atomMeshes.push(mesh);

      // Localized VB Spin Visual Properties (Orbital Halo Torus & Atmospheric Corona)
      if (a.spin === 'up' || a.spin === 'down') {{
        const isUp = (a.spin === 'up');
        const spinHex = isUp ? 0x38bdf8 : 0xfb923c;

        // 1. Luminous orbital halo ring encircling the atom sphere
        const ringGeo = new THREE.TorusGeometry(r * 1.35, r * 0.07, 16, 64);
        const ringMat = new THREE.MeshStandardMaterial({{
          color: spinHex,
          emissive: spinHex,
          emissiveIntensity: 0.55,
          roughness: 0.25,
          metalness: 0.7,
        }});
        const ringMesh = new THREE.Mesh(ringGeo, ringMat);
        ringMesh.position.copy(pos);
        ringMesh.rotation.x = Math.PI / 3;
        ringMesh.rotation.y = isUp ? Math.PI / 5 : -Math.PI / 5;
        spinGroup.add(ringMesh);
        spinRings.push(ringMesh);

        // 2. Concentric outer aura / corona shell
        const coronaGeo = new THREE.SphereGeometry(r * 1.18, 24, 24);
        const coronaMat = new THREE.MeshBasicMaterial({{
          color: spinHex,
          transparent: true,
          opacity: 0.22,
          blending: THREE.AdditiveBlending,
          side: THREE.BackSide,
          depthWrite: false,
        }});
        const coronaMesh = new THREE.Mesh(coronaGeo, coronaMat);
        coronaMesh.position.copy(pos);
        spinGroup.add(coronaMesh);
      }}

      // Fixed Atom Cages
      if (a.fixed) {{
        const cageGeo = new THREE.BoxGeometry(r * 2.6, r * 2.6, r * 2.6);
        const cageEdges = new THREE.EdgesGeometry(cageGeo);
        const cageMat = new THREE.LineBasicMaterial({{ color: 0x94a3b8, linewidth: 2 }});
        const cage = new THREE.LineSegments(cageEdges, cageMat);
        cage.position.copy(pos);
        cageGroup.add(cage);
      }}

      // Symmetry connector lines
      if (a.symmetry && a.symmetry.generator_idx !== null && a.symmetry.generator_idx !== undefined) {{
        const genAtom = atoms[a.symmetry.generator_idx];
        if (genAtom) {{
          const genPos = new THREE.Vector3(genAtom.x - cx, genAtom.y - cy, genAtom.z - cz);
          const points = [pos, genPos];
          const lineGeo = new THREE.BufferGeometry().setFromPoints(points);
          const lineMat = new THREE.LineDashedMaterial({{
            color: 0xfacc15,
            dashSize: 0.15,
            gapSize: 0.1,
          }});
          const line = new THREE.Line(lineGeo, lineMat);
          line.computeLineDistances();
          symmetryGroup.add(line);
        }}
      }}
    }});

    // Covalent Bonds
    MOL_DATA.bonds.forEach(([i, j]) => {{
      const p1 = new THREE.Vector3(atoms[i].x - cx, atoms[i].y - cy, atoms[i].z - cz);
      const p2 = new THREE.Vector3(atoms[j].x - cx, atoms[j].y - cy, atoms[j].z - cz);
      const dist = p1.distanceTo(p2);
      const dir = p2.clone().sub(p1).normalize();
      const mid = p1.clone().add(p2).multiplyScalar(0.5);

      const cylGeo = new THREE.CylinderGeometry(0.08, 0.08, dist, 16);
      const cylMat = new THREE.MeshStandardMaterial({{ color: 0x64748b, roughness: 0.5 }});
      const cyl = new THREE.Mesh(cylGeo, cylMat);

      cyl.position.copy(mid);
      cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      bondGroup.add(cyl);
    }});

    // Symmetry operations: Reflection planes and rotation axes
    const seenSymmetries = new Set();
    atoms.forEach(a => {{
      if (a.symmetry && !seenSymmetries.has(a.symmetry.ixyz + "_" + a.symmetry.isym)) {{
        seenSymmetries.add(a.symmetry.ixyz + "_" + a.symmetry.isym);
        const isym = a.symmetry.isym;
        const ixyz = a.symmetry.ixyz;

        // Reflection plane (ISYM=-1)
        if (isym === -1) {{
          const planeGeo = new THREE.CircleGeometry(5.0, 32);
          const planeMat = new THREE.MeshBasicMaterial({{
            color: 0x38bdf8,
            transparent: true,
            opacity: 0.12,
            side: THREE.DoubleSide,
            depthWrite: false,
          }});
          const plane = new THREE.Mesh(planeGeo, planeMat);
          if (ixyz === 1) {{
            // XY plane (normal Z)
            plane.position.set(0, 0, 0);
          }} else if (ixyz === 100) {{
            // YZ plane (normal X)
            plane.rotation.y = Math.PI / 2;
          }} else if (ixyz === 10) {{
            // XZ plane (normal Y)
            plane.rotation.x = Math.PI / 2;
          }}
          symmetryGroup.add(plane);
        }}
        // Rotation axis (ISYM > 0)
        else if (isym > 1) {{
          const axisGeo = new THREE.CylinderGeometry(0.04, 0.04, 12, 16);
          const axisMat = new THREE.MeshBasicMaterial({{ color: 0xfacc15 }});
          const axisMesh = new THREE.Mesh(axisGeo, axisMat);
          if (ixyz === 1) {{
            axisMesh.rotation.x = Math.PI / 2;
          }} else if (ixyz === 100) {{
            axisMesh.rotation.z = Math.PI / 2;
          }}
          symmetryGroup.add(axisMesh);
        }}
      }}
    }});

    // 3D Isosurface Meshes
    if (MOL_DATA.surfaces && MOL_DATA.surfaces.length > 0) {{
      MOL_DATA.surfaces.forEach(s => {{
        if (!s.vertices || s.vertices.length === 0 || !s.faces || s.faces.length === 0) return;

        const geom = new THREE.BufferGeometry();
        const posArray = new Float32Array(s.vertices.length * 3);
        for (let i = 0; i < s.vertices.length; i++) {{
          posArray[i * 3]     = s.vertices[i][0] - cx;
          posArray[i * 3 + 1] = s.vertices[i][1] - cy;
          posArray[i * 3 + 2] = s.vertices[i][2] - cz;
        }}
        geom.setAttribute('position', new THREE.BufferAttribute(posArray, 3));

        if (s.normals && s.normals.length === s.vertices.length) {{
          const normArray = new Float32Array(s.normals.length * 3);
          for (let i = 0; i < s.normals.length; i++) {{
            normArray[i * 3]     = s.normals[i][0];
            normArray[i * 3 + 1] = s.normals[i][1];
            normArray[i * 3 + 2] = s.normals[i][2];
          }}
          geom.setAttribute('normal', new THREE.BufferAttribute(normArray, 3));
        }} else {{
          geom.computeVertexNormals();
        }}

        const hasColors = (s.colors && s.colors.length === s.vertices.length * 3);
        if (hasColors) {{
          geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(s.colors), 3));
        }}

        const indexArray = new Uint32Array(s.faces.length * 3);
        for (let i = 0; i < s.faces.length; i++) {{
          indexArray[i * 3]     = s.faces[i][0];
          indexArray[i * 3 + 1] = s.faces[i][1];
          indexArray[i * 3 + 2] = s.faces[i][2];
        }}
        geom.setIndex(new THREE.BufferAttribute(indexArray, 1));

        const mat = new THREE.MeshStandardMaterial({{
          color: hasColors ? 0xffffff : (s.color || 0x38bdf8),
          vertexColors: hasColors,
          transparent: true,
          opacity: s.opacity ?? 0.35,
          wireframe: true,
          roughness: 0.35,
          metalness: 0.05,
          side: THREE.DoubleSide,
          depthWrite: false,
        }});

        const mesh = new THREE.Mesh(geom, mat);
        mesh.name = s.name;
        mesh.userData = {{ orbital_index: s.orbital_index }};
        if (s.visible === false) mesh.visible = false;
        surfaceGroup.add(mesh);
      }});
    }}

    // Initial camera position
    let maxDist = 3.0;
    atoms.forEach(a => {{
      const d = Math.sqrt((a.x - cx)**2 + (a.y - cy)**2 + (a.z - cz)**2);
      if (d > maxDist) maxDist = d;
    }});
    if (MOL_DATA.surfaces) {{
      MOL_DATA.surfaces.forEach(s => {{
        if (s.vertices && s.vertices.length > 0) {{
          for (let i = 0; i < s.vertices.length; i += 10) {{
            const d = Math.sqrt((s.vertices[i][0] - cx)**2 + (s.vertices[i][1] - cy)**2 + (s.vertices[i][2] - cz)**2);
            if (d > maxDist) maxDist = d;
          }}
        }}
      }});
    }}
    camera.position.set(maxDist * 2.2, maxDist * 1.8, maxDist * 2.5);
    camera.lookAt(0, 0, 0);

    // Interaction & Raycasting for Tooltip
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    window.addEventListener('mousemove', (e) => {{
      mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
      mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;

      raycaster.setFromCamera(mouse, camera);
      const intersects = raycaster.intersectObjects(atomMeshes);

      if (intersects.length > 0) {{
        const d = intersects[0].object.userData;
        tooltip.style.display = 'block';
        tooltip.style.left = (e.clientX + 14) + 'px';
        tooltip.style.top = (e.clientY + 14) + 'px';
        
        let symStr = 'None';
        if (d.symmetry) {{
          symStr = 'ISYM=' + d.symmetry.isym + ', IXYZ=' + d.symmetry.ixyz + ' (from Atom #' + d.symmetry.generator_idx + ')';
        }}

        let spinStr = d.spin.toUpperCase();
        if (d.spin === 'up') spinStr += ' (&uarr; Alpha-dominant, Cyan glow &amp; halo ring)';
        else if (d.spin === 'down') spinStr += ' (&darr; Beta-dominant, Orange glow &amp; halo ring, QFLIP=T)';

        tooltip.innerHTML = `
          <b>${{d.element}} #${{d.index + 1}}</b><br>
          <b>Coordinates (&Aring;):</b> ${{d.x.toFixed(4)}}, ${{d.y.toFixed(4)}}, ${{d.z.toFixed(4)}}<br>
          <b>Coordinates (Bohr):</b> ${{d.x_bohr.toFixed(4)}}, ${{d.y_bohr.toFixed(4)}}, ${{d.z_bohr.toFixed(4)}}<br>
          <b>Spin Channel:</b> ${{spinStr}}<br>
          <b>State:</b> ${{d.virtual ? 'Virtual (Ghost)' : 'Real'}}${{d.fixed ? ' | Fixed (Frozen)' : ''}}<br>
          <b>Symmetry:</b> ${{symStr}}
        `;
      }} else {{
        tooltip.style.display = 'none';
      }}
    }});

    function applyColorMode(mode) {{
      const spinActive = document.getElementById('toggle-spin').checked;
      atomMeshes.forEach(mesh => {{
        const a = mesh.userData;
        if (a.virtual) return;
        const isUp = (a.spin === 'up');
        const isDown = (a.spin === 'down');
        const hasSpin = isUp || isDown;

        if (mode === 'spin') {{
          if (isUp) {{
            mesh.material.color.setHex(0x38bdf8);
            mesh.material.emissive.setHex(0x0284c7);
            mesh.material.emissiveIntensity = 0.45;
          }} else if (isDown) {{
            mesh.material.color.setHex(0xfb923c);
            mesh.material.emissive.setHex(0xea580c);
            mesh.material.emissiveIntensity = 0.45;
          }} else {{
            mesh.material.color.setHex(0x64748b);
            mesh.material.emissive.setHex(0x000000);
            mesh.material.emissiveIntensity = 0.0;
          }}
        }} else if (mode === 'cpk') {{
          mesh.material.color.set(a.color);
          mesh.material.emissive.setHex(0x000000);
          mesh.material.emissiveIntensity = 0.0;
        }} else {{ // 'hybrid'
          mesh.material.color.set(a.color);
          if (spinActive && hasSpin) {{
            mesh.material.emissive.setHex(isUp ? 0x0284c7 : 0xea580c);
            mesh.material.emissiveIntensity = 0.45;
          }} else {{
            mesh.material.emissive.setHex(0x000000);
            mesh.material.emissiveIntensity = 0.0;
          }}
        }}
      }});
    }}

    // Controls listeners
    const elColorMode = document.getElementById('color-mode-select');
    if (elColorMode) elColorMode.addEventListener('change', (e) => applyColorMode(e.target.value));

    const elToggleSpin = document.getElementById('toggle-spin');
    if (elToggleSpin) elToggleSpin.addEventListener('change', (e) => {{
      spinGroup.visible = e.target.checked;
      if (elColorMode && elColorMode.value === 'hybrid') applyColorMode('hybrid');
    }});

    const elToggleBonds = document.getElementById('toggle-bonds');
    if (elToggleBonds) elToggleBonds.addEventListener('change', (e) => {{ bondGroup.visible = e.target.checked; }});

    const elToggleSymmetry = document.getElementById('toggle-symmetry');
    if (elToggleSymmetry) elToggleSymmetry.addEventListener('change', (e) => {{ symmetryGroup.visible = e.target.checked; }});

    const elToggleGhosts = document.getElementById('toggle-ghosts');
    if (elToggleGhosts) elToggleGhosts.addEventListener('change', (e) => {{ ghostGroup.visible = e.target.checked; }});

    const elToggleCages = document.getElementById('toggle-cages');
    if (elToggleCages) elToggleCages.addEventListener('change', (e) => {{ cageGroup.visible = e.target.checked; }});

    const elToggleSurfaces = document.getElementById('toggle-surfaces');
    if (elToggleSurfaces) elToggleSurfaces.addEventListener('change', (e) => {{ surfaceGroup.visible = e.target.checked; }});

    const elSurfaceOpacity = document.getElementById('surface-opacity');
    if (elSurfaceOpacity) elSurfaceOpacity.addEventListener('input', (e) => {{
      const val = parseFloat(e.target.value);
      surfaceGroup.traverse(child => {{
        if (child.isMesh && child.material) child.material.opacity = val;
      }});
    }});

    const elToggleWireframe = document.getElementById('toggle-wireframe');
    if (elToggleWireframe) elToggleWireframe.addEventListener('change', (e) => {{
      surfaceGroup.traverse(child => {{
        if (child.isMesh && child.material) child.material.wireframe = e.target.checked;
      }});
    }});

    document.querySelectorAll('.vb-orb-toggle').forEach(cb => {{
      cb.addEventListener('change', (e) => {{
        const idx = parseInt(e.target.getAttribute('data-orbital-idx'), 10);
        const show = e.target.checked;
        surfaceGroup.children.forEach(mesh => {{
          if (mesh.userData && mesh.userData.orbital_index === idx) {{
            mesh.visible = show;
          }}
        }});
      }});
    }});

    const elBtnReset = document.getElementById('btn-reset');
    if (elBtnReset) elBtnReset.addEventListener('click', () => {{
      camera.position.set(maxDist * 2.2, maxDist * 1.8, maxDist * 2.5);
      controls.target.set(0, 0, 0);
      controls.update();
    }});

    // Selection outline ring
    const selGeo = new THREE.TorusGeometry(1.0, 0.06, 16, 64);
    const selMat = new THREE.MeshBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.9 }});
    const selectionTorus = new THREE.Mesh(selGeo, selMat);
    selectionTorus.rotation.x = Math.PI / 2;
    selectionTorus.visible = false;
    scene.add(selectionTorus);

    // Interactive panel toggles
    const uiPanel = document.getElementById('ui-controls-panel');
    const legendBox = document.getElementById('legend-box');
    const btnToggleUi = document.getElementById('btn-toggle-ui');
    const btnToggleLegend = document.getElementById('btn-toggle-legend');
    const closeUiBtn = document.getElementById('close-ui-panel');
    const systemPanel = document.getElementById('system-panel');
    const atomPanel = document.getElementById('atom-panel');
    const btnToggleSys = document.getElementById('btn-toggle-system');
    const btnToggleAtom = document.getElementById('btn-toggle-atom');
    const closeSysBtn = document.getElementById('close-system-panel');
    const closeAtomBtn = document.getElementById('close-atom-panel');

    if (uiPanel && window.innerWidth < 720) {{
      uiPanel.classList.add('collapsed');
    }}
    if (legendBox && window.innerWidth < 560) {{
      legendBox.classList.add('collapsed');
    }}
    if (btnToggleUi && uiPanel) {{
      btnToggleUi.addEventListener('click', () => {{
        uiPanel.classList.toggle('collapsed');
      }});
    }}
    if (closeUiBtn && uiPanel) {{
      closeUiBtn.addEventListener('click', () => {{
        uiPanel.classList.add('collapsed');
      }});
    }}
    if (btnToggleLegend && legendBox) {{
      btnToggleLegend.addEventListener('click', () => {{
        legendBox.classList.toggle('collapsed');
      }});
    }}

    if (typeof ResizeObserver !== 'undefined' && container) {{
      const ro = new ResizeObserver(() => {{
        const w = getW(), h = getH();
        if (w > 0 && h > 0) {{
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }}
      }});
      ro.observe(container);
    }}

    if (btnToggleSys && systemPanel) {{
      btnToggleSys.addEventListener('click', () => {{
        systemPanel.style.display = (systemPanel.style.display === 'none' || !systemPanel.style.display) ? 'flex' : 'none';
      }});
    }}
    if (closeSysBtn && systemPanel) {{
      closeSysBtn.addEventListener('click', () => {{ systemPanel.style.display = 'none'; }});
    }}

    if (btnToggleAtom && atomPanel) {{
      btnToggleAtom.addEventListener('click', () => {{
        atomPanel.style.display = (atomPanel.style.display === 'none' || !atomPanel.style.display) ? 'flex' : 'none';
        if (atomPanel.style.display === 'flex' && selectedAtomIdx === -1 && MOL_DATA.atoms.length > 0) {{
          selectAtom(0);
        }}
      }});
    }}
    if (closeAtomBtn && atomPanel) {{
      closeAtomBtn.addEventListener('click', () => {{
        atomPanel.style.display = 'none';
        selectionTorus.visible = false;
      }});
    }}

    // Populate available basis options
    const sysDefaultBasis = document.getElementById('sys-default-basis');
    const atomBasisSelect = document.getElementById('atom-basis');
    if (sysDefaultBasis && MOL_DATA.available_bases) {{
      MOL_DATA.available_bases.forEach(b => {{
        const opt = document.createElement('option');
        opt.value = b;
        opt.textContent = b;
        if (b === (MOL_DATA.default_basis || 'DZ')) opt.selected = true;
        sysDefaultBasis.appendChild(opt);

        if (atomBasisSelect) {{
          const opt2 = document.createElement('option');
          opt2.value = b;
          opt2.textContent = b;
          atomBasisSelect.appendChild(opt2);
        }}
      }});
    }}

    // Populate atom select dropdown
    const atomSelect = document.getElementById('atom-select');
    function updateAtomSelectOptions() {{
      if (!atomSelect) return;
      atomSelect.innerHTML = '';
      MOL_DATA.atoms.forEach((a, idx) => {{
        const opt = document.createElement('option');
        opt.value = idx;
        opt.textContent = (a.id || (a.element + (idx+1))) + ' (' + a.element + ' #' + (idx+1) + ')';
        atomSelect.appendChild(opt);
      }});
    }}
    updateAtomSelectOptions();

    let selectedAtomIdx = -1;
    let coordUnits = 'bohr';
    const BOHR_TO_AA = 1.0 / 1.8897261245650618;
    const AA_TO_BOHR = 1.8897261245650618;

    function selectAtom(idx) {{
      if (idx < 0 || idx >= MOL_DATA.atoms.length) return;
      selectedAtomIdx = idx;
      if (atomSelect) atomSelect.value = idx;
      const a = MOL_DATA.atoms[idx];
      const mesh = atomMeshes[idx];

      selectionTorus.position.copy(mesh.position);
      const r = Math.max(0.35, a.radius * 0.45);
      selectionTorus.scale.set(r * 1.5, r * 1.5, r * 1.5);
      selectionTorus.visible = true;

      const elElem = document.getElementById('atom-elem');
      if (elElem) elElem.value = a.element;

      if (atomBasisSelect) atomBasisSelect.value = a.basis || '';

      updateEffectiveBasisBadge();
      updateCoordInputs();

      const spinVal = a.spin || 'none';
      document.querySelectorAll('.spin-btn').forEach(btn => {{
        btn.classList.toggle('active', btn.getAttribute('data-spin') === spinVal);
      }});

      const elVirt = document.getElementById('atom-virtual');
      if (elVirt) elVirt.checked = !!a.virtual;

      const elFix = document.getElementById('atom-fixed');
      if (elFix) elFix.checked = !!a.fixed;

      const elCharge = document.getElementById('atom-charge');
      if (elCharge) elCharge.value = a.charge || 0.0;

      const elSymInfo = document.getElementById('atom-sym-info');
      if (elSymInfo) {{
        if (a.equivalent_to) {{
          elSymInfo.style.display = 'block';
          elSymInfo.textContent = 'Equivalent to: ' + a.equivalent_to + (a.symmetry ? ' (ISYM=' + a.symmetry.isym + ')' : '');
        }} else if (a.symmetry) {{
          elSymInfo.style.display = 'block';
          elSymInfo.textContent = 'Symmetry: ISYM=' + a.symmetry.isym + ', IXYZ=' + a.symmetry.ixyz;
        }} else {{
          elSymInfo.style.display = 'none';
        }}
      }}
    }}

    function updateEffectiveBasisBadge() {{
      const badge = document.getElementById('atom-eff-basis-badge');
      if (!badge || selectedAtomIdx === -1) return;
      const a = MOL_DATA.atoms[selectedAtomIdx];
      const eff = a.basis || (MOL_DATA.control && MOL_DATA.control.default_basis) || MOL_DATA.default_basis || 'DZ';
      badge.textContent = 'Active: ' + eff;
    }}

    function updateCoordInputs() {{
      if (selectedAtomIdx === -1) return;
      const a = MOL_DATA.atoms[selectedAtomIdx];
      const inX = document.getElementById('atom-coord-x');
      const inY = document.getElementById('atom-coord-y');
      const inZ = document.getElementById('atom-coord-z');
      if (coordUnits === 'bohr') {{
        if (inX) inX.value = a.x_bohr.toFixed(4);
        if (inY) inY.value = a.y_bohr.toFixed(4);
        if (inZ) inZ.value = a.z_bohr.toFixed(4);
      }} else {{
        if (inX) inX.value = a.x.toFixed(4);
        if (inY) inY.value = a.y.toFixed(4);
        if (inZ) inZ.value = a.z.toFixed(4);
      }}
    }}

    if (atomSelect) {{
      atomSelect.addEventListener('change', (e) => {{
        selectAtom(parseInt(e.target.value, 10));
      }});
    }}

    const unitToggleBtn = document.getElementById('unit-toggle');
    if (unitToggleBtn) {{
      unitToggleBtn.addEventListener('click', () => {{
        coordUnits = (coordUnits === 'bohr') ? 'angstrom' : 'bohr';
        unitToggleBtn.textContent = 'Units: ' + (coordUnits === 'bohr' ? 'Bohr' : 'Å');
        updateCoordInputs();
      }});
    }}

    // Raycast on canvas click
    renderer.domElement.addEventListener('click', (e) => {{
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      const intersects = raycaster.intersectObjects(atomMeshes);
      if (intersects.length > 0) {{
        const d = intersects[0].object.userData;
        if (atomPanel) atomPanel.style.display = 'flex';
        selectAtom(d.index);
      }}
    }});

    function rebuildBonds() {{
      while (bondGroup.children.length > 0) {{
        bondGroup.remove(bondGroup.children[0]);
      }}
      MOL_DATA.bonds.forEach(([i, j]) => {{
        const p1 = atomMeshes[i].position;
        const p2 = atomMeshes[j].position;
        const dist = p1.distanceTo(p2);
        const dir = p2.clone().sub(p1).normalize();
        const mid = p1.clone().add(p2).multiplyScalar(0.5);

        const cylGeo = new THREE.CylinderGeometry(0.08, 0.08, dist, 16);
        const cylMat = new THREE.MeshStandardMaterial({{ color: 0x64748b, roughness: 0.5 }});
        const cyl = new THREE.Mesh(cylGeo, cylMat);
        cyl.position.copy(mid);
        cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
        bondGroup.add(cyl);
      }});
    }}

    function onAtomCoordChanged() {{
      if (selectedAtomIdx === -1) return;
      const a = MOL_DATA.atoms[selectedAtomIdx];
      const inX = parseFloat(document.getElementById('atom-coord-x').value) || 0;
      const inY = parseFloat(document.getElementById('atom-coord-y').value) || 0;
      const inZ = parseFloat(document.getElementById('atom-coord-z').value) || 0;

      if (coordUnits === 'bohr') {{
        a.x_bohr = inX; a.y_bohr = inY; a.z_bohr = inZ;
        a.x = inX * BOHR_TO_AA; a.y = inY * BOHR_TO_AA; a.z = inZ * BOHR_TO_AA;
      }} else {{
        a.x = inX; a.y = inY; a.z = inZ;
        a.x_bohr = inX * AA_TO_BOHR; a.y_bohr = inY * AA_TO_BOHR; a.z_bohr = inZ * AA_TO_BOHR;
      }}
      const newPos = new THREE.Vector3(a.x - cx, a.y - cy, a.z - cz);
      atomMeshes[selectedAtomIdx].position.copy(newPos);
      selectionTorus.position.copy(newPos);

      rebuildBonds();
    }}

    ['atom-coord-x', 'atom-coord-y', 'atom-coord-z'].forEach(id => {{
      const el = document.getElementById(id);
      if (el) el.addEventListener('input', onAtomCoordChanged);
    }});

    // Spin channel changes
    document.querySelectorAll('.spin-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        if (selectedAtomIdx === -1) return;
        const sVal = btn.getAttribute('data-spin');
        document.querySelectorAll('.spin-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        const a = MOL_DATA.atoms[selectedAtomIdx];
        a.spin = sVal;
        applyColorMode(document.getElementById('color-mode-select').value);

        let nUp = 0, nDown = 0;
        MOL_DATA.atoms.forEach(at => {{
          if (at.spin === 'up') nUp++;
          if (at.spin === 'down') nDown++;
        }});
        const badgeUp = document.getElementById('badge-stat-up');
        const valUp = document.getElementById('val-stat-up');
        const badgeDown = document.getElementById('badge-stat-down');
        const valDown = document.getElementById('val-stat-down');
        if (badgeUp && valUp) {{
          valUp.textContent = nUp;
          badgeUp.style.display = nUp > 0 ? 'inline-flex' : 'none';
        }}
        if (badgeDown && valDown) {{
          valDown.textContent = nDown;
          badgeDown.style.display = nDown > 0 ? 'inline-flex' : 'none';
        }}
      }});
    }});

    // Virtual flag
    const elAtomVirt = document.getElementById('atom-virtual');
    if (elAtomVirt) {{
      elAtomVirt.addEventListener('change', (e) => {{
        if (selectedAtomIdx === -1) return;
        const a = MOL_DATA.atoms[selectedAtomIdx];
        a.virtual = e.target.checked;
        const mesh = atomMeshes[selectedAtomIdx];
        if (a.virtual) {{
          mesh.material = new THREE.MeshStandardMaterial({{
            color: 0xc084fc, wireframe: true, transparent: true, opacity: 0.45
          }});
        }} else {{
          mesh.material = new THREE.MeshStandardMaterial({{
            color: a.color, roughness: 0.35, metalness: 0.15
          }});
          applyColorMode(document.getElementById('color-mode-select').value);
        }}
      }});
    }}

    // Fixed flag
    const elAtomFix = document.getElementById('atom-fixed');
    if (elAtomFix) {{
      elAtomFix.addEventListener('change', (e) => {{
        if (selectedAtomIdx === -1) return;
        MOL_DATA.atoms[selectedAtomIdx].fixed = e.target.checked;
      }});
    }}

    // Element symbol
    const elAtomElem = document.getElementById('atom-elem');
    if (elAtomElem) {{
      elAtomElem.addEventListener('change', (e) => {{
        if (selectedAtomIdx === -1) return;
        const a = MOL_DATA.atoms[selectedAtomIdx];
        a.element = e.target.value.trim().toUpperCase();
        updateAtomSelectOptions();
        if (atomSelect) atomSelect.value = selectedAtomIdx;
      }});
    }}

    // Atom basis override
    if (atomBasisSelect) {{
      atomBasisSelect.addEventListener('change', (e) => {{
        if (selectedAtomIdx === -1) return;
        MOL_DATA.atoms[selectedAtomIdx].basis = e.target.value || null;
        updateEffectiveBasisBadge();
      }});
    }}

    // System default basis
    if (sysDefaultBasis) {{
      sysDefaultBasis.addEventListener('change', (e) => {{
        if (!MOL_DATA.control) MOL_DATA.control = {{}};
        MOL_DATA.control.default_basis = e.target.value;
        MOL_DATA.default_basis = e.target.value;
        const bBadge = document.getElementById('badge-sys-basis');
        if (bBadge) bBadge.textContent = 'Basis: ' + e.target.value;
        updateEffectiveBasisBadge();
      }});
    }}

    // Damping slider labels
    const cdampInput = document.getElementById('sys-cdamp');
    const cdampVal = document.getElementById('sys-cdamp-val');
    if (cdampInput && cdampVal) {{
      cdampInput.addEventListener('input', (e) => {{
        cdampVal.textContent = parseFloat(e.target.value).toFixed(2);
        if (MOL_DATA.control) MOL_DATA.control.charge_damp = parseFloat(e.target.value);
      }});
    }}

    const vdampInput = document.getElementById('sys-vdamp');
    const vdampVal = document.getElementById('sys-vdamp-val');
    if (vdampInput && vdampVal) {{
      vdampInput.addEventListener('input', (e) => {{
        vdampVal.textContent = parseFloat(e.target.value).toFixed(2);
        if (MOL_DATA.control) MOL_DATA.control.potential_damp = parseFloat(e.target.value);
      }});
    }}

    // Other system control listeners
    const maxCycInput = document.getElementById('sys-max-cycles');
    if (maxCycInput) {{
      maxCycInput.addEventListener('change', (e) => {{
        if (MOL_DATA.control) MOL_DATA.control.max_cycles = parseInt(e.target.value, 10);
      }});
    }}
    const convInput = document.getElementById('sys-convergence');
    if (convInput) {{
      convInput.addEventListener('change', (e) => {{
        if (MOL_DATA.control) MOL_DATA.control.convergence = parseFloat(e.target.value);
      }});
    }}
    const spinUnresInput = document.getElementById('sys-spin-unrestricted');
    if (spinUnresInput) {{
      spinUnresInput.addEventListener('change', (e) => {{
        if (MOL_DATA.control) MOL_DATA.control.spin_unrestricted = e.target.checked;
      }});
    }}
    const exchInput = document.getElementById('sys-exchange');
    if (exchInput) {{
      exchInput.addEventListener('change', (e) => {{
        if (MOL_DATA.control) MOL_DATA.control.exchange_kernel = e.target.value;
      }});
    }}
    const dispInput = document.getElementById('sys-dispersion');
    if (dispInput) {{
      dispInput.addEventListener('change', (e) => {{
        if (MOL_DATA.control) MOL_DATA.control.use_dispersion = e.target.checked;
      }});
    }}

    // Deck Exporters (YAML and JSON)
    function exportDeck(format) {{
      const ctrl = Object.assign({{}}, MOL_DATA.control || {{}});
      if (sysDefaultBasis) ctrl.default_basis = sysDefaultBasis.value;

      const geom = MOL_DATA.atoms.map(a => {{
        const at = {{
          element: a.element,
          id: a.id,
          xyz: [
            parseFloat(a.x_bohr.toFixed(6)),
            parseFloat(a.y_bohr.toFixed(6)),
            parseFloat(a.z_bohr.toFixed(6))
          ]
        }};
        if (a.basis) at.basis = a.basis;
        if (a.spin && a.spin !== 'none') at.spin = a.spin;
        if (a.charge && Math.abs(a.charge) > 1e-5) at.charge = parseFloat(a.charge.toFixed(4));
        if (a.fixed) at.fixed = true;
        if (a.virtual) at.virtual = true;
        if (a.equivalent_to) at.equivalent_to = a.equivalent_to;
        if (a.symmetry) at.symmetry = a.symmetry;
        return at;
      }});

      const deck = {{
        title: MOL_DATA.title || "PHATPSY Calculation Deck",
        control: ctrl,
        geometry: geom
      }};

      let content = "";
      let mime = "text/plain";
      let filename = "deck.yaml";

      if (format === 'json') {{
        content = JSON.stringify(deck, null, 2);
        mime = "application/json";
        filename = "deck.json";
      }} else {{
        const lines = [];
        lines.push("title: " + JSON.stringify(deck.title));
        lines.push("control:");
        for (const k in deck.control) {{
          const val = deck.control[k];
          if (val !== undefined && val !== null) {{
            lines.push("  " + k + ": " + JSON.stringify(val));
          }}
        }}
        lines.push("geometry:");
        deck.geometry.forEach(at => {{
          lines.push("  - element: " + at.element);
          if (at.id) lines.push("    id: " + at.id);
          lines.push("    xyz: [" + at.xyz.join(", ") + "]");
          if (at.basis) lines.push("    basis: " + at.basis);
          if (at.spin) lines.push("    spin: " + at.spin);
          if (at.charge) lines.push("    charge: " + at.charge);
          if (at.fixed) lines.push("    fixed: true");
          if (at.virtual) lines.push("    virtual: true");
          if (at.equivalent_to) lines.push("    equivalent_to: " + at.equivalent_to);
        }});
        content = lines.join("\\n") + "\\n";
        filename = "deck.yaml";
      }}

      const blob = new Blob([content], {{ type: mime }});
      const url = URL.createObjectURL(blob);
      const aTag = document.createElement('a');
      aTag.href = url;
      aTag.download = filename;
      document.body.appendChild(aTag);
      aTag.click();
      document.body.removeChild(aTag);
      URL.revokeObjectURL(url);
    }}

    const btnExpYaml = document.getElementById('btn-export-yaml');
    if (btnExpYaml) btnExpYaml.addEventListener('click', () => exportDeck('yaml'));

    const btnExpJson = document.getElementById('btn-export-json');
    if (btnExpJson) btnExpJson.addEventListener('click', () => exportDeck('json'));

      function updateSize() {{
        const w = getW();
        const h = getH();
        if (w > 0 && h > 0) {{
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }}
      }}

      window.addEventListener('resize', updateSize);
      if (window.ResizeObserver) {{
        new ResizeObserver(updateSize).observe(container);
      }}

      // Animation Loop
      function animate() {{
        requestAnimationFrame(animate);
        if (renderer.domElement.width === 0 || renderer.domElement.height === 0) {{
          updateSize();
        }}
        if (spinGroup.visible) {{
          for (let i = 0; i < spinRings.length; i++) {{
            spinRings[i].rotation.z += 0.008;
          }}
        }}
        controls.update();
        renderer.render(scene, camera);
      }}
      animate();
    }}
  </script>
</body>
</html>
"""
    return html_template


def visualize_deck(
    deck_or_atoms: Any,
    output_path: Optional[Union[str, Path]] = None,
    auto_open: bool = False,
    isovalue: Optional[float] = None,
    property_grid: Optional[Any] = None,
    title: Optional[str] = None,
    edit_mode: bool = False,
) -> str:
    """
    Renders an interactive 3D WebGL visualization of the molecule, calculation deck, or volumetric grid.

    Args:
        deck_or_atoms: CalculationDeck, list of AtomConfig objects, or VolumetricGrid.
        output_path: Optional path to save the generated HTML file.
        auto_open: If True, opens the HTML file in the default web browser.
        isovalue: Optional isosurface contour value if visualizing a VolumetricGrid.
        property_grid: Optional property grid for vertex-color mapping (e.g. ESP).
        title: Optional custom visualization title.
        edit_mode: If True, opens the system controls and atom inspector panels on launch.

    Returns:
        The generated HTML content string.
    """
    html_content = generate_html(deck_or_atoms, title=title, isovalue=isovalue, property_grid=property_grid, edit_mode=edit_mode)

    if output_path:
        out_file = Path(output_path)
    elif auto_open:
        temp_dir = Path(tempfile.gettempdir())
        out_file = temp_dir / "phatpsy_molecule_view.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if auto_open:
            webbrowser.open(out_file.as_uri())

    return html_content


def visualize_grid(
    grid: Any,
    isovalue: Optional[float] = None,
    property_grid: Optional[Any] = None,
    output_path: Optional[Union[str, Path]] = None,
    auto_open: bool = False,
    title: Optional[str] = None,
) -> str:
    """
    Convenience helper to render an interactive 3D WebGL visualization of a VolumetricGrid.
    """
    return visualize_deck(
        grid,
        output_path=output_path,
        auto_open=auto_open,
        isovalue=isovalue,
        property_grid=property_grid,
        title=title,
    )


def show_deck(
    deck_or_atoms: Any,
    height: int = 600,
    isovalue: Optional[float] = None,
    property_grid: Optional[Any] = None,
    title: Optional[str] = None,
    edit_mode: bool = False,
):
    """
    Displays the 3D interactive viewer inline inside a Jupyter notebook.
    """
    try:
        import html
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            html_code = generate_html(deck_or_atoms, title=title, isovalue=isovalue, property_grid=property_grid, edit_mode=edit_mode)
            escaped_html = html.escape(html_code, quote=True)
            iframe_html = (
                f'<div style="width:100%; border-radius:8px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
                f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
                f'sandbox="allow-scripts allow-same-origin allow-popups" '
                f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
                f'</div>'
            )
            return HTML(iframe_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_deck() in Jupyter notebooks.")


def show_grid(
    grid: Any,
    isovalue: Optional[float] = None,
    property_grid: Optional[Any] = None,
    height: int = 600,
    title: Optional[str] = None,
):
    """
    Convenience helper to display a 3D volumetric isosurface inline inside a Jupyter notebook.
    """
    return show_deck(
        grid,
        height=height,
        isovalue=isovalue,
        property_grid=property_grid,
        title=title,
    )


def generate_pathway_visualization_data(neb_result: Any) -> Dict[str, Any]:
    """Extracts multi-frame pathway coordinates, bonds, and energies for 3D animation."""
    images = neb_result.images
    energies = neb_result.energies
    ts_idx = getattr(neb_result, "transition_state_index", int(np.argmax(energies)))
    e0 = energies[0]

    frames = []
    for i, deck in enumerate(images):
        frame_data = generate_visualization_data(deck)
        rel_kcal = (energies[i] - e0) * 627.509474
        frames.append({
            "index": i,
            "energy": round(float(energies[i]), 8),
            "rel_kcal": round(float(rel_kcal), 2),
            "is_ts": (i == ts_idx),
            "atoms": frame_data["atoms"],
            "bonds": frame_data["bonds"],
        })

    barrier_fwd = getattr(neb_result, "barrier_forward_kcal", (energies[ts_idx] - e0) * 627.509474)
    rxn_e = getattr(neb_result, "reaction_energy_kcal", (energies[-1] - e0) * 627.509474)

    return {
        "title": "NEB Reaction Pathway",
        "num_frames": len(frames),
        "ts_index": ts_idx,
        "barrier_fwd_kcal": round(float(barrier_fwd), 2),
        "reaction_e_kcal": round(float(rxn_e), 2),
        "frames": frames,
    }


def generate_pathway_html(neb_result: Any, title: Optional[str] = None) -> str:
    """Generates standalone HTML with interactive Three.js reaction pathway playback controls."""
    data = generate_pathway_visualization_data(neb_result)
    if title:
        data["title"] = title
    payload = json.dumps(data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{data['title']} - PHATPSY 3D Pathway</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
    }}
    #canvas-container {{
      width: 100%;
      height: 100%;
      position: absolute;
      top: 0;
      left: 0;
    }}
    .ui-panel {{
      position: absolute;
      top: 20px;
      left: 20px;
      background: rgba(15, 23, 42, 0.88);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 16px 20px;
      max-width: 380px;
      box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
      z-index: 100;
    }}
    .ui-panel h1 {{
      font-size: 1.15rem;
      font-weight: 700;
      color: #38bdf8;
      margin-bottom: 6px;
    }}
    .badge-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }}
    .badge {{
      font-size: 0.75rem;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 9999px;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }}
    .badge-blue {{ background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }}
    .badge-red {{ background: rgba(239, 68, 68, 0.2); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.4); }}
    .badge-green {{ background: rgba(16, 185, 129, 0.2); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.4); }}
    
    .timeline-panel {{
      position: absolute;
      bottom: 24px;
      left: 50%;
      transform: translateX(-50%);
      background: rgba(15, 23, 42, 0.90);
      backdrop-filter: blur(14px);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 14px;
      padding: 14px 24px;
      min-width: 480px;
      max-width: 90vw;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.6);
      display: flex;
      flex-direction: column;
      gap: 10px;
      z-index: 100;
    }}
    .timeline-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
      font-weight: 600;
    }}
    .timeline-controls {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .btn {{
      background: #1e293b;
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #f8fafc;
      font-size: 0.82rem;
      font-weight: 600;
      padding: 6px 14px;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .btn:hover {{ background: #334155; border-color: rgba(255, 255, 255, 0.3); }}
    .btn-primary {{ background: #2563eb; border-color: #3b82f6; }}
    .btn-primary:hover {{ background: #1d4ed8; }}
    .slider {{
      flex: 1;
      height: 6px;
      border-radius: 3px;
      background: #334155;
      outline: none;
      -webkit-appearance: none;
      cursor: pointer;
    }}
    .slider::-webkit-slider-thumb {{
      -webkit-appearance: none;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: #38bdf8;
      cursor: pointer;
      box-shadow: 0 0 8px rgba(56, 189, 248, 0.6);
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>

  <div class="ui-panel">
    <h1>{data['title']}</h1>
    <div class="badge-bar">
      <span class="badge badge-red">Ea: +{data['barrier_fwd_kcal']} kcal/mol</span>
      <span class="badge badge-blue">ΔE: {data['reaction_e_kcal']:+.2f} kcal/mol</span>
      <span class="badge badge-green">Images: {data['num_frames']}</span>
    </div>
  </div>

  <div class="timeline-panel">
    <div class="timeline-header">
      <span id="frame-label" style="color:#38bdf8;">Image 0 / {data['num_frames'] - 1} (Reactant)</span>
      <span id="energy-label" style="color:#94a3b8;">E = 0.000000 Hartree | ΔE = 0.00 kcal/mol</span>
    </div>
    <div class="timeline-controls">
      <button class="btn btn-primary" id="play-btn">▶ Play</button>
      <button class="btn" id="prev-btn">⏮</button>
      <input type="range" min="0" max="{data['num_frames'] - 1}" value="0" class="slider" id="frame-slider">
      <button class="btn" id="next-btn">⏭</button>
    </div>
  </div>

  <script>
    const data = {payload};
    const frames = data.frames;
    let currentFrameIdx = 0;
    let isPlaying = false;
    let playInterval = null;

    const container = document.getElementById("canvas-container");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0f172a);

    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambientLight);
    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.7);
    dirLight1.position.set(20, 30, 20);
    scene.add(dirLight1);
    const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.3);
    dirLight2.position.set(-20, -30, -20);
    scene.add(dirLight2);

    const sphereGeom = new THREE.SphereGeometry(1, 32, 32);
    const cylGeom = new THREE.CylinderGeometry(1, 1, 1, 16);

    const atomMeshes = [];
    const bondMeshes = [];
    const moleculeGroup = new THREE.Group();
    scene.add(moleculeGroup);

    // Build initial meshes using Frame 0
    const frame0 = frames[0];
    frame0.atoms.forEach(a => {{
      const mat = new THREE.MeshStandardMaterial({{
        color: new THREE.Color(a.color),
        roughness: 0.3,
        metalness: 0.2
      }});
      const mesh = new THREE.Mesh(sphereGeom, mat);
      mesh.scale.setScalar(a.radius * 0.7);
      mesh.position.set(a.x, a.y, a.z);
      moleculeGroup.add(mesh);
      atomMeshes.push(mesh);
    }});

    // Center camera on molecule bounding box
    const box = new THREE.Box3().setFromObject(moleculeGroup);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 4);
    camera.position.set(center.x, center.y, center.z + maxDim * 2.5);
    controls.target.copy(center);
    controls.update();

    function updateBonds(bondList) {{
      while (bondMeshes.length > 0) {{
        const b = bondMeshes.pop();
        moleculeGroup.remove(b);
      }}
      bondList.forEach(b => {{
        const m1 = atomMeshes[b.atom1];
        const m2 = atomMeshes[b.atom2];
        if (!m1 || !m2) return;
        const v1 = m1.position;
        const v2 = m2.position;
        const dist = v1.distanceTo(v2);
        const cylMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.4 }});
        const cyl = new THREE.Mesh(cylGeom, cylMat);
        cyl.scale.set(b.radius || 0.12, dist, b.radius || 0.12);
        cyl.position.copy(v1).add(v2).multiplyScalar(0.5);
        cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v2.clone().sub(v1).normalize());
        moleculeGroup.add(cyl);
        bondMeshes.push(cyl);
      }});
    }}

    function applyFrame(idx) {{
      currentFrameIdx = idx;
      const f = frames[idx];
      f.atoms.forEach((a, i) => {{
        if (atomMeshes[i]) {{
          atomMeshes[i].position.set(a.x, a.y, a.z);
        }}
      }});
      updateBonds(f.bonds);

      const frameLabel = document.getElementById("frame-label");
      const energyLabel = document.getElementById("energy-label");
      const slider = document.getElementById("frame-slider");
      slider.value = idx;

      let tag = "";
      if (idx === 0) tag = " (Reactant)";
      else if (idx === frames.length - 1) tag = " (Product)";
      else if (f.is_ts) tag = " (★ Transition State)";

      frameLabel.textContent = `Image ${{idx}} / ${{frames.length - 1}}${{tag}}`;
      frameLabel.style.color = f.is_ts ? "#ef4444" : (idx === 0 ? "#10b981" : "#38bdf8");
      energyLabel.textContent = `E = ${{f.energy.toFixed(6)}} Hartree | ΔE = ${{f.rel_kcal >= 0 ? "+" : ""}}${{f.rel_kcal.toFixed(2)}} kcal/mol`;
    }}

    applyFrame(0);

    const slider = document.getElementById("frame-slider");
    slider.addEventListener("input", (e) => applyFrame(parseInt(e.target.value)));

    const playBtn = document.getElementById("play-btn");
    playBtn.addEventListener("click", () => {{
      isPlaying = !isPlaying;
      playBtn.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
      if (isPlaying) {{
        playInterval = setInterval(() => {{
          let next = (currentFrameIdx + 1) % frames.length;
          applyFrame(next);
        }}, 400);
      }} else {{
        clearInterval(playInterval);
      }}
    }});

    document.getElementById("prev-btn").addEventListener("click", () => {{
      if (currentFrameIdx > 0) applyFrame(currentFrameIdx - 1);
    }});
    document.getElementById("next-btn").addEventListener("click", () => {{
      if (currentFrameIdx < frames.length - 1) applyFrame(currentFrameIdx + 1);
    }});

    window.addEventListener("resize", () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>
"""
    return html


def visualize_pathway(
    neb_result: Any,
    output_path: Optional[Union[str, Path]] = None,
    open_browser: bool = False,
    title: Optional[str] = None,
) -> str:
    """Renders standalone HTML with interactive 3D WebGL reaction pathway slider and playback."""
    html_content = generate_pathway_html(neb_result, title=title)
    if output_path:
        out_file = Path(output_path)
    elif open_browser:
        temp_dir = Path(tempfile.gettempdir())
        out_file = temp_dir / "phatpsy_reaction_pathway.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if open_browser:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_pathway(neb_result: Any, height: int = 550, title: Optional[str] = None):
    """Displays interactive 3D reaction pathway slider inside Jupyter notebooks."""
    try:
        import html
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            html_code = generate_pathway_html(neb_result, title=title)
            escaped_html = html.escape(html_code, quote=True)
            iframe_html = (
                f'<div style="width:100%; border-radius:8px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
                f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
                f'sandbox="allow-scripts allow-same-origin allow-popups" '
                f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
                f'</div>'
            )
            return HTML(iframe_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_pathway() in Jupyter notebooks.")


def generate_trajectory_visualization_data(md_result: Any) -> Dict[str, Any]:
    """Extracts multi-frame MD trajectory coordinates, bonds, energies, and temperatures for 3D animation."""
    trajectory = md_result.trajectory
    final_deck = md_result.final_deck
    atoms_template = getattr(final_deck, "geometry", None) or getattr(final_deck, "atoms", None) or []

    frames = []
    for s in trajectory:
        frame_atoms = copy.deepcopy(atoms_template)
        for i, pt in enumerate(s.coordinates):
            frame_atoms[i].xyz = pt
        adj = build_connectivity_graph(frame_atoms, tolerance=1.25)
        bonds = []
        for i in range(len(frame_atoms)):
            for j in adj[i]:
                if j > i:
                    bonds.append([i, j])

        atom_data = []
        for a in frame_atoms:
            atom_data.append({
                "element": a.element,
                "x": round(float(a.xyz[0]), 5),
                "y": round(float(a.xyz[1]), 5),
                "z": round(float(a.xyz[2]), 5),
                "spin": a.spin,
                "is_spin_up": a.is_spin_up,
                "is_spin_down": a.is_spin_down,
                "virtual": a.virtual,
                "fixed": a.fixed,
            })

        frames.append({
            "step": s.step,
            "time_fs": round(float(s.time_fs), 3),
            "potential_energy": round(float(s.potential_energy), 8),
            "kinetic_energy": round(float(s.kinetic_energy), 8),
            "total_energy": round(float(s.total_energy), 8),
            "temperature": round(float(s.temperature), 2),
            "virial_ratio": round(float(s.virial_ratio), 4),
            "atoms": atom_data,
            "bonds": bonds,
        })

    return {
        "title": f"BOMD Trajectory ({md_result.ensemble.upper()})",
        "ensemble": md_result.ensemble.upper(),
        "num_frames": len(frames),
        "time_step_fs": round(float(md_result.time_step_fs), 4),
        "total_time_fs": round(float(md_result.total_time_fs), 4),
        "avg_temperature": round(float(md_result.average_temperature), 2),
        "energy_drift_kcal": round(float(md_result.energy_drift * 627.509474), 4),
        "frames": frames,
    }


def generate_trajectory_html(md_result: Any, title: Optional[str] = None) -> str:
    """Generates standalone HTML with interactive Three.js molecular dynamics trajectory playback controls."""
    data = generate_trajectory_visualization_data(md_result)
    if title:
        data["title"] = title
    payload = json.dumps(data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{data['title']} - PHATPSY 3D Trajectory</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
    }}
    #canvas-container {{
      width: 100%;
      height: 100%;
      position: absolute;
      top: 0;
      left: 0;
    }}
    .ui-panel {{
      position: absolute;
      top: 20px;
      left: 20px;
      background: rgba(15, 23, 42, 0.88);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 16px 20px;
      max-width: 400px;
      box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
      z-index: 100;
    }}
    .ui-panel h1 {{
      font-size: 1.15rem;
      font-weight: 700;
      color: #38bdf8;
      margin-bottom: 6px;
    }}
    .badge-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }}
    .badge {{
      font-size: 0.75rem;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 9999px;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }}
    .badge-blue {{ background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }}
    .badge-orange {{ background: rgba(251, 146, 60, 0.2); color: #fb923c; border: 1px solid rgba(251, 146, 60, 0.4); }}
    .badge-green {{ background: rgba(52, 211, 153, 0.2); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.4); }}
    
    .timeline-panel {{
      position: absolute;
      bottom: 24px;
      left: 50%;
      transform: translateX(-50%);
      width: min(720px, calc(100vw - 40px));
      background: rgba(15, 23, 42, 0.90);
      backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 14px;
      padding: 14px 20px;
      box-shadow: 0 15px 35px -5px rgba(0, 0, 0, 0.6);
      z-index: 100;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .timeline-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
      font-weight: 600;
    }}
    .timeline-controls {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .btn {{
      background: #1e293b;
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #f8fafc;
      font-size: 0.82rem;
      font-weight: 600;
      padding: 6px 14px;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .btn:hover {{ background: #334155; border-color: rgba(255, 255, 255, 0.3); }}
    .btn-primary {{ background: #2563eb; border-color: #3b82f6; }}
    .btn-primary:hover {{ background: #1d4ed8; }}
    .slider {{
      flex: 1;
      height: 6px;
      border-radius: 3px;
      background: #334155;
      outline: none;
      -webkit-appearance: none;
      cursor: pointer;
    }}
    .slider::-webkit-slider-thumb {{
      -webkit-appearance: none;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: #38bdf8;
      cursor: pointer;
      box-shadow: 0 0 8px rgba(56, 189, 248, 0.6);
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>

  <div class="ui-panel">
    <h1>{data['title']}</h1>
    <div class="badge-bar">
      <span class="badge badge-orange">Avg T: {data['avg_temperature']} K</span>
      <span class="badge badge-blue">ΔE: {data['energy_drift_kcal']:+.3f} kcal/mol</span>
      <span class="badge badge-green">Steps: {data['num_frames'] - 1} ({data['total_time_fs']} fs)</span>
    </div>
  </div>

  <div class="timeline-panel">
    <div class="timeline-header">
      <span id="frame-label" style="color:#38bdf8;">Step 0 / {data['num_frames'] - 1} (t = 0.00 fs)</span>
      <span id="metrics-label" style="color:#94a3b8;">T = 0.0 K | E_tot = 0.000000 Ha</span>
    </div>
    <div class="timeline-controls">
      <button class="btn btn-primary" id="play-btn">▶ Play</button>
      <button class="btn" id="prev-btn">⏮</button>
      <input type="range" min="0" max="{data['num_frames'] - 1}" value="0" class="slider" id="frame-slider">
      <button class="btn" id="next-btn">⏭</button>
    </div>
  </div>

  <script>
    const data = {payload};
    const frames = data.frames;
    let currentFrameIdx = 0;
    let isPlaying = false;
    let playInterval = null;

    const container = document.getElementById("canvas-container");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0f172a);

    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.set(0, 0, 10);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;

    const ambLight = new THREE.AmbientLight(0xffffff, 0.7);
    scene.add(ambLight);
    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight1.position.set(10, 20, 15);
    scene.add(dirLight1);
    const dirLight2 = new THREE.DirectionalLight(0x38bdf8, 0.3);
    dirLight2.position.set(-10, -10, -10);
    scene.add(dirLight2);

    const moleculeGroup = new THREE.Group();
    scene.add(moleculeGroup);

    const sphereGeom = new THREE.SphereGeometry(1, 32, 32);
    const cylGeom = new THREE.CylinderGeometry(1, 1, 1, 16);

    const elemColors = {{
      "H": 0xf8fafc, "C": 0x475569, "N": 0x3b82f6, "O": 0xef4444, "F": 0x22c55e,
      "P": 0xf97316, "S": 0xeab308, "CL": 0x10b981, "NI": 0x10b981, "PT": 0xa855f7, "AG": 0xc084fc,
      "AU": 0xf59e0b, "FE": 0xe11d48, "CU": 0xd97706
    }};
    const elemRadii = {{
      "H": 0.35, "C": 0.65, "N": 0.60, "O": 0.58, "F": 0.55,
      "P": 0.75, "S": 0.75, "CL": 0.72, "NI": 0.85, "PT": 0.90, "AG": 0.90
    }};

    const atomMeshes = [];
    const bondMeshes = [];

    const f0 = frames[0];
    f0.atoms.forEach((a, idx) => {{
      const el = a.element.toUpperCase();
      const col = elemColors[el] || 0x38bdf8;
      const rad = elemRadii[el] || 0.65;
      const mat = new THREE.MeshStandardMaterial({{ color: col, roughness: 0.3, metalness: 0.2 }});
      const mesh = new THREE.Mesh(sphereGeom, mat);
      mesh.scale.set(rad, rad, rad);
      mesh.position.set(a.x, a.y, a.z);
      moleculeGroup.add(mesh);
      atomMeshes.push(mesh);
    }});

    const box = new THREE.Box3().setFromObject(moleculeGroup);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 2.0);
    camera.position.set(center.x, center.y, center.z + maxDim * 2.8);
    controls.target.copy(center);
    controls.update();

    function updateBonds(bondList) {{
      while (bondMeshes.length > 0) {{
        const b = bondMeshes.pop();
        moleculeGroup.remove(b);
      }}
      bondList.forEach(b => {{
        const idx1 = Array.isArray(b) ? b[0] : b.atom1;
        const idx2 = Array.isArray(b) ? b[1] : b.atom2;
        const m1 = atomMeshes[idx1];
        const m2 = atomMeshes[idx2];
        if (!m1 || !m2) return;
        const v1 = m1.position;
        const v2 = m2.position;
        const dist = v1.distanceTo(v2);
        const cylMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.4 }});
        const cyl = new THREE.Mesh(cylGeom, cylMat);
        cyl.scale.set(0.12, dist, 0.12);
        cyl.position.copy(v1).add(v2).multiplyScalar(0.5);
        cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v2.clone().sub(v1).normalize());
        moleculeGroup.add(cyl);
        bondMeshes.push(cyl);
      }});
    }}

    function applyFrame(idx) {{
      currentFrameIdx = idx;
      const f = frames[idx];
      f.atoms.forEach((a, i) => {{
        if (atomMeshes[i]) {{
          atomMeshes[i].position.set(a.x, a.y, a.z);
        }}
      }});
      updateBonds(f.bonds);

      const frameLabel = document.getElementById("frame-label");
      const metricsLabel = document.getElementById("metrics-label");
      const slider = document.getElementById("frame-slider");
      slider.value = idx;

      frameLabel.textContent = `Step ${{f.step}} / ${{frames.length - 1}} (t = ${{f.time_fs.toFixed(2)}} fs)`;
      metricsLabel.textContent = `T = ${{f.temperature.toFixed(1)}} K | E_tot = ${{f.total_energy.toFixed(6)}} Ha | -V/T = ${{f.virial_ratio.toFixed(3)}}`;
    }}

    applyFrame(0);

    const slider = document.getElementById("frame-slider");
    slider.addEventListener("input", (e) => applyFrame(parseInt(e.target.value)));

    const playBtn = document.getElementById("play-btn");
    playBtn.addEventListener("click", () => {{
      isPlaying = !isPlaying;
      playBtn.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
      if (isPlaying) {{
        playInterval = setInterval(() => {{
          let next = (currentFrameIdx + 1) % frames.length;
          applyFrame(next);
        }}, 80);
      }} else {{
        clearInterval(playInterval);
      }}
    }});

    document.getElementById("prev-btn").addEventListener("click", () => {{
      if (currentFrameIdx > 0) applyFrame(currentFrameIdx - 1);
    }});
    document.getElementById("next-btn").addEventListener("click", () => {{
      if (currentFrameIdx < frames.length - 1) applyFrame(currentFrameIdx + 1);
    }});

    window.addEventListener("resize", () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>
"""
    return html


def visualize_trajectory(
    md_result: Any,
    output_path: Optional[Union[str, Path]] = None,
    open_browser: bool = False,
    title: Optional[str] = None,
) -> str:
    """Renders standalone HTML with interactive 3D WebGL molecular dynamics trajectory player."""
    html_content = generate_trajectory_html(md_result, title=title)
    if output_path:
        out_file = Path(output_path)
    elif open_browser:
        temp_dir = Path(tempfile.gettempdir())
        out_file = temp_dir / "phatpsy_md_trajectory.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if open_browser:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_trajectory(md_result: Any, height: int = 550, title: Optional[str] = None):
    """Displays interactive 3D molecular dynamics trajectory player inside Jupyter notebooks."""
    try:
        import html
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            html_code = generate_trajectory_html(md_result, title=title)
            escaped_html = html.escape(html_code, quote=True)
            iframe_html = (
                f'<div style="width:100%; border-radius:8px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
                f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
                f'sandbox="allow-scripts allow-same-origin allow-popups" '
                f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
                f'</div>'
            )
            return HTML(iframe_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_trajectory() in Jupyter notebooks.")


# ==============================================================================
# Harmonic Vibrations & Normal Mode 3D WebGL Visualizer
# ==============================================================================

def generate_vibrations_visualization_data(vib_result: Any) -> Dict[str, Any]:
    """
    Serializes a VibrationResult into structured JSON data for 3D WebGL Three.js visualization.
    """
    res_dict = vib_result.to_dict() if hasattr(vib_result, "to_dict") else vib_result

    raw_atoms = res_dict.get("atoms", [])
    raw_modes = res_dict.get("modes", [])

    bohr_to_ang = 0.529177210903

    atoms_data = []
    coords_ang = []
    for idx, a in enumerate(raw_atoms):
        elem = a.get("element", "X").strip().upper()
        xyz_bohr = a.get("xyz", [0.0, 0.0, 0.0])
        xyz_ang = [round(float(c) * bohr_to_ang, 4) for c in xyz_bohr]
        coords_ang.append(xyz_ang)

        cov_r_bohr = get_covalent_radius_bohr(elem)
        radius_ang = max(0.25, round(cov_r_bohr * bohr_to_ang * 0.45, 3))

        atoms_data.append({
            "index": idx,
            "element": elem,
            "id": a.get("id", f"{elem}{idx + 1}"),
            "xyz": xyz_ang,
            "color": get_atom_color(elem),
            "radius": radius_ang,
            "mass": a.get("mass_amu", 12.0),
            "fixed": a.get("fixed", False),
            "virtual": a.get("virtual", False),
        })

    # Molecular bonds via covalent radii threshold
    bonds = []
    n_atoms = len(raw_atoms)
    for i in range(n_atoms):
        elem_i = raw_atoms[i].get("element", "X")
        r_i = get_covalent_radius_bohr(elem_i) * bohr_to_ang
        p_i = np.array(coords_ang[i])
        for j in range(i + 1, n_atoms):
            elem_j = raw_atoms[j].get("element", "X")
            r_j = get_covalent_radius_bohr(elem_j) * bohr_to_ang
            p_j = np.array(coords_ang[j])
            dist = float(np.linalg.norm(p_i - p_j))
            if 0.4 < dist < 1.25 * (r_i + r_j):
                bonds.append([i, j])

    # Convert normal modes displacements to Ångström
    modes_data = []
    for m in raw_modes:
        disp_bohr = m.get("displacements", [])
        disp_ang = [
            [round(float(c) * bohr_to_ang, 5) for c in atom_disp]
            for atom_disp in disp_bohr
        ]
        modes_data.append({
            "index": m.get("index", 1),
            "frequency_cm": round(float(m.get("frequency_cm", 0.0)), 2),
            "is_imaginary": bool(m.get("is_imaginary", False)),
            "reduced_mass_amu": round(float(m.get("reduced_mass_amu", 1.0)), 4),
            "force_constant_mdyne_a": round(float(m.get("force_constant_mdyne_a", 0.0)), 4),
            "is_tr_mode": bool(m.get("is_tr_mode", False)),
            "displacements": disp_ang,
        })

    return {
        "title": "PHATPSY 2.0 Normal Mode Vibrations",
        "num_atoms": n_atoms,
        "num_modes": len(modes_data),
        "num_imaginary": res_dict.get("num_imaginary", 0),
        "is_transition_state": res_dict.get("is_transition_state", False),
        "is_minimum": res_dict.get("is_minimum", True),
        "atoms": atoms_data,
        "bonds": bonds,
        "modes": modes_data,
        "thermochemistry": res_dict.get("thermochemistry"),
    }


def generate_vibrations_html(
    vib_result: Any,
    mode_index: Optional[int] = None,
    amplitude: float = 0.5,
    title: Optional[str] = None,
) -> str:
    """
    Renders standalone modern HTML with interactive 3D WebGL normal mode animation and vector cones.
    """
    data = generate_vibrations_visualization_data(vib_result)
    if title:
        data["title"] = title

    payload = json.dumps(data)

    # Initial default mode: first non-TR mode or mode_index
    default_mode_idx = 0
    if mode_index is not None:
        default_mode_idx = max(0, min(len(data["modes"]) - 1, mode_index - 1))
    else:
        # Find first genuine vibrational mode
        for idx, m in enumerate(data["modes"]):
            if not m.get("is_tr_mode", False):
                default_mode_idx = idx
                break

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{data['title']}</title>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
    }}
    #canvas-container {{ width: 100%; height: 100%; }}
    .ui-panel {{
      position: absolute;
      top: 16px;
      left: 16px;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 14px 18px;
      z-index: 10;
      max-width: 380px;
      box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }}
    .ui-panel h1 {{
      font-size: 1.05rem;
      font-weight: 700;
      margin-bottom: 6px;
      background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    .badge-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 3px 8px;
      border-radius: 6px;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.02em;
    }}
    .badge-green {{ background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }}
    .badge-red {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }}
    .badge-blue {{ background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }}
    .badge-purple {{ background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); }}

    .info-card {{
      position: absolute;
      top: 16px;
      right: 16px;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 14px 18px;
      z-index: 10;
      min-width: 260px;
      box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }}
    .info-card h2 {{
      font-size: 0.82rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94a3b8;
      margin-bottom: 8px;
    }}
    .metric-row {{
      display: flex;
      justify-content: space-between;
      margin-bottom: 5px;
      font-size: 0.82rem;
    }}
    .metric-label {{ color: #94a3b8; }}
    .metric-val {{ font-weight: 600; color: #f1f5f9; }}

    .controls-panel {{
      position: absolute;
      bottom: 20px;
      left: 50%;
      transform: translateX(-50%);
      background: rgba(15, 23, 42, 0.9);
      backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 16px;
      padding: 12px 20px;
      z-index: 10;
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-width: 580px;
      max-width: 90vw;
      box-shadow: 0 20px 35px -10px rgba(0, 0, 0, 0.7);
    }}
    .controls-row {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .select-dropdown {{
      background: #1e293b;
      color: #f8fafc;
      border: 1px solid rgba(255, 255, 255, 0.2);
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 0.82rem;
      font-weight: 600;
      outline: none;
      cursor: pointer;
      flex: 1;
    }}
    .select-dropdown:hover {{ border-color: #38bdf8; }}
    .btn {{
      background: #1e293b;
      color: #f8fafc;
      border: 1px solid rgba(255, 255, 255, 0.18);
      font-size: 0.82rem;
      font-weight: 600;
      padding: 6px 14px;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.15s ease;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .btn:hover {{ background: #334155; border-color: rgba(255, 255, 255, 0.3); }}
    .btn-primary {{ background: #2563eb; border-color: #3b82f6; }}
    .btn-primary:hover {{ background: #1d4ed8; }}
    .btn-active {{ background: #0284c7; border-color: #38bdf8; }}
    .slider {{
      flex: 1;
      height: 6px;
      border-radius: 3px;
      background: #334155;
      outline: none;
      -webkit-appearance: none;
      cursor: pointer;
    }}
    .slider::-webkit-slider-thumb {{
      -webkit-appearance: none;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: #38bdf8;
      cursor: pointer;
      box-shadow: 0 0 8px rgba(56, 189, 248, 0.6);
    }}
    .slider-label {{
      font-size: 0.75rem;
      color: #94a3b8;
      min-width: 95px;
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>

  <div class="ui-panel">
    <h1>{data['title']}</h1>
    <div class="badge-bar">
      <span class="badge badge-blue">{data['num_atoms']} Atoms</span>
      <span class="badge badge-purple">{data['num_modes']} Normal Modes</span>
      <span class="badge {'badge-green' if data['num_imaginary'] == 0 else 'badge-red'}">
        {data['num_imaginary']} Imaginary ({'Local Minimum' if data['num_imaginary'] == 0 else ('Transition State' if data['num_imaginary'] == 1 else 'Higher-Order Saddle')})
      </span>
    </div>
  </div>

  <div class="info-card">
    <h2>Active Mode Details</h2>
    <div class="metric-row">
      <span class="metric-label">Frequency:</span>
      <span class="metric-val" id="mode-freq" style="color:#38bdf8;">-- cm⁻¹</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Force Constant:</span>
      <span class="metric-val" id="mode-force">-- mDyne/Å</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Reduced Mass:</span>
      <span class="metric-val" id="mode-mass">-- amu</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Mode Character:</span>
      <span class="metric-val" id="mode-char" style="color:#4ade80;">--</span>
    </div>
  </div>

  <div class="controls-panel">
    <div class="controls-row">
      <label for="mode-select" style="font-size:0.8rem; font-weight:600; color:#94a3b8;">Normal Mode:</label>
      <select id="mode-select" class="select-dropdown"></select>
      <button class="btn btn-primary" id="play-btn">⏸ Pause</button>
      <button class="btn btn-active" id="vectors-btn">🏹 Vectors: ON</button>
    </div>
    <div class="controls-row">
      <span class="slider-label" id="amp-label">Amplitude: {amplitude:.2f} Å</span>
      <input type="range" min="0" max="150" value="{int(amplitude * 100)}" class="slider" id="amp-slider">
      <span class="slider-label" id="speed-label" style="min-width:70px; margin-left:10px;">Speed: 1.0x</span>
      <input type="range" min="20" max="300" value="100" class="slider" id="speed-slider">
    </div>
  </div>

  <script>
    const data = {payload};
    const atoms = data.atoms;
    const bonds = data.bonds;
    const modes = data.modes;

    let activeModeIdx = {default_mode_idx};
    let isPlaying = true;
    let showVectors = true;
    let amplitude = {amplitude};
    let speed = 1.0;
    let animPhase = 0.0;

    const container = document.getElementById("canvas-container");

    // Compute center of mass to center the molecule in view
    let comX = 0, comY = 0, comZ = 0;
    atoms.forEach(a => {{
      comX += a.xyz[0]; comY += a.xyz[1]; comZ += a.xyz[2];
    }});
    if (atoms.length > 0) {{
      comX /= atoms.length; comY /= atoms.length; comZ /= atoms.length;
    }}

    // UI elements & Mode selection
    const modeSelect = document.getElementById("mode-select");
    const modeFreq = document.getElementById("mode-freq");
    const modeForce = document.getElementById("mode-force");
    const modeMass = document.getElementById("mode-mass");
    const modeChar = document.getElementById("mode-char");

    modes.forEach((m, idx) => {{
      const opt = document.createElement("option");
      opt.value = idx;
      let label = `Mode ${{m.index}}: ${{m.frequency_cm.toFixed(1)}} cm⁻¹`;
      if (m.is_tr_mode) {{
        label += " (Translation/Rotation)";
      }} else if (m.is_imaginary) {{
        label += " (Imaginary / Saddle)";
      }}
      opt.textContent = label;
      if (idx === activeModeIdx) opt.selected = true;
      modeSelect.appendChild(opt);
    }});

    function updateModeCard() {{
      if (activeModeIdx < 0 || activeModeIdx >= modes.length) return;
      const m = modes[activeModeIdx];
      modeFreq.textContent = `${{m.frequency_cm.toFixed(2)}} cm⁻¹${{m.is_imaginary ? " (i)" : ""}}`;
      modeFreq.style.color = m.is_imaginary ? "#f87171" : "#38bdf8";

      modeForce.textContent = `${{m.force_constant_mdyne_a.toFixed(4)}} mDyne/Å`;
      modeMass.textContent = `${{m.reduced_mass_amu.toFixed(4)}} amu`;

      if (m.is_tr_mode) {{
        modeChar.textContent = "Translation / Rotation";
        modeChar.style.color = "#94a3b8";
      }} else if (m.is_imaginary) {{
        modeChar.textContent = "Transition State (Saddle Point)";
        modeChar.style.color = "#f87171";
      }} else {{
        modeChar.textContent = "Harmonic Vibration (Bound Minimum)";
        modeChar.style.color = "#4ade80";
      }}
    }}
    updateModeCard();

    let onStateChange = () => {{}};

    modeSelect.addEventListener("change", (e) => {{
      activeModeIdx = parseInt(e.target.value);
      animPhase = 0.0;
      updateModeCard();
      onStateChange();
    }});

    const playBtn = document.getElementById("play-btn");
    playBtn.addEventListener("click", () => {{
      isPlaying = !isPlaying;
      playBtn.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
      if (!isPlaying) animPhase = 0.0;
      onStateChange();
    }});

    const vectorsBtn = document.getElementById("vectors-btn");
    vectorsBtn.addEventListener("click", () => {{
      showVectors = !showVectors;
      vectorsBtn.textContent = `🏹 Vectors: ${{showVectors ? "ON" : "OFF"}}`;
      vectorsBtn.className = showVectors ? "btn btn-active" : "btn";
      onStateChange();
    }});

    const ampSlider = document.getElementById("amp-slider");
    const ampLabel = document.getElementById("amp-label");
    ampSlider.addEventListener("input", (e) => {{
      amplitude = parseFloat(e.target.value) / 100.0;
      ampLabel.textContent = `Amplitude: ${{amplitude.toFixed(2)}} Å`;
      onStateChange();
    }});

    const speedSlider = document.getElementById("speed-slider");
    const speedLabel = document.getElementById("speed-label");
    speedSlider.addEventListener("input", (e) => {{
      speed = parseFloat(e.target.value) / 100.0;
      speedLabel.textContent = `Speed: ${{speed.toFixed(1)}}x`;
    }});

    if (typeof THREE !== "undefined") {{
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0f172a);

      function getW() {{ return container.clientWidth || window.innerWidth || 800; }}
      function getH() {{ return container.clientHeight || window.innerHeight || 500; }}

      const camera = new THREE.PerspectiveCamera(45, (getW() / (getH() || 1)) || 1.6, 0.1, 1000);
      const renderer = new THREE.WebGLRenderer({{ antialias: true }});
      renderer.setSize(getW(), getH());
      renderer.setPixelRatio(window.devicePixelRatio || 1);
      container.appendChild(renderer.domElement);

      const controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.05;

      const ambLight = new THREE.AmbientLight(0xffffff, 0.65);
      scene.add(ambLight);
      const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.85);
      dirLight1.position.set(10, 20, 15);
      scene.add(dirLight1);
      const dirLight2 = new THREE.DirectionalLight(0x38bdf8, 0.35);
      dirLight2.position.set(-10, -10, -10);
      scene.add(dirLight2);

      const moleculeGroup = new THREE.Group();
      scene.add(moleculeGroup);
      const vectorsGroup = new THREE.Group();
      scene.add(vectorsGroup);

      const atomMeshes = [];
      const sphereGeo = new THREE.SphereGeometry(1, 32, 32);

      atoms.forEach(a => {{
        const mat = new THREE.MeshPhongMaterial({{
          color: new THREE.Color(a.color),
          shininess: 90,
          specular: 0x444444,
        }});
        const mesh = new THREE.Mesh(sphereGeo, mat);
        mesh.scale.set(a.radius, a.radius, a.radius);
        mesh.position.set(a.xyz[0] - comX, a.xyz[1] - comY, a.xyz[2] - comZ);
        moleculeGroup.add(mesh);
        atomMeshes.push(mesh);
      }});

      const bondMeshes = [];
      const cylGeo = new THREE.CylinderGeometry(0.1, 0.1, 1, 16);

      bonds.forEach(([i, j]) => {{
        const mat = new THREE.MeshPhongMaterial({{
          color: 0x94a3b8,
          shininess: 70,
          specular: 0x222222,
        }});
        const mesh = new THREE.Mesh(cylGeo, mat);
        moleculeGroup.add(mesh);
        bondMeshes.push({{ mesh, i, j }});
      }});

      function updateBonds() {{
        bondMeshes.forEach(b => {{
          const p1 = atomMeshes[b.i].position;
          const p2 = atomMeshes[b.j].position;
          const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
          const len = p1.distanceTo(p2);
          b.mesh.position.copy(mid);
          b.mesh.scale.set(1, len, 1);
          if (len > 1e-6) {{
            b.mesh.quaternion.setFromUnitVectors(
              new THREE.Vector3(0, 1, 0),
              new THREE.Vector3().subVectors(p2, p1).normalize()
            );
          }}
        }});
      }}

      let arrowHelpers = [];

      function rebuildVectorArrows() {{
        while (vectorsGroup.children.length > 0) {{
          vectorsGroup.remove(vectorsGroup.children[0]);
        }}
        arrowHelpers = [];
        if (!showVectors || activeModeIdx < 0 || activeModeIdx >= modes.length) return;
        const m = modes[activeModeIdx];
        const disps = m.displacements;
        atoms.forEach((a, idx) => {{
          const d = disps[idx];
          const dir = new THREE.Vector3(d[0], d[1], d[2]);
          const len = dir.length();
          if (len > 1e-4) {{
            dir.normalize();
            const arrowLen = Math.max(0.25, len * amplitude * 2.2);
            const arrowColor = m.is_imaginary ? 0xf87171 : 0xfacc15;
            const headLen = Math.min(arrowLen * 0.35, 0.35);
            const headWidth = headLen * 0.55;
            const arrow = new THREE.ArrowHelper(dir, atomMeshes[idx].position, arrowLen, arrowColor, headLen, headWidth);
            vectorsGroup.add(arrow);
            arrowHelpers.push({{ arrow, idx }});
          }}
        }});
      }}

      function updateVectorArrowPositions() {{
        arrowHelpers.forEach(item => {{
          item.arrow.position.copy(atomMeshes[item.idx].position);
        }});
      }}

      onStateChange = () => {{
        if (!isPlaying) {{
          atoms.forEach((a, idx) => {{
            atomMeshes[idx].position.set(a.xyz[0] - comX, a.xyz[1] - comY, a.xyz[2] - comZ);
          }});
          updateBonds();
        }}
        rebuildVectorArrows();
        updateVectorArrowPositions();
      }};

      updateBonds();
      rebuildVectorArrows();

      let maxDist = 1.0;
      atoms.forEach(a => {{
        const d = Math.hypot(a.xyz[0] - comX, a.xyz[1] - comY, a.xyz[2] - comZ);
        if (d > maxDist) maxDist = d;
      }});
      const camDist = Math.max(4.5, maxDist * 3.2);
      camera.position.set(camDist * 0.78, camDist * 0.42, camDist * 0.62);
      controls.update();

      function updateSize() {{
        const w = getW();
        const h = getH();
        if (w > 0 && h > 0) {{
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }}
      }}
      window.addEventListener("resize", updateSize);
      if (window.ResizeObserver) {{
        new ResizeObserver(updateSize).observe(container);
      }}

      function animate() {{
        requestAnimationFrame(animate);
        if (renderer.domElement.width === 0 || renderer.domElement.height === 0) updateSize();
        if (isPlaying && activeModeIdx >= 0 && activeModeIdx < modes.length) {{
          animPhase += 0.06 * speed;
          const sinFactor = Math.sin(animPhase);
          const disps = modes[activeModeIdx].displacements;
          atoms.forEach((a, idx) => {{
            const d = disps[idx];
            atomMeshes[idx].position.set(
              (a.xyz[0] - comX) + sinFactor * amplitude * d[0],
              (a.xyz[1] - comY) + sinFactor * amplitude * d[1],
              (a.xyz[2] - comZ) + sinFactor * amplitude * d[2]
            );
          }});
          updateBonds();
          updateVectorArrowPositions();
        }}
        controls.update();
        renderer.render(scene, camera);
      }}
      animate();
    }}
  </script>
</body>
</html>
"""
    return html


def visualize_vibrations(
    vib_result: Any,
    output_path: Optional[Union[str, Path]] = None,
    open_browser: bool = False,
    mode_index: Optional[int] = None,
    amplitude: float = 0.5,
    title: Optional[str] = None,
) -> str:
    """Renders standalone HTML with interactive 3D WebGL normal mode player."""
    html_content = generate_vibrations_html(vib_result, mode_index=mode_index, amplitude=amplitude, title=title)
    if output_path:
        out_file = Path(output_path)
    elif open_browser:
        temp_dir = Path(tempfile.gettempdir())
        out_file = temp_dir / "phatpsy_vibrations.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if open_browser:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_vibrations(
    vib_result: Any,
    mode_index: Optional[int] = None,
    amplitude: float = 0.5,
    height: int = 550,
    title: Optional[str] = None,
    in_browser: bool = False,
) -> Any:
    """Displays interactive 3D normal mode vibrational visualizer inside Jupyter notebooks."""
    if in_browser:
        visualize_vibrations(
            vib_result,
            open_browser=True,
            mode_index=mode_index,
            amplitude=amplitude,
            title=title,
        )
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
                from IPython.display import HTML
                return HTML(
                    '<div style="padding:10px 16px; background:rgba(56,189,248,0.12); '
                    'border:1px solid rgba(56,189,248,0.35); border-radius:6px; '
                    'color:#38bdf8; font-family:sans-serif; font-size:13px; display:inline-flex; align-items:center; gap:8px;">'
                    '<span>🌐</span> <span>Opened 3D normal mode visualizer in default web browser.</span>'
                    '</div>'
                )
        except ImportError:
            return "Opened 3D normal mode visualizer in default web browser."

    try:
        import uuid
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML

            data = generate_vibrations_visualization_data(vib_result)
            if title:
                data["title"] = title

            default_mode_idx = 0
            if mode_index is not None:
                default_mode_idx = max(0, min(len(data["modes"]) - 1, mode_index - 1))
            else:
                for idx, m in enumerate(data["modes"]):
                    if not m.get("is_tr_mode", False):
                        default_mode_idx = idx
                        break

            uid = f"phatpsy_vib_{uuid.uuid4().hex[:8]}"
            payload = json.dumps(data)

            inline_html = f"""
<div id="{uid}_root" style="position:relative; width:100%; height:{height}px; border-radius:12px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; color:#f8fafc; user-select:none;">
  <canvas id="{uid}_canvas" style="width:100%; height:100%; display:block; cursor:grab;"></canvas>

  <div style="position:absolute; top:14px; left:14px; background:rgba(15,23,42,0.86); backdrop-filter:blur(10px); border:1px solid rgba(255,255,255,0.12); border-radius:10px; padding:10px 14px; z-index:10; max-width:360px;">
    <div style="font-size:0.95rem; font-weight:700; color:#38bdf8; margin-bottom:6px;">{data['title']}</div>
    <div style="display:flex; flex-wrap:wrap; gap:6px;">
      <span style="padding:2px 8px; border-radius:6px; font-size:0.72rem; font-weight:600; background:rgba(56,189,248,0.2); color:#38bdf8; border:1px solid rgba(56,189,248,0.4);">{data['num_atoms']} Atoms</span>
      <span style="padding:2px 8px; border-radius:6px; font-size:0.72rem; font-weight:600; background:rgba(168,85,247,0.2); color:#c084fc; border:1px solid rgba(168,85,247,0.4);">{data['num_modes']} Modes</span>
      <span style="padding:2px 8px; border-radius:6px; font-size:0.72rem; font-weight:600; {'background:rgba(34,197,94,0.2); color:#4ade80; border:1px solid rgba(34,197,94,0.4);' if data['num_imaginary'] == 0 else 'background:rgba(239,68,68,0.2); color:#f87171; border:1px solid rgba(239,68,68,0.4);'}">
        {data['num_imaginary']} Imaginary ({'Local Minimum' if data['num_imaginary'] == 0 else 'Saddle Point'})
      </span>
    </div>
  </div>

  <div style="position:absolute; top:14px; right:14px; background:rgba(15,23,42,0.86); backdrop-filter:blur(10px); border:1px solid rgba(255,255,255,0.12); border-radius:10px; padding:10px 14px; z-index:10; min-width:230px; font-size:0.8rem;">
    <div style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.05em; color:#94a3b8; margin-bottom:6px; font-weight:700;">Active Mode Details</div>
    <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#94a3b8;">Frequency:</span><span id="{uid}_freq" style="font-weight:700; color:#38bdf8;">--</span></div>
    <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#94a3b8;">Force Constant:</span><span id="{uid}_force" style="font-weight:600;">--</span></div>
    <div style="display:flex; justify-content:space-between; margin-bottom:4px;"><span style="color:#94a3b8;">Reduced Mass:</span><span id="{uid}_mass" style="font-weight:600;">--</span></div>
    <div style="display:flex; justify-content:space-between;"><span style="color:#94a3b8;">Character:</span><span id="{uid}_char" style="font-weight:600; color:#4ade80;">--</span></div>
  </div>

  <div style="position:absolute; bottom:14px; left:50%; transform:translateX(-50%); background:rgba(15,23,42,0.92); backdrop-filter:blur(12px); border:1px solid rgba(255,255,255,0.15); border-radius:12px; padding:10px 16px; z-index:10; display:flex; flex-direction:column; gap:8px; width:min(580px, 94%);">
    <div style="display:flex; align-items:center; gap:10px;">
      <label style="font-size:0.78rem; font-weight:600; color:#94a3b8; white-space:nowrap;">Mode:</label>
      <select id="{uid}_select" style="flex:1; background:#1e293b; color:#f8fafc; border:1px solid rgba(255,255,255,0.2); border-radius:6px; padding:5px 10px; font-size:0.8rem; font-weight:600; cursor:pointer;"></select>
      <button id="{uid}_play" style="background:#2563eb; color:#f8fafc; border:1px solid #3b82f6; border-radius:6px; padding:5px 12px; font-size:0.8rem; font-weight:600; cursor:pointer;">⏸ Pause</button>
      <button id="{uid}_vec" style="background:#0284c7; color:#f8fafc; border:1px solid #38bdf8; border-radius:6px; padding:5px 12px; font-size:0.8rem; font-weight:600; cursor:pointer;">🏹 Vectors: ON</button>
    </div>
    <div style="display:flex; align-items:center; gap:10px;">
      <span id="{uid}_amp_lbl" style="font-size:0.74rem; color:#94a3b8; min-width:105px;">Amplitude: {amplitude:.2f} Å</span>
      <input id="{uid}_amp" type="range" min="0" max="150" value="{int(amplitude * 100)}" style="flex:1; cursor:pointer;">
      <span id="{uid}_spd_lbl" style="font-size:0.74rem; color:#94a3b8; min-width:75px; margin-left:6px;">Speed: 1.0x</span>
      <input id="{uid}_spd" type="range" min="20" max="300" value="100" style="flex:1; cursor:pointer;">
    </div>
  </div>
</div>

<script>
(function() {{
  const data = {payload};
  const atoms = data.atoms || [];
  const bonds = data.bonds || [];
  const modes = data.modes || [];

  let activeModeIdx = {default_mode_idx};
  let isPlaying = true;
  let showVectors = true;
  let amplitude = {amplitude};
  let speed = 1.0;
  let animPhase = 0.0;

  // Camera orbit angles & zoom for 3D projection
  let rotY = -0.65;
  let rotX = 0.25;
  let zoom = 1.0;

  let comX = 0, comY = 0, comZ = 0;
  atoms.forEach(a => {{ comX += a.xyz[0]; comY += a.xyz[1]; comZ += a.xyz[2]; }});
  if (atoms.length > 0) {{ comX /= atoms.length; comY /= atoms.length; comZ /= atoms.length; }}

  let maxSpan = 1.2;
  atoms.forEach(a => {{
    const d = Math.hypot(a.xyz[0] - comX, a.xyz[1] - comY, a.xyz[2] - comZ);
    if (d > maxSpan) maxSpan = d;
  }});

  const sel = document.getElementById("{uid}_select");
  const elFreq = document.getElementById("{uid}_freq");
  const elForce = document.getElementById("{uid}_force");
  const elMass = document.getElementById("{uid}_mass");
  const elChar = document.getElementById("{uid}_char");

  modes.forEach((m, idx) => {{
    const opt = document.createElement("option");
    opt.value = idx;
    let label = "Mode " + m.index + ": " + m.frequency_cm.toFixed(1) + " cm⁻¹";
    if (m.is_tr_mode) label += " (Trans/Rot)";
    else if (m.is_imaginary) label += " (Imaginary)";
    opt.textContent = label;
    if (idx === activeModeIdx) opt.selected = true;
    sel.appendChild(opt);
  }});

  function updateCard() {{
    if (activeModeIdx < 0 || activeModeIdx >= modes.length) return;
    const m = modes[activeModeIdx];
    elFreq.textContent = m.frequency_cm.toFixed(2) + " cm⁻¹" + (m.is_imaginary ? " (i)" : "");
    elFreq.style.color = m.is_imaginary ? "#f87171" : "#38bdf8";
    elForce.textContent = m.force_constant_mdyne_a.toFixed(4) + " mDyne/Å";
    elMass.textContent = m.reduced_mass_amu.toFixed(4) + " amu";
    if (m.is_tr_mode) {{
      elChar.textContent = "Translation / Rotation";
      elChar.style.color = "#94a3b8";
    }} else if (m.is_imaginary) {{
      elChar.textContent = "Transition State (Saddle)";
      elChar.style.color = "#f87171";
    }} else {{
      elChar.textContent = "Harmonic Vibration";
      elChar.style.color = "#4ade80";
    }}
  }}
  updateCard();

  sel.addEventListener("change", e => {{
    activeModeIdx = parseInt(e.target.value, 10);
    animPhase = 0.0;
    updateCard();
  }});

  const playBtn = document.getElementById("{uid}_play");
  playBtn.addEventListener("click", () => {{
    isPlaying = !isPlaying;
    playBtn.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
    if (!isPlaying) animPhase = 0.0;
  }});

  const vecBtn = document.getElementById("{uid}_vec");
  vecBtn.addEventListener("click", () => {{
    showVectors = !showVectors;
    vecBtn.textContent = "🏹 Vectors: " + (showVectors ? "ON" : "OFF");
    vecBtn.style.background = showVectors ? "#0284c7" : "#1e293b";
  }});

  const ampInput = document.getElementById("{uid}_amp");
  const ampLbl = document.getElementById("{uid}_amp_lbl");
  ampInput.addEventListener("input", e => {{
    amplitude = parseFloat(e.target.value) / 100.0;
    ampLbl.textContent = "Amplitude: " + amplitude.toFixed(2) + " Å";
  }});

  const spdInput = document.getElementById("{uid}_spd");
  const spdLbl = document.getElementById("{uid}_spd_lbl");
  spdInput.addEventListener("input", e => {{
    speed = parseFloat(e.target.value) / 100.0;
    spdLbl.textContent = "Speed: " + speed.toFixed(1) + "x";
  }});

  const canvas = document.getElementById("{uid}_canvas");
  const ctx = canvas.getContext("2d");

  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.style.cursor = "grabbing"; }});
  window.addEventListener("mouseup", () => {{ dragging = false; canvas.style.cursor = "grab"; }});
  window.addEventListener("mousemove", e => {{
    if (!dragging) return;
    rotY += (e.clientX - lastX) * 0.008;
    rotX = Math.max(-1.4, Math.min(1.4, rotX + (e.clientY - lastY) * 0.008));
    lastX = e.clientX;
    lastY = e.clientY;
  }});
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    zoom = Math.max(0.4, Math.min(2.8, zoom * (e.deltaY < 0 ? 1.08 : 0.92)));
  }}, {{ passive: false }});

  function project(x, y, z, w, h) {{
    const cy = Math.cos(rotY), sy = Math.sin(rotY);
    const cx = Math.cos(rotX), sx = Math.sin(rotX);
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const y2 = y * cx - z1 * sx;
    const z2 = y * sx + z1 * cx;
    const fov = Math.min(w, h) * 0.85 * zoom / Math.max(1.1, maxSpan);
    const camD = Math.max(4.5, maxSpan * 3.2);
    const scale = fov / Math.max(0.5, camD - z2 * 0.35);
    return {{ sx: w * 0.5 + x1 * scale, sy: h * 0.46 - y2 * scale, z: z2, scale: scale }};
  }}

  function renderFrame() {{
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 700;
    const h = canvas.clientHeight || {height};
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {{
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }}
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    if (isPlaying && activeModeIdx >= 0 && activeModeIdx < modes.length) {{
      animPhase += 0.06 * speed;
    }}
    const sinF = isPlaying ? Math.sin(animPhase) : 0.0;
    const m = (activeModeIdx >= 0 && activeModeIdx < modes.length) ? modes[activeModeIdx] : null;
    const disps = m ? m.displacements : [];

    const curPos = atoms.map((a, idx) => {{
      const d = disps[idx] || [0, 0, 0];
      return [
        (a.xyz[0] - comX) + sinF * amplitude * d[0],
        (a.xyz[1] - comY) + sinF * amplitude * d[1],
        (a.xyz[2] - comZ) + sinF * amplitude * d[2]
      ];
    }});

    const proj = curPos.map(p => project(p[0], p[1], p[2], w, h));

    // Draw bonds back-to-front
    bonds.forEach(([i, j]) => {{
      const p1 = proj[i], p2 = proj[j];
      const grad = ctx.createLinearGradient(p1.sx, p1.sy, p2.sx, p2.sy);
      grad.addColorStop(0, "#64748b");
      grad.addColorStop(0.5, "#cbd5e1");
      grad.addColorStop(1, "#64748b");
      ctx.strokeStyle = grad;
      ctx.lineWidth = Math.max(4, 0.14 * 0.5 * (p1.scale + p2.scale));
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      ctx.stroke();
    }});

    // Sort atoms by depth (back-to-front)
    const order = atoms.map((_, i) => i).sort((a, b) => proj[a].z - proj[b].z);
    order.forEach(idx => {{
      const a = atoms[idx];
      const p = proj[idx];
      const r = Math.max(10, a.radius * p.scale * 0.95);

      // 3D sphere shading
      const grad = ctx.createRadialGradient(p.sx - r * 0.32, p.sy - r * 0.32, r * 0.08, p.sx, p.sy, r);
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(0.28, a.color || "#3050F8");
      grad.addColorStop(1, "#090d16");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
      ctx.fill();

      // Atom label
      ctx.fillStyle = "#f8fafc";
      ctx.font = "600 12px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(a.id || a.element, p.sx, p.sy);

      // Displacement vector arrow
      if (showVectors && disps[idx]) {{
        const d = disps[idx];
        const dLen = Math.hypot(d[0], d[1], d[2]);
        if (dLen > 1e-4) {{
          const scaleVec = Math.max(0.35, amplitude * 1.45);
          const tip3d = [
            curPos[idx][0] + (d[0] / dLen) * scaleVec,
            curPos[idx][1] + (d[1] / dLen) * scaleVec,
            curPos[idx][2] + (d[2] / dLen) * scaleVec
          ];
          const pTip = project(tip3d[0], tip3d[1], tip3d[2], w, h);
          const dx = pTip.sx - p.sx, dy = pTip.sy - p.sy;
          const screenLen = Math.hypot(dx, dy);
          if (screenLen > 4) {{
            const ux = dx / screenLen, uy = dy / screenLen;
            const startX = p.sx + ux * (r * 0.55);
            const startY = p.sy + uy * (r * 0.55);
            const col = (m && m.is_imaginary) ? "#f87171" : "#facc15";
            ctx.strokeStyle = col;
            ctx.fillStyle = col;
            ctx.lineWidth = 2.6;
            ctx.beginPath();
            ctx.moveTo(startX, startY);
            ctx.lineTo(pTip.sx, pTip.sy);
            ctx.stroke();

            const head = Math.min(11, screenLen * 0.35);
            ctx.beginPath();
            ctx.moveTo(pTip.sx, pTip.sy);
            ctx.lineTo(pTip.sx - ux * head - uy * head * 0.55, pTip.sy - uy * head + ux * head * 0.55);
            ctx.lineTo(pTip.sx - ux * head + uy * head * 0.55, pTip.sy - uy * head - ux * head * 0.55);
            ctx.closePath();
            ctx.fill();
          }}
        }}
      }}
    }});

    requestAnimationFrame(renderFrame);
  }}
  requestAnimationFrame(renderFrame);
}})();
</script>
"""
            return HTML(inline_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_vibrations() in Jupyter notebooks.")


# ==============================================================================
# Intrinsic Reaction Coordinate (IRC) 3D Pathway Visualizer
# ==============================================================================

def generate_irc_visualization_data(irc_result: Any) -> Dict[str, Any]:
    """Extracts multi-frame IRC coordinates, bonds, energies, and barrier data for 3D animation."""
    points = irc_result.points
    ts_energy = float(irc_result.ts_energy)

    frames = []
    for i, pt in enumerate(points):
        atom_list = [
            AtomConfig(
                element=a["element"],
                xyz=a["xyz"],
                fixed=a.get("fixed", False),
                virtual=a.get("virtual", False),
                spin=a.get("spin", "up"),
            )
            for a in pt.geometry
        ]
        calc_net_spin = sum(1 for at in atom_list if at.spin == "up") - sum(1 for at in atom_list if at.spin == "down")
        deck_mock = CalculationDeck(geometry=atom_list, net_spin=calc_net_spin)
        frame_vis = generate_visualization_data(deck_mock)

        frames.append({
            "index": i,
            "step": pt.step,
            "direction": pt.direction,
            "s": round(float(pt.s), 4),
            "energy": round(float(pt.energy), 8),
            "rel_kcal": round(float(pt.delta_energy_kcal), 2),
            "is_ts": (pt.direction == "ts"),
            "atoms": frame_vis["atoms"],
            "bonds": frame_vis["bonds"],
        })

    return {
        "title": "Intrinsic Reaction Coordinate (IRC) Pathway",
        "num_frames": len(frames),
        "ts_energy": round(ts_energy, 8),
        "barrier_fwd_kcal": round(float(irc_result.barrier_forward_kcal), 2),
        "barrier_rev_kcal": round(float(irc_result.barrier_reverse_kcal), 2),
        "reaction_e_kcal": round(float(irc_result.reaction_energy_kcal), 2),
        "frames": frames,
    }


def generate_irc_html(
    irc_result: Any,
    title: Optional[str] = None,
    reactant_label: str = "Reactant Minimum",
    ts_label: str = "Transition State (s=0)",
    product_label: str = "Product Minimum",
) -> str:
    """Generates standalone HTML with interactive Three.js IRC pathway playback controls."""
    import html as _html

    data = generate_irc_visualization_data(irc_result)
    if title:
        data["title"] = title
    payload = json.dumps(data)
    safe_title = _html.escape(str(data.get("title", "PHATPSY 2.0 IRC Visualizer")))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{safe_title}</title>
  <style>
    body {{
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: radial-gradient(circle at 50% 50%, #1e293b 0%, #0f172a 100%);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f8fafc;
      user-select: none;
    }}
    #canvas-container {{
      width: 100vw;
      height: 100vh;
      display: block;
    }}
    .hud-panel {{
      position: absolute;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
      pointer-events: auto;
    }}
    #top-left-hud {{
      top: 16px;
      left: 16px;
      max-width: 320px;
    }}
    #bottom-control-bar {{
      bottom: 24px;
      left: 50%;
      transform: translateX(-50%);
      display: flex;
      flex-direction: column;
      gap: 12px;
      width: 80%;
      max-width: 720px;
      padding: 12px 20px;
    }}
    .title-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      font-size: 10px;
      font-weight: 700;
      border-radius: 9999px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .badge-fwd {{ background: rgba(59, 130, 246, 0.25); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }}
    .badge-rev {{ background: rgba(168, 85, 247, 0.25); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); }}
    .badge-ts  {{ background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }}
    .metric-row {{
      display: flex;
      justify-content: space-between;
      margin: 4px 0;
      font-size: 13px;
      color: #94a3b8;
    }}
    .metric-val {{
      color: #f1f5f9;
      font-weight: 600;
      font-family: monospace;
    }}
    .controls-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }}
    .btn-group {{
      display: flex;
      gap: 8px;
    }}
    button {{
      background: #334155;
      color: #f8fafc;
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 6px;
      padding: 6px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    button:hover {{
      background: #475569;
      border-color: rgba(255, 255, 255, 0.3);
    }}
    button.primary {{
      background: #2563eb;
      border-color: #3b82f6;
    }}
    button.primary:hover {{
      background: #1d4ed8;
    }}
    .slider-container {{
      flex-grow: 1;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    input[type=range] {{
      width: 100%;
      accent-color: #3b82f6;
      cursor: pointer;
    }}
    .slider-labels {{
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: #64748b;
      font-family: monospace;
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>

  <div id="top-left-hud" class="hud-panel">
    <div class="title-row">
      <span style="font-size:14px; font-weight:700;">IRC Pathway</span>
      <span id="state-badge" class="badge badge-ts">TS</span>
    </div>
    <div class="metric-row">
      <span>Point / Frame:</span>
      <span id="frame-val" class="metric-val">1 / {data['num_frames']}</span>
    </div>
    <div class="metric-row">
      <span>Reaction Coord (s):</span>
      <span id="s-val" class="metric-val">0.0000</span>
    </div>
    <div class="metric-row">
      <span>Total Energy:</span>
      <span id="energy-val" class="metric-val">{data['ts_energy']:.6f} Ha</span>
    </div>
    <div class="metric-row">
      <span>Relative Energy:</span>
      <span id="rel-kcal-val" class="metric-val">0.00 kcal/mol</span>
    </div>
    <hr style="border:0; border-top:1px solid rgba(255,255,255,0.08); margin:8px 0;">
    <div class="metric-row">
      <span>Forward Barrier (ΔE_f^‡):</span>
      <span class="metric-val">{data['barrier_fwd_kcal']} kcal/mol</span>
    </div>
    <div class="metric-row">
      <span>Reverse Barrier (ΔE_r^‡):</span>
      <span class="metric-val">{data['barrier_rev_kcal']} kcal/mol</span>
    </div>
    <div class="metric-row">
      <span>Reaction Energy (ΔE_rxn):</span>
      <span class="metric-val">{data['reaction_e_kcal']:+.2f} kcal/mol</span>
    </div>
  </div>

  <div id="bottom-control-bar" class="hud-panel">
    <div class="controls-row">
      <div class="btn-group">
        <button id="btn-prev">◀ Step</button>
        <button id="btn-play" class="primary">▶ Play</button>
        <button id="btn-next">Step ▶</button>
      </div>

      <div class="slider-container">
        <input type="range" id="frame-slider" min="0" max="{data['num_frames'] - 1}" value="0" step="1">
        <div class="slider-labels">
          <span>{_html.escape(str(reactant_label))}</span>
          <span>{_html.escape(str(ts_label))}</span>
          <span>{_html.escape(str(product_label))}</span>
        </div>
      </div>

      <div style="display:flex; align-items:center; gap:8px;">
        <span style="font-size:12px; color:#94a3b8;">Speed:</span>
        <input type="range" id="speed-slider" min="1" max="30" value="10" style="width:70px;">
      </div>
    </div>
  </div>

  <script>
    const ircData = {payload};
    const frames = ircData.frames;
    const numFrames = frames.length;

    let currentFrameIdx = 0;
    let isPlaying = false;
    let playInterval = null;
    let speedFps = 10;

    const container = document.getElementById("canvas-container");
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;

    // Ambient and directional lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight1.position.set(20, 40, 30);
    scene.add(dirLight1);
    const dirLight2 = new THREE.DirectionalLight(0x90b0ff, 0.4);
    dirLight2.position.set(-20, -20, -20);
    scene.add(dirLight2);

    const sphereGeo = new THREE.SphereGeometry(1, 32, 32);
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 16);

    let atomMeshes = [];
    let bondMeshes = [];
    let com = new THREE.Vector3(0, 0, 0);

    // Compute Center of Mass across all frames
    let sumX = 0, sumY = 0, sumZ = 0, count = 0;
    frames.forEach(fr => {{
      fr.atoms.forEach(a => {{
        sumX += (a.x !== undefined ? a.x : (a.xyz ? a.xyz[0] : 0));
        sumY += (a.y !== undefined ? a.y : (a.xyz ? a.xyz[1] : 0));
        sumZ += (a.z !== undefined ? a.z : (a.xyz ? a.xyz[2] : 0));
        count++;
      }});
    }});
    if (count > 0) {{
      com.set(sumX / count, sumY / count, sumZ / count);
    }}

    function initFrame(frameIdx) {{
      atomMeshes.forEach(m => scene.remove(m));
      bondMeshes.forEach(m => scene.remove(m));
      atomMeshes = [];
      bondMeshes = [];

      const fr = frames[frameIdx];

      // Create Atoms
      fr.atoms.forEach(a => {{
        const r = a.radius || 0.4;
        const col = parseInt(a.color.replace("#", "0x"), 16);
        let mat;
        if (a.is_virtual) {{
          mat = new THREE.MeshBasicMaterial({{ color: col, wireframe: true }});
        }} else {{
          mat = new THREE.MeshStandardMaterial({{ color: col, roughness: 0.3, metalness: 0.2 }});
        }}
        const mesh = new THREE.Mesh(sphereGeo, mat);
        mesh.scale.set(r, r, r);
        const ax = (a.x !== undefined ? a.x : (a.xyz ? a.xyz[0] : 0));
        const ay = (a.y !== undefined ? a.y : (a.xyz ? a.xyz[1] : 0));
        const az = (a.z !== undefined ? a.z : (a.xyz ? a.xyz[2] : 0));
        mesh.position.set(ax - com.x, ay - com.y, az - com.z);
        scene.add(mesh);
        atomMeshes.push(mesh);
      }});

      // Create Bonds
      fr.bonds.forEach(b => {{
        const idx1 = (b.atom1 !== undefined ? b.atom1 : b[0]);
        const idx2 = (b.atom2 !== undefined ? b.atom2 : b[1]);
        const a1 = fr.atoms[idx1];
        const a2 = fr.atoms[idx2];
        const p1 = new THREE.Vector3(
          (a1.x !== undefined ? a1.x : (a1.xyz ? a1.xyz[0] : 0)) - com.x,
          (a1.y !== undefined ? a1.y : (a1.xyz ? a1.xyz[1] : 0)) - com.y,
          (a1.z !== undefined ? a1.z : (a1.xyz ? a1.xyz[2] : 0)) - com.z
        );
        const p2 = new THREE.Vector3(
          (a2.x !== undefined ? a2.x : (a2.xyz ? a2.xyz[0] : 0)) - com.x,
          (a2.y !== undefined ? a2.y : (a2.xyz ? a2.xyz[1] : 0)) - com.y,
          (a2.z !== undefined ? a2.z : (a2.xyz ? a2.xyz[2] : 0)) - com.z
        );

        const dist = p1.distanceTo(p2);
        const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);

        const bMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.5, metalness: 0.1 }});
        const bMesh = new THREE.Mesh(cylGeo, bMat);
        bMesh.scale.set(0.08, dist, 0.08);
        bMesh.position.copy(mid);
        bMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), p2.clone().sub(p1).normalize());
        scene.add(bMesh);
        bondMeshes.push({{ mesh: bMesh, atom1: idx1, atom2: idx2 }});
      }});

      updateHUD(frameIdx);
    }}

    function updatePositions(frameIdx) {{
      const fr = frames[frameIdx];
      fr.atoms.forEach((a, i) => {{
        if (atomMeshes[i]) {{
          const ax = (a.x !== undefined ? a.x : (a.xyz ? a.xyz[0] : 0));
          const ay = (a.y !== undefined ? a.y : (a.xyz ? a.xyz[1] : 0));
          const az = (a.z !== undefined ? a.z : (a.xyz ? a.xyz[2] : 0));
          atomMeshes[i].position.set(ax - com.x, ay - com.y, az - com.z);
        }}
      }});

      bondMeshes.forEach(bm => {{
        const a1 = fr.atoms[bm.atom1];
        const a2 = fr.atoms[bm.atom2];
        const p1 = new THREE.Vector3(
          (a1.x !== undefined ? a1.x : (a1.xyz ? a1.xyz[0] : 0)) - com.x,
          (a1.y !== undefined ? a1.y : (a1.xyz ? a1.xyz[1] : 0)) - com.y,
          (a1.z !== undefined ? a1.z : (a1.xyz ? a1.xyz[2] : 0)) - com.z
        );
        const p2 = new THREE.Vector3(
          (a2.x !== undefined ? a2.x : (a2.xyz ? a2.xyz[0] : 0)) - com.x,
          (a2.y !== undefined ? a2.y : (a2.xyz ? a2.xyz[1] : 0)) - com.y,
          (a2.z !== undefined ? a2.z : (a2.xyz ? a2.xyz[2] : 0)) - com.z
        );
        const dist = p1.distanceTo(p2);
        const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);

        bm.mesh.scale.set(0.08, dist, 0.08);
        bm.mesh.position.copy(mid);
        bm.mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), p2.clone().sub(p1).normalize());
      }});

      updateHUD(frameIdx);
    }}

    function updateHUD(frameIdx) {{
      const fr = frames[frameIdx];
      document.getElementById("frame-slider").value = frameIdx;
      document.getElementById("frame-val").innerText = (frameIdx + 1) + " / " + numFrames;
      document.getElementById("s-val").innerText = (fr.s >= 0 ? "+" : "") + fr.s.toFixed(4) + " amu½·Bohr";
      document.getElementById("energy-val").innerText = fr.energy.toFixed(6) + " Ha";
      document.getElementById("rel-kcal-val").innerText = (fr.rel_kcal >= 0 ? "+" : "") + fr.rel_kcal.toFixed(2) + " kcal/mol";

      const badge = document.getElementById("state-badge");
      if (fr.is_ts) {{
        badge.innerText = "TS (Saddle)";
        badge.className = "badge badge-ts";
      }} else if (fr.s < 0) {{
        badge.innerText = "Reactant Branch";
        badge.className = "badge badge-rev";
      }} else {{
        badge.innerText = "Product Branch";
        badge.className = "badge badge-fwd";
      }}
    }}

    // Playback engine
    function setFrame(idx) {{
      currentFrameIdx = Math.max(0, Math.min(numFrames - 1, idx));
      updatePositions(currentFrameIdx);
    }}

    function togglePlay() {{
      isPlaying = !isPlaying;
      const btn = document.getElementById("btn-play");
      if (isPlaying) {{
        btn.innerText = "⏸ Pause";
        btn.classList.remove("primary");
        playInterval = setInterval(() => {{
          currentFrameIdx = (currentFrameIdx + 1) % numFrames;
          updatePositions(currentFrameIdx);
        }}, 1000 / speedFps);
      }} else {{
        btn.innerText = "▶ Play";
        btn.classList.add("primary");
        if (playInterval) clearInterval(playInterval);
      }}
    }}

    document.getElementById("btn-play").addEventListener("click", togglePlay);
    document.getElementById("btn-prev").addEventListener("click", () => {{
      if (isPlaying) togglePlay();
      setFrame(currentFrameIdx - 1);
    }});
    document.getElementById("btn-next").addEventListener("click", () => {{
      if (isPlaying) togglePlay();
      setFrame(currentFrameIdx + 1);
    }});
    document.getElementById("frame-slider").addEventListener("input", (e) => {{
      if (isPlaying) togglePlay();
      setFrame(parseInt(e.target.value));
    }});
    document.getElementById("speed-slider").addEventListener("input", (e) => {{
      speedFps = parseInt(e.target.value);
      if (isPlaying) {{
        clearInterval(playInterval);
        playInterval = setInterval(() => {{
          currentFrameIdx = (currentFrameIdx + 1) % numFrames;
          updatePositions(currentFrameIdx);
        }}, 1000 / speedFps);
      }}
    }});

    // Initialize 3D scene
    initFrame(0);
    camera.position.set(0, 5, 12);
    controls.update();

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();

    window.addEventListener("resize", () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
  </script>
</body>
</html>
"""
    return html


def visualize_irc(
    irc_result: Any,
    output_path: Optional[Union[str, Path]] = None,
    open_browser: bool = False,
    title: Optional[str] = None,
    reactant_label: str = "Reactant Minimum",
    ts_label: str = "Transition State (s=0)",
    product_label: str = "Product Minimum",
) -> str:
    """Renders standalone HTML with interactive 3D WebGL IRC reaction pathway player."""
    html_content = generate_irc_html(
        irc_result,
        title=title,
        reactant_label=reactant_label,
        ts_label=ts_label,
        product_label=product_label,
    )
    if output_path:
        out_file = Path(output_path)
    elif open_browser:
        temp_dir = Path(tempfile.gettempdir())
        out_file = temp_dir / "phatpsy_irc_pathway.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if open_browser:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_irc(
    irc_result: Any,
    height: int = 550,
    title: Optional[str] = None,
    reactant_label: str = "Reactant Minimum",
    ts_label: str = "Transition State (s=0)",
    product_label: str = "Product Minimum",
) -> Any:
    """Displays interactive 3D IRC reaction pathway visualizer inside Jupyter notebooks."""
    try:
        import html
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            html_code = generate_irc_html(
                irc_result,
                title=title,
                reactant_label=reactant_label,
                ts_label=ts_label,
                product_label=product_label,
            )
            escaped_html = html.escape(html_code, quote=True)
            iframe_html = (
                f'<div style="width:100%; border-radius:8px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
                f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
                f'sandbox="allow-scripts allow-same-origin allow-popups" '
                f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
                f'</div>'
            )
            return HTML(iframe_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_irc() in Jupyter notebooks.")


# ==============================================================================
# Dimer Transition-State Refinement 3D WebGL Visualizer
# ==============================================================================

def generate_dimer_visualization_data(dimer_result: Any) -> Dict[str, Any]:
    """Serializes a DimerResult into structured JSON data for 3D Three.js visualization."""
    res_dict = dimer_result.to_dict() if hasattr(dimer_result, "to_dict") else dimer_result
    saddle_deck = getattr(dimer_result, "saddle_deck", None)
    if saddle_deck is not None:
        atoms_ref = saddle_deck.geometry
    else:
        atoms_ref = []

    traj = res_dict.get("trajectory", [])

    frames = []
    for i, s in enumerate(traj):
        coords_raw = s.get("coordinates", [])
        atom_list = []
        for idx, c in enumerate(coords_raw):
            el = atoms_ref[idx].element if idx < len(atoms_ref) else "X"
            fixed = atoms_ref[idx].fixed if idx < len(atoms_ref) else False
            virtual = atoms_ref[idx].virtual if idx < len(atoms_ref) else False
            sp = atoms_ref[idx].spin if (idx < len(atoms_ref) and atoms_ref[idx].spin in ("up", "down")) else "up"
            atom_list.append(
                AtomConfig(
                    element=el,
                    xyz=c,
                    fixed=fixed,
                    virtual=virtual,
                    spin=sp,
                )
            )
        calc_net_spin = sum(1 for at in atom_list if at.spin == "up") - sum(1 for at in atom_list if at.spin == "down")
        deck_mock = CalculationDeck(geometry=atom_list, net_spin=calc_net_spin)
        frame_vis = generate_visualization_data(deck_mock)

        frames.append({
            "index": i,
            "step": s.get("step", i + 1),
            "energy": round(float(s.get("energy", 0.0)), 8),
            "curvature": round(float(s.get("curvature", 0.0)), 4),
            "force_eff_norm": round(float(s.get("force_eff_norm", 0.0)), 6),
            "rot_torque_norm": round(float(s.get("rot_torque_norm", 0.0)), 6),
            "orientation": s.get("orientation", []),
            "atoms": frame_vis["atoms"],
            "bonds": frame_vis["bonds"],
        })

    return {
        "title": "Dimer Transition-State Refinement",
        "converged": res_dict.get("converged", False),
        "saddle_energy": round(float(res_dict.get("saddle_energy", 0.0)), 8),
        "initial_energy": round(float(res_dict.get("initial_energy", 0.0)), 8),
        "final_curvature": round(float(res_dict.get("final_curvature", 0.0)), 4),
        "num_cycles": res_dict.get("num_cycles", len(frames)),
        "num_evals": res_dict.get("num_gradient_evals", 0),
        "frames": frames,
    }


def generate_dimer_html(dimer_result: Any, title: Optional[str] = None) -> str:
    """Generates standalone HTML with interactive Three.js Dimer refinement trajectory player."""
    data = generate_dimer_visualization_data(dimer_result)
    if title:
        data["title"] = title
    payload = json.dumps(data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{data.get('title', 'PHATPSY 2.0 Dimer Visualizer')}</title>
  <style>
    body {{
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: radial-gradient(circle at 50% 50%, #1e293b 0%, #0f172a 100%);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f8fafc;
      user-select: none;
    }}
    #canvas-container {{
      width: 100vw;
      height: 100vh;
      display: block;
    }}
    .hud-panel {{
      position: absolute;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
      pointer-events: auto;
    }}
    #top-left-hud {{
      top: 16px;
      left: 16px;
      max-width: 340px;
    }}
    #bottom-control-bar {{
      bottom: 24px;
      left: 50%;
      transform: translateX(-50%);
      display: flex;
      flex-direction: column;
      gap: 12px;
      width: 80%;
      max-width: 720px;
      padding: 12px 20px;
    }}
    .title-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      font-size: 10px;
      font-weight: 700;
      border-radius: 9999px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .badge-conv {{ background: rgba(34, 197, 94, 0.25); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }}
    .badge-run  {{ background: rgba(234, 179, 8, 0.25); color: #facc15; border: 1px solid rgba(234, 179, 8, 0.4); }}
    .metric-row {{
      display: flex;
      justify-content: space-between;
      margin: 4px 0;
      font-size: 13px;
      color: #94a3b8;
    }}
    .metric-val {{
      color: #f1f5f9;
      font-weight: 600;
      font-family: monospace;
    }}
    .controls-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }}
    .btn-group {{
      display: flex;
      gap: 8px;
    }}
    button {{
      background: #334155;
      color: #f8fafc;
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 6px;
      padding: 6px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    button:hover {{
      background: #475569;
      border-color: rgba(255, 255, 255, 0.3);
    }}
    button.primary {{
      background: #2563eb;
      border-color: #3b82f6;
    }}
    button.primary:hover {{
      background: #1d4ed8;
    }}
    .slider-container {{
      flex: 1;
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    input[type=range] {{
      flex: 1;
      accent-color: #3b82f6;
      cursor: pointer;
    }}
    #profile-canvas {{
      width: 100%;
      height: 90px;
      border-radius: 6px;
      background: rgba(0, 0, 0, 0.3);
      margin-top: 10px;
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>

  <div id="top-left-hud" class="hud-panel">
    <div class="title-row">
      <span style="font-size:16px; font-weight:700;">Dimer Saddle Refinement</span>
      <span class="badge {'badge-conv' if data.get('converged') else 'badge-run'}">
        {'CONVERGED' if data.get('converged') else 'INCOMPLETE'}
      </span>
    </div>
    <div class="metric-row">
      <span>Current Cycle:</span>
      <span id="metric-cycle" class="metric-val">1 / {len(data.get('frames', []))}</span>
    </div>
    <div class="metric-row">
      <span>Total Energy:</span>
      <span id="metric-energy" class="metric-val">-- Hartree</span>
    </div>
    <div class="metric-row">
      <span>Curvature (C):</span>
      <span id="metric-curv" class="metric-val">-- Ha/Bohr²</span>
    </div>
    <div class="metric-row">
      <span>Effective Force:</span>
      <span id="metric-force" class="metric-val">-- Ha/Bohr</span>
    </div>
    <div class="metric-row">
      <span>Grad Evaluations:</span>
      <span class="metric-val">{data.get('num_evals', 0)}</span>
    </div>

    <canvas id="profile-canvas" width="300" height="90"></canvas>
  </div>

  <div id="bottom-control-bar" class="hud-panel">
    <div class="controls-row">
      <div class="btn-group">
        <button id="btn-play" class="primary">▶ Play</button>
        <button id="btn-prev">⏮ Prev</button>
        <button id="btn-next">Next ⏭</button>
        <button id="btn-reset">Reset</button>
      </div>
      <div class="slider-container">
        <span style="font-size:12px; color:#94a3b8;">Cycle</span>
        <input type="range" id="cycle-slider" min="0" max="{max(0, len(data.get('frames', [])) - 1)}" value="0" step="1">
        <span id="slider-label" style="font-size:12px; font-family:monospace; min-width:32px;">0</span>
      </div>
    </div>
  </div>

  <script>
    const DATA = {payload};
    const frames = DATA.frames || [];

    const container = document.getElementById('canvas-container');
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.set(0, 0, 8);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight1.position.set(5, 10, 7);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 0.4);
    dirLight2.position.set(-5, -5, -5);
    scene.add(dirLight2);

    const molGroup = new THREE.Group();
    scene.add(molGroup);

    let atomMeshes = [];
    let bondMeshes = [];

    function buildFrame(frameIdx) {{
      while (molGroup.children.length > 0) {{
        const obj = molGroup.children[0];
        molGroup.remove(obj);
        if (obj.geometry) obj.geometry.dispose();
      }}
      atomMeshes = [];
      bondMeshes = [];

      if (!frames || frames.length === 0) return;
      const frame = frames[frameIdx];

      const sphereGeo = new THREE.SphereGeometry(1, 32, 32);

      frame.atoms.forEach((a) => {{
        const mat = new THREE.MeshStandardMaterial({{
          color: parseInt(a.color.replace('#', '0x')),
          roughness: 0.3,
          metalness: 0.2
        }});
        const mesh = new THREE.Mesh(sphereGeo, mat);
        mesh.scale.setScalar(a.radius);
        const ax = (a.x !== undefined ? a.x : (a.xyz ? a.xyz[0] : 0));
        const ay = (a.y !== undefined ? a.y : (a.xyz ? a.xyz[1] : 0));
        const az = (a.z !== undefined ? a.z : (a.xyz ? a.xyz[2] : 0));
        mesh.position.set(ax, ay, az);
        molGroup.add(mesh);
        atomMeshes.push(mesh);
      }});

      if (frame.bonds) {{
        frame.bonds.forEach((pair) => {{
          const idx1 = (pair.atom1 !== undefined ? pair.atom1 : pair[0]);
          const idx2 = (pair.atom2 !== undefined ? pair.atom2 : pair[1]);
          const a1 = frame.atoms[idx1];
          const a2 = frame.atoms[idx2];
          const v1 = new THREE.Vector3(
            (a1.x !== undefined ? a1.x : (a1.xyz ? a1.xyz[0] : 0)),
            (a1.y !== undefined ? a1.y : (a1.xyz ? a1.xyz[1] : 0)),
            (a1.z !== undefined ? a1.z : (a1.xyz ? a1.xyz[2] : 0))
          );
          const v2 = new THREE.Vector3(
            (a2.x !== undefined ? a2.x : (a2.xyz ? a2.xyz[0] : 0)),
            (a2.y !== undefined ? a2.y : (a2.xyz ? a2.xyz[1] : 0)),
            (a2.z !== undefined ? a2.z : (a2.xyz ? a2.xyz[2] : 0))
          );
          const dist = v1.distanceTo(v2);
          const cylGeo = new THREE.CylinderGeometry(0.08, 0.08, dist, 16);
          const cylMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.4 }});
          const bondMesh = new THREE.Mesh(cylGeo, cylMat);

          const mid = new THREE.Vector3().addVectors(v1, v2).multiplyScalar(0.5);
          bondMesh.position.copy(mid);

          const dir = new THREE.Vector3().subVectors(v2, v1).normalize();
          const axis = new THREE.Vector3(0, 1, 0);
          bondMesh.quaternion.setFromUnitVectors(axis, dir);

          molGroup.add(bondMesh);
          bondMeshes.push(bondMesh);
        }});
      }}

      // Center molecule
      const box = new THREE.Box3().setFromObject(molGroup);
      const center = box.getCenter(new THREE.Vector3());
      molGroup.position.sub(center);

      // Update HUD
      document.getElementById('metric-cycle').innerText = `${{frame.step}} / ${{frames.length}}`;
      document.getElementById('metric-energy').innerText = `${{frame.energy.toFixed(8)}} Ha`;
      document.getElementById('metric-curv').innerText = `${{frame.curvature.toFixed(4)}}`;
      document.getElementById('metric-force').innerText = `${{frame.force_eff_norm.toFixed(6)}}`;
      document.getElementById('slider-label').innerText = `${{frameIdx}}`;
      document.getElementById('cycle-slider').value = frameIdx;

      drawProfile(frameIdx);
    }}

    function drawProfile(currentIdx) {{
      const cvs = document.getElementById('profile-canvas');
      const ctx = cvs.getContext('2d');
      const w = cvs.width;
      const h = cvs.height;
      ctx.clearRect(0, 0, w, h);

      if (frames.length < 2) return;

      const energies = frames.map(f => f.energy);
      const minE = Math.min(...energies);
      const maxE = Math.max(...energies);
      const spanE = (maxE - minE) || 1e-6;

      // Draw Energy Curve
      ctx.beginPath();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;

      frames.forEach((f, idx) => {{
        const x = (idx / (frames.length - 1)) * (w - 20) + 10;
        const y = h - 15 - ((f.energy - minE) / spanE) * (h - 30);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }});
      ctx.stroke();

      // Current cycle marker
      const curX = (currentIdx / (frames.length - 1)) * (w - 20) + 10;
      const curY = h - 15 - ((frames[currentIdx].energy - minE) / spanE) * (h - 30);
      ctx.beginPath();
      ctx.arc(curX, curY, 5, 0, Math.PI * 2);
      ctx.fillStyle = '#f43f5e';
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }}

    let currentFrame = 0;
    let isPlaying = false;
    let playInterval = null;

    function setFrame(idx) {{
      currentFrame = Math.max(0, Math.min(frames.length - 1, idx));
      buildFrame(currentFrame);
    }}

    document.getElementById('cycle-slider').addEventListener('input', (e) => {{
      setFrame(parseInt(e.target.value));
    }});

    const btnPlay = document.getElementById('btn-play');
    btnPlay.addEventListener('click', () => {{
      isPlaying = !isPlaying;
      btnPlay.innerText = isPlaying ? '⏸ Pause' : '▶ Play';
      if (isPlaying) {{
        playInterval = setInterval(() => {{
          currentFrame = (currentFrame + 1) % frames.length;
          setFrame(currentFrame);
        }}, 250);
      }} else {{
        clearInterval(playInterval);
      }}
    }});

    document.getElementById('btn-prev').addEventListener('click', () => setFrame(currentFrame - 1));
    document.getElementById('btn-next').addEventListener('click', () => setFrame(currentFrame + 1));
    document.getElementById('btn-reset').addEventListener('click', () => setFrame(0));

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}

    setFrame(0);
    animate();
  </script>
</body>
</html>
"""
    return html


def visualize_dimer(
    dimer_result: Any,
    output_path: Optional[Union[str, Path]] = None,
    open_browser: bool = False,
    title: Optional[str] = None,
) -> str:
    """Renders standalone HTML with interactive 3D WebGL Dimer refinement player."""
    html_content = generate_dimer_html(dimer_result, title=title)
    if output_path:
        out_file = Path(output_path)
    elif open_browser:
        temp_dir = Path(tempfile.gettempdir())
        out_file = temp_dir / "phatpsy_dimer_trajectory.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if open_browser:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_dimer(
    dimer_result: Any,
    height: int = 550,
    title: Optional[str] = None,
) -> Any:
    """Displays interactive 3D Dimer refinement visualizer inside Jupyter notebooks."""
    try:
        import html
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            html_code = generate_dimer_html(dimer_result, title=title)
            escaped_html = html.escape(html_code, quote=True)
            iframe_html = (
                f'<div style="width:100%; border-radius:8px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
                f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
                f'sandbox="allow-scripts allow-same-origin allow-popups" '
                f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
                f'</div>'
            )
            return HTML(iframe_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_dimer() in Jupyter notebooks.")


# ==============================================================================
# Electronic, Optical & Magnetic (EOM) 3D WebGL Visualizer
# ==============================================================================

def generate_eom_visualization_data(eom_result: Any) -> Dict[str, Any]:
    """Serializes an EOMResult into structured JSON data for 3D Three.js visualization."""
    res_dict = eom_result.to_dict() if hasattr(eom_result, "to_dict") else eom_result
    deck = getattr(eom_result, "deck", None)
    if deck is None:
        deck_mock = CalculationDeck()
    else:
        deck_mock = deck

    frame_vis = generate_visualization_data(deck_mock)

    # Principal axes of static polarizability tensor
    alpha_mat = np.array(
        res_dict.get("polarizability", {}).get("static_tensor_au", np.eye(3)),
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(alpha_mat)
    idx_sort = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx_sort]
    eigvecs = eigvecs[:, idx_sort]

    # Semi-axes in Angstroms: scale proportionally for clear visualization
    radii_ang = [max(0.4, float(np.sqrt(max(0.1, ev)) * 0.529177 * 0.75)) for ev in eigvals]

    return {
        "title": "Electronic, Optical & Magnetic (EOM) Properties",
        "atoms": frame_vis["atoms"],
        "bonds": frame_vis["bonds"],
        "dipole": res_dict.get("dipole_moment", {}),
        "polarizability": res_dict.get("polarizability", {}),
        "magnetic_susceptibility": res_dict.get("magnetic_susceptibility", {}),
        "transitions": res_dict.get("transitions", []),
        "ellipsoid": {
            "radii_ang": radii_ang,
            "eigenvectors": eigvecs.tolist(),
            "eigenvalues_au": [float(ev) for ev in eigvals],
        },
    }


def generate_eom_html(eom_result: Any, title: Optional[str] = None) -> str:
    """Generates standalone HTML with interactive Three.js EOM properties visualizer."""
    data = generate_eom_visualization_data(eom_result)
    if title:
        data["title"] = title
    payload = json.dumps(data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{data.get('title', 'PHATPSY 2.0 EOM Visualizer')}</title>
  <style>
    body {{
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: radial-gradient(circle at 50% 50%, #1e293b 0%, #0f172a 100%);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f8fafc;
      user-select: none;
    }}
    #canvas-container {{
      width: 100vw;
      height: 100vh;
      display: block;
    }}
    .hud-panel {{
      position: absolute;
      background: rgba(15, 23, 42, 0.88);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
      pointer-events: auto;
    }}
    #top-left-hud {{
      top: 16px;
      left: 16px;
      width: 340px;
      max-height: calc(100vh - 40px);
      overflow-y: auto;
    }}
    #bottom-right-hud {{
      bottom: 16px;
      right: 16px;
      width: 440px;
    }}
    .title-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 12px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.1);
      padding-bottom: 8px;
    }}
    .section-title {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #60a5fa;
      margin-top: 10px;
      margin-bottom: 4px;
    }}
    .metric-row {{
      display: flex;
      justify-content: space-between;
      margin: 3px 0;
      font-size: 12px;
      color: #94a3b8;
    }}
    .metric-val {{
      color: #f1f5f9;
      font-weight: 600;
      font-family: monospace;
    }}
    .toggle-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin: 6px 0;
      font-size: 12px;
      color: #cbd5e1;
      cursor: pointer;
    }}
    .toggle-row input {{
      cursor: pointer;
      accent-color: #3b82f6;
    }}
    #uvvis-canvas {{
      width: 100%;
      height: 140px;
      background: rgba(0, 0, 0, 0.3);
      border-radius: 6px;
      margin-top: 6px;
      cursor: crosshair;
    }}
    #tooltip {{
      position: absolute;
      display: none;
      background: rgba(15, 23, 42, 0.95);
      border: 1px solid #38bdf8;
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 11px;
      color: #f8fafc;
      pointer-events: none;
      z-index: 100;
      font-family: monospace;
      box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>
  <div id="tooltip"></div>

  <div id="top-left-hud" class="hud-panel">
    <div class="title-row">
      <span style="font-size:15px; font-weight:700;">EOM Response Properties</span>
    </div>

    <div class="section-title">1. Electric Dipole Moment</div>
    <div class="metric-row">
      <span>Magnitude:</span>
      <span class="metric-val">{data.get('dipole', {}).get('magnitude_debye', 0.0):.4f} Debye</span>
    </div>
    <div class="metric-row">
      <span>Magnitude (a.u.):</span>
      <span class="metric-val">{data.get('dipole', {}).get('magnitude_au', 0.0):.6f} e·a₀</span>
    </div>
    <div class="metric-row">
      <span>Vector (a.u.):</span>
      <span class="metric-val">[{data.get('dipole', {}).get('total_au', [0,0,0])[0]:.2f}, {data.get('dipole', {}).get('total_au', [0,0,0])[1]:.2f}, {data.get('dipole', {}).get('total_au', [0,0,0])[2]:.2f}]</span>
    </div>

    <div class="section-title">2. Optical Polarizability</div>
    <div class="metric-row">
      <span>Mean Static (ᾱ):</span>
      <span class="metric-val">{data.get('polarizability', {}).get('mean_static_ang3', 0.0):.4f} Å³</span>
    </div>
    <div class="metric-row">
      <span>Mean Static (a.u.):</span>
      <span class="metric-val">{data.get('polarizability', {}).get('mean_static_au', 0.0):.4f} a₀³</span>
    </div>
    <div class="metric-row">
      <span>Anisotropy (Δα):</span>
      <span class="metric-val">{data.get('polarizability', {}).get('anisotropy_au', 0.0):.4f} a₀³</span>
    </div>

    <div class="section-title">3. Magnetic Susceptibility</div>
    <div class="metric-row">
      <span>Mean Total (χ):</span>
      <span class="metric-val">{data.get('magnetic_susceptibility', {}).get('mean_susceptibility_au', 0.0):.3e} a.u.</span>
    </div>
    <div class="metric-row">
      <span>Molar (cgs):</span>
      <span class="metric-val">{data.get('magnetic_susceptibility', {}).get('molar_susceptibility_cgs', 0.0)*1e6:.2f} × 10⁻⁶ cm³/mol</span>
    </div>
    <div class="metric-row">
      <span>Curie Term:</span>
      <span class="metric-val">{data.get('magnetic_susceptibility', {}).get('curie_scalar_au', 0.0):.3e} a.u.</span>
    </div>

    <div class="section-title" style="margin-top:14px;">3D Display Overlays</div>
    <label class="toggle-row">
      <input type="checkbox" id="chk-dipole" checked> Show Dipole Vector (Arrow)
    </label>
    <label class="toggle-row">
      <input type="checkbox" id="chk-ellipsoid" checked> Show Polarizability Ellipsoid
    </label>
  </div>

  <div id="bottom-right-hud" class="hud-panel">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <span style="font-size:13px; font-weight:700;">UV-Vis Absorption Spectrum</span>
      <span style="font-size:11px; color:#94a3b8;">{len(data.get('transitions', []))} transitions</span>
    </div>
    <canvas id="uvvis-canvas" width="400" height="140"></canvas>
    <div style="display:flex; justify-content:space-between; font-size:10px; color:#64748b; margin-top:2px;">
      <span id="lbl-wmin">0 nm</span>
      <span style="color:#94a3b8;">Wavelength (nm) / Hover for details</span>
      <span id="lbl-wmax">100 nm</span>
    </div>
  </div>

  <script>
    const DATA = {payload};
    const atoms = DATA.atoms || [];
    const bonds = DATA.bonds || [];
    const dipole = DATA.dipole || {{}};
    const transitions = DATA.transitions || [];
    const ellipsoid = DATA.ellipsoid || {{}};

    const container = document.getElementById('canvas-container');
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.set(0, 0, 8);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight1.position.set(5, 10, 7);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 0.4);
    dirLight2.position.set(-5, -5, -5);
    scene.add(dirLight2);

    const molGroup = new THREE.Group();
    scene.add(molGroup);

    // Build molecular atoms & bonds
    const sphereGeo = new THREE.SphereGeometry(1, 32, 32);
    atoms.forEach((a) => {{
      const mat = new THREE.MeshStandardMaterial({{
        color: parseInt(a.color.replace('#', '0x')),
        roughness: 0.3,
        metalness: 0.2
      }});
      const mesh = new THREE.Mesh(sphereGeo, mat);
      mesh.scale.setScalar(a.radius);
      const ax = (a.x !== undefined ? a.x : (a.xyz ? a.xyz[0] : 0));
      const ay = (a.y !== undefined ? a.y : (a.xyz ? a.xyz[1] : 0));
      const az = (a.z !== undefined ? a.z : (a.xyz ? a.xyz[2] : 0));
      mesh.position.set(ax, ay, az);
      molGroup.add(mesh);
    }});

    bonds.forEach((pair) => {{
      const idx1 = (pair.atom1 !== undefined ? pair.atom1 : pair[0]);
      const idx2 = (pair.atom2 !== undefined ? pair.atom2 : pair[1]);
      const a1 = atoms[idx1];
      const a2 = atoms[idx2];
      const v1 = new THREE.Vector3(
        (a1.x !== undefined ? a1.x : (a1.xyz ? a1.xyz[0] : 0)),
        (a1.y !== undefined ? a1.y : (a1.xyz ? a1.xyz[1] : 0)),
        (a1.z !== undefined ? a1.z : (a1.xyz ? a1.xyz[2] : 0))
      );
      const v2 = new THREE.Vector3(
        (a2.x !== undefined ? a2.x : (a2.xyz ? a2.xyz[0] : 0)),
        (a2.y !== undefined ? a2.y : (a2.xyz ? a2.xyz[1] : 0)),
        (a2.z !== undefined ? a2.z : (a2.xyz ? a2.xyz[2] : 0))
      );
      const dist = v1.distanceTo(v2);
      const cylGeo = new THREE.CylinderGeometry(0.08, 0.08, dist, 16);
      const cylMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.4 }});
      const bondMesh = new THREE.Mesh(cylGeo, cylMat);

      const mid = new THREE.Vector3().addVectors(v1, v2).multiplyScalar(0.5);
      bondMesh.position.copy(mid);

      const dir = new THREE.Vector3().subVectors(v2, v1).normalize();
      const axis = new THREE.Vector3(0, 1, 0);
      bondMesh.quaternion.setFromUnitVectors(axis, dir);

      molGroup.add(bondMesh);
    }});

    // Center molecule
    const box = new THREE.Box3().setFromObject(molGroup);
    const center = box.getCenter(new THREE.Vector3());
    molGroup.position.sub(center);

    // 1. Dipole Arrow
    const dipoleGroup = new THREE.Group();
    scene.add(dipoleGroup);

    const muVec = dipole.total_au || [0, 0, 0];
    const muMag = dipole.magnitude_debye || 0.0;
    if (muMag > 0.01) {{
      const dir = new THREE.Vector3(muVec[0], muVec[1], muVec[2]).normalize();
      const arrowLength = Math.max(1.0, Math.min(4.0, muMag * 0.8));
      const arrowHelper = new THREE.ArrowHelper(dir, new THREE.Vector3(0,0,0), arrowLength, 0xf43f5e, 0.4, 0.25);
      arrowHelper.line.material.linewidth = 3;
      dipoleGroup.add(arrowHelper);
    }}

    // 2. Polarizability Ellipsoid
    const ellipsoidGroup = new THREE.Group();
    scene.add(ellipsoidGroup);

    const radii = ellipsoid.radii_ang || [1.5, 1.5, 1.5];
    const evecs = ellipsoid.eigenvectors || [[1,0,0],[0,1,0],[0,0,1]];

    const ellGeo = new THREE.SphereGeometry(1, 32, 24);
    const ellMat = new THREE.MeshStandardMaterial({{
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.22,
      roughness: 0.2,
      wireframe: false,
      side: THREE.DoubleSide
    }});
    const ellMesh = new THREE.Mesh(ellGeo, ellMat);
    ellMesh.scale.set(radii[0], radii[1], radii[2]);

    // Apply orientation matrix
    const rotMat = new THREE.Matrix4().set(
      evecs[0][0], evecs[1][0], evecs[2][0], 0,
      evecs[0][1], evecs[1][1], evecs[2][1], 0,
      evecs[0][2], evecs[1][2], evecs[2][2], 0,
      0, 0, 0, 1
    );
    ellMesh.applyMatrix4(rotMat);
    ellipsoidGroup.add(ellMesh);

    // Toggle Checkboxes
    document.getElementById('chk-dipole').addEventListener('change', (e) => {{
      dipoleGroup.visible = e.target.checked;
    }});
    document.getElementById('chk-ellipsoid').addEventListener('change', (e) => {{
      ellipsoidGroup.visible = e.target.checked;
    }});

    // 3. UV-Vis Canvas Rendering & Tooltip
    const canvas = document.getElementById('uvvis-canvas');
    const ctx = canvas.getContext('2d');
    const tooltip = document.getElementById('tooltip');

    let wmin = 20.0;
    let wmax = 120.0;
    if (transitions.length > 0) {{
      const validWls = transitions.filter(t => t.oscillator_strength > 1e-4).map(t => t.wavelength_nm);
      if (validWls.length > 0) {{
        wmin = Math.max(10.0, Math.floor(Math.min(...validWls) * 0.8));
        wmax = Math.ceil(Math.max(...validWls) * 1.2);
      }}
    }}
    document.getElementById('lbl-wmin').innerText = `${{Math.round(wmin)}} nm`;
    document.getElementById('lbl-wmax').innerText = `${{Math.round(wmax)}} nm`;

    function drawUVVis(highlightIdx = -1) {{
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      if (transitions.length === 0) return;

      const maxF = Math.max(...transitions.map(t => t.oscillator_strength), 1e-4);

      // Continuous Gaussian envelope
      const nPts = 300;
      const curve = [];
      const sigma = (wmax - wmin) / 40.0;
      let maxCurve = 1e-6;

      for (let i = 0; i < nPts; i++) {{
        const wl = wmin + (i / (nPts - 1)) * (wmax - wmin);
        let val = 0.0;
        transitions.forEach(t => {{
          if (t.oscillator_strength > 1e-4) {{
            const d = wl - t.wavelength_nm;
            val += t.oscillator_strength * Math.exp(-0.5 * (d / sigma) * (d / sigma));
          }}
        }});
        curve.push(val);
        if (val > maxCurve) maxCurve = val;
      }}

      // Fill envelope
      ctx.beginPath();
      ctx.moveTo(10, h - 15);
      curve.forEach((val, i) => {{
        const x = 10 + (i / (nPts - 1)) * (w - 20);
        const y = h - 15 - (val / maxCurve) * (h - 30);
        ctx.lineTo(x, y);
      }});
      ctx.lineTo(w - 10, h - 15);
      ctx.closePath();
      ctx.fillStyle = 'rgba(59, 130, 246, 0.25)';
      ctx.fill();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Stick transitions
      transitions.forEach((t, idx) => {{
        if (t.oscillator_strength > 1e-4 && t.wavelength_nm >= wmin && t.wavelength_nm <= wmax) {{
          const x = 10 + ((t.wavelength_nm - wmin) / (wmax - wmin)) * (w - 20);
          const stickH = (t.oscillator_strength / maxF) * (h - 35);
          const y = h - 15 - stickH;

          ctx.beginPath();
          ctx.moveTo(x, h - 15);
          ctx.lineTo(x, y);
          ctx.lineWidth = (idx === highlightIdx) ? 3.0 : 1.5;
          ctx.strokeStyle = (idx === highlightIdx) ? '#f43f5e' : 'rgba(244, 63, 94, 0.75)';
          ctx.stroke();

          if (idx === highlightIdx) {{
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fillStyle = '#f43f5e';
            ctx.fill();
          }}
        }}
      }});
    }}

    drawUVVis();

    canvas.addEventListener('mousemove', (e) => {{
      const rect = canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const frac = Math.max(0.0, Math.min(1.0, (mouseX - 10) / (canvas.width - 20)));
      const hoverWl = wmin + frac * (wmax - wmin);

      // Find closest transition within 5 nm
      let closestIdx = -1;
      let minDiff = 6.0;
      transitions.forEach((t, idx) => {{
        if (t.oscillator_strength > 1e-4) {{
          const diff = Math.abs(t.wavelength_nm - hoverWl);
          if (diff < minDiff) {{
            minDiff = diff;
            closestIdx = idx;
          }}
        }}
      }});

      if (closestIdx !== -1) {{
        const t = transitions[closestIdx];
        drawUVVis(closestIdx);
        tooltip.style.display = 'block';
        tooltip.style.left = `${{e.clientX + 12}}px`;
        tooltip.style.top = `${{e.clientY - 28}}px`;
        tooltip.innerHTML = `<strong>#${{t.index}} (${{t.spin}}) ${{t.from_orbital}} → ${{t.to_orbital}}</strong><br>λ = ${{t.wavelength_nm.toFixed(1)}} nm | ΔE = ${{t.energy_ev.toFixed(2)}} eV<br>f = ${{t.oscillator_strength.toFixed(4)}} | ||μ|| = ${{t.transition_dipole_norm_au.toFixed(3)}} a.u.`;
      }} else {{
        drawUVVis(-1);
        tooltip.style.display = 'none';
      }}
    }});

    canvas.addEventListener('mouseleave', () => {{
      drawUVVis(-1);
      tooltip.style.display = 'none';
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>
"""
    return html


def visualize_eom(
    eom_result: Any,
    output_path: Optional[Union[str, Path]] = None,
    open_browser: bool = False,
    title: Optional[str] = None,
) -> str:
    """Renders standalone HTML with interactive 3D WebGL EOM player."""
    html_content = generate_eom_html(eom_result, title=title)
    if output_path:
        out_file = Path(output_path)
    elif open_browser:
        temp_dir = Path(tempfile.gettempdir())
        out_file = temp_dir / "phatpsy_eom_viewer.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if open_browser:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_eom(
    eom_result: Any,
    height: int = 550,
    title: Optional[str] = None,
) -> Any:
    """Displays interactive 3D EOM visualizer inside Jupyter notebooks using a self-contained inline canvas."""
    try:
        import uuid
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            data = generate_eom_visualization_data(eom_result)
            if title:
                data["title"] = title
            payload = json.dumps(data)
            uid = "phatpsy_eom_" + uuid.uuid4().hex[:8]
            dip = data.get("dipole", {})
            pol = data.get("polarizability", {})
            mag = data.get("magnetic_susceptibility", {})
            tot_au = dip.get("total_au", [0.0, 0.0, 0.0])

            inline_html = f"""
<div id="{uid}_root" style="position:relative; width:100%; height:{height}px; border-radius:10px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:radial-gradient(circle at 50% 50%, #1e293b 0%, #0f172a 100%); font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color:#f8fafc; user-select:none;">
  <canvas id="{uid}_canvas" style="width:100%; height:100%; display:block; cursor:grab;"></canvas>

  <div style="position:absolute; top:12px; left:12px; width:290px; background:rgba(15,23,42,0.88); border:1px solid rgba(255,255,255,0.14); border-radius:10px; padding:12px 14px; box-shadow:0 6px 24px rgba(0,0,0,0.4);">
    <div style="font-size:14px; font-weight:700; margin-bottom:8px; color:#f8fafc; border-bottom:1px solid rgba(255,255,255,0.1); padding-bottom:6px;">{data.get('title', 'EOM Response Properties')}</div>

    <div style="font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#60a5fa; margin:6px 0 3px;">1. Electric Dipole Moment</div>
    <div style="display:flex; justify-content:space-between; font-size:12px; margin:2px 0; color:#94a3b8;">
      <span>Magnitude:</span><span style="color:#facc15; font-weight:600; font-family:monospace;">{dip.get('magnitude_debye', 0.0):.4f} Debye</span>
    </div>
    <div style="display:flex; justify-content:space-between; font-size:12px; margin:2px 0; color:#94a3b8;">
      <span>Magnitude (a.u.):</span><span style="color:#f1f5f9; font-weight:600; font-family:monospace;">{dip.get('magnitude_au', 0.0):.5f} e·a₀</span>
    </div>
    <div style="display:flex; justify-content:space-between; font-size:12px; margin:2px 0; color:#94a3b8;">
      <span>Vector (a.u.):</span><span style="color:#f1f5f9; font-weight:600; font-family:monospace;">[{tot_au[0]:+.2f}, {tot_au[1]:+.2f}, {tot_au[2]:+.2f}]</span>
    </div>

    <div style="font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#60a5fa; margin:8px 0 3px;">2. Optical Polarizability</div>
    <div style="display:flex; justify-content:space-between; font-size:12px; margin:2px 0; color:#94a3b8;">
      <span>Mean Static (ᾱ):</span><span style="color:#38bdf8; font-weight:600; font-family:monospace;">{pol.get('mean_static_ang3', 0.0):.4f} Å³</span>
    </div>
    <div style="display:flex; justify-content:space-between; font-size:12px; margin:2px 0; color:#94a3b8;">
      <span>Anisotropy (Δα):</span><span style="color:#f1f5f9; font-weight:600; font-family:monospace;">{pol.get('anisotropy_au', 0.0):.4f} a₀³</span>
    </div>

    <div style="font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#60a5fa; margin:8px 0 3px;">3. Magnetic Susceptibility</div>
    <div style="display:flex; justify-content:space-between; font-size:12px; margin:2px 0; color:#94a3b8;">
      <span>Molar (cgs):</span><span style="color:#f1f5f9; font-weight:600; font-family:monospace;">{mag.get('molar_susceptibility_cgs', 0.0)*1e6:.2f} × 10⁻⁶ cm³/mol</span>
    </div>

    <div style="display:flex; gap:12px; margin-top:10px; padding-top:6px; border-top:1px solid rgba(255,255,255,0.1); font-size:11px; color:#cbd5e1;">
      <label style="display:flex; align-items:center; gap:5px; cursor:pointer;"><input type="checkbox" id="{uid}_chk_dip" checked style="accent-color:#3b82f6;"> Dipole Arrow</label>
      <label style="display:flex; align-items:center; gap:5px; cursor:pointer;"><input type="checkbox" id="{uid}_chk_ell" checked style="accent-color:#3b82f6;"> α Ellipsoid</label>
    </div>
  </div>

  <div style="position:absolute; bottom:12px; right:12px; width:340px; background:rgba(15,23,42,0.88); border:1px solid rgba(255,255,255,0.14); border-radius:10px; padding:10px 12px; box-shadow:0 6px 24px rgba(0,0,0,0.4);">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
      <span style="font-size:12px; font-weight:700; color:#f8fafc;">UV-Vis Absorption Spectrum</span>
      <span style="font-size:10px; color:#94a3b8;">{len(data.get('transitions', []))} transitions</span>
    </div>
    <canvas id="{uid}_uvvis" width="316" height="105" style="width:100%; height:105px; background:rgba(0,0,0,0.35); border-radius:6px; display:block;"></canvas>
    <div style="display:flex; justify-content:space-between; font-size:10px; color:#64748b; margin-top:3px;">
      <span id="{uid}_wmin">20 nm</span>
      <span style="color:#94a3b8;">SOS Dipole Transitions</span>
      <span id="{uid}_wmax">160 nm</span>
    </div>
  </div>
</div>
<script>
(function() {{
  const DATA = {payload};
  const atoms = (DATA.atoms || []).map(a => ({{
    id: a.id || a.element,
    element: a.element,
    xyz: [
      a.x !== undefined ? a.x : (a.xyz ? a.xyz[0] : 0),
      a.y !== undefined ? a.y : (a.xyz ? a.xyz[1] : 0),
      a.z !== undefined ? a.z : (a.xyz ? a.xyz[2] : 0)
    ],
    color: a.color || "#3b82f6",
    radius: a.radius || 0.42
  }}));
  const bonds = (DATA.bonds || []).map(b => [
    b.atom1 !== undefined ? b.atom1 : b[0],
    b.atom2 !== undefined ? b.atom2 : b[1]
  ]);
  const dipole = DATA.dipole || {{}};
  const ellipsoid = DATA.ellipsoid || {{}};
  const transitions = DATA.transitions || [];

  let comX = 0, comY = 0, comZ = 0;
  atoms.forEach(a => {{ comX += a.xyz[0]; comY += a.xyz[1]; comZ += a.xyz[2]; }});
  if (atoms.length > 0) {{ comX /= atoms.length; comY /= atoms.length; comZ /= atoms.length; }}

  let maxSpan = 1.6;
  atoms.forEach(a => {{
    const d = Math.hypot(a.xyz[0] - comX, a.xyz[1] - comY, a.xyz[2] - comZ);
    if (d > maxSpan) maxSpan = d;
  }});

  let rotY = -0.65, rotX = 0.28, zoom = 1.0;
  let showDipole = true, showEllipsoid = true;

  const chkDip = document.getElementById("{uid}_chk_dip");
  const chkEll = document.getElementById("{uid}_chk_ell");
  if (chkDip) chkDip.addEventListener("change", e => {{ showDipole = e.target.checked; }});
  if (chkEll) chkEll.addEventListener("change", e => {{ showEllipsoid = e.target.checked; }});

  // Draw UV-Vis spectrum
  const uvCanvas = document.getElementById("{uid}_uvvis");
  if (uvCanvas) {{
    const uctx = uvCanvas.getContext("2d");
    const uw = uvCanvas.width, uh = uvCanvas.height;
    const valid = transitions.filter(t => t.oscillator_strength > 1e-4);
    let wmin = 20.0, wmax = 140.0;
    if (valid.length > 0) {{
      const wls = valid.map(t => t.wavelength_nm);
      wmin = Math.max(10.0, Math.floor(Math.min(...wls) * 0.8));
      wmax = Math.ceil(Math.max(...wls) * 1.2);
    }}
    document.getElementById("{uid}_wmin").textContent = Math.round(wmin) + " nm";
    document.getElementById("{uid}_wmax").textContent = Math.round(wmax) + " nm";

    uctx.clearRect(0, 0, uw, uh);
    if (valid.length > 0) {{
      const maxF = Math.max(...valid.map(t => t.oscillator_strength), 1e-4);
      const nPts = 200;
      const sigma = Math.max(1.5, (wmax - wmin) / 38.0);
      const curve = [];
      let maxC = 1e-6;
      for (let i = 0; i < nPts; i++) {{
        const wl = wmin + (i / (nPts - 1)) * (wmax - wmin);
        let v = 0;
        valid.forEach(t => {{
          const d = (wl - t.wavelength_nm) / sigma;
          v += t.oscillator_strength * Math.exp(-0.5 * d * d);
        }});
        curve.push(v);
        if (v > maxC) maxC = v;
      }}
      uctx.beginPath();
      uctx.moveTo(8, uh - 10);
      curve.forEach((v, i) => {{
        const x = 8 + (i / (nPts - 1)) * (uw - 16);
        const y = uh - 10 - (v / maxC) * (uh - 22);
        uctx.lineTo(x, y);
      }});
      uctx.lineTo(uw - 8, uh - 10);
      uctx.closePath();
      uctx.fillStyle = "rgba(56, 189, 248, 0.22)";
      uctx.fill();
      uctx.strokeStyle = "#38bdf8";
      uctx.lineWidth = 1.5;
      uctx.stroke();

      valid.forEach(t => {{
        const x = 8 + ((t.wavelength_nm - wmin) / Math.max(1e-3, wmax - wmin)) * (uw - 16);
        const y = uh - 10 - (t.oscillator_strength / maxF) * (uh - 24);
        uctx.beginPath();
        uctx.moveTo(x, uh - 10);
        uctx.lineTo(x, y);
        uctx.strokeStyle = "rgba(244, 63, 94, 0.85)";
        uctx.lineWidth = 1.8;
        uctx.stroke();
      }});
    }}
  }}

  const canvas = document.getElementById("{uid}_canvas");
  const ctx = canvas.getContext("2d");
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.style.cursor = "grabbing"; }});
  window.addEventListener("mouseup", () => {{ dragging = false; canvas.style.cursor = "grab"; }});
  window.addEventListener("mousemove", e => {{
    if (!dragging) return;
    rotY += (e.clientX - lastX) * 0.008;
    rotX = Math.max(-1.4, Math.min(1.4, rotX + (e.clientY - lastY) * 0.008));
    lastX = e.clientX;
    lastY = e.clientY;
  }});
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    zoom = Math.max(0.4, Math.min(2.8, zoom * (e.deltaY < 0 ? 1.08 : 0.92)));
  }}, {{ passive: false }});

  function project(x, y, z, w, h) {{
    const cy = Math.cos(rotY), sy = Math.sin(rotY);
    const cx = Math.cos(rotX), sx = Math.sin(rotX);
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const y2 = y * cx - z1 * sx;
    const z2 = y * sx + z1 * cx;
    const fov = Math.min(w, h) * 0.78 * zoom / Math.max(1.2, maxSpan);
    const camD = Math.max(4.8, maxSpan * 3.2);
    const scale = fov / Math.max(0.5, camD - z2 * 0.35);
    return {{ sx: w * 0.54 + x1 * scale, sy: h * 0.48 - y2 * scale, z: z2, scale: scale }};
  }}

  function render() {{
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 720;
    const h = canvas.clientHeight || {height};
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {{
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }}
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    // 1. Polarizability Ellipsoid wireframe rings
    if (showEllipsoid && ellipsoid.radii_ang && ellipsoid.eigenvectors) {{
      const rx = ellipsoid.radii_ang[0] || 1.0;
      const ry = ellipsoid.radii_ang[1] || 1.0;
      const rz = ellipsoid.radii_ang[2] || 1.0;
      const ev = ellipsoid.eigenvectors;
      const transformPt = (lx, ly, lz) => [
        ev[0][0]*lx + ev[0][1]*ly + ev[0][2]*lz,
        ev[1][0]*lx + ev[1][1]*ly + ev[1][2]*lz,
        ev[2][0]*lx + ev[2][1]*ly + ev[2][2]*lz
      ];
      ctx.strokeStyle = "rgba(56, 189, 248, 0.32)";
      ctx.lineWidth = 1.3;
      const nSeg = 48;
      [[1,1,0], [1,0,1], [0,1,1]].forEach(plane => {{
        ctx.beginPath();
        for (let i = 0; i <= nSeg; i++) {{
          const t = (i / nSeg) * Math.PI * 2;
          let lx = 0, ly = 0, lz = 0;
          if (plane[0] && plane[1]) {{ lx = rx * Math.cos(t); ly = ry * Math.sin(t); }}
          else if (plane[0] && plane[2]) {{ lx = rx * Math.cos(t); lz = rz * Math.sin(t); }}
          else {{ ly = ry * Math.cos(t); lz = rz * Math.sin(t); }}
          const g = transformPt(lx, ly, lz);
          const p = project(g[0], g[1], g[2], w, h);
          if (i === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }}
        ctx.stroke();
      }});
    }}

    const pos = atoms.map(a => [a.xyz[0] - comX, a.xyz[1] - comY, a.xyz[2] - comZ]);
    const proj = pos.map(p => project(p[0], p[1], p[2], w, h));

    // 2. Bonds
    bonds.forEach(([i, j]) => {{
      if (!proj[i] || !proj[j]) return;
      const p1 = proj[i], p2 = proj[j];
      const grad = ctx.createLinearGradient(p1.sx, p1.sy, p2.sx, p2.sy);
      grad.addColorStop(0, "#64748b");
      grad.addColorStop(0.5, "#cbd5e1");
      grad.addColorStop(1, "#64748b");
      ctx.strokeStyle = grad;
      ctx.lineWidth = Math.max(4, 0.14 * 0.5 * (p1.scale + p2.scale));
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      ctx.stroke();
    }});

    // 3. Atoms sorted by depth
    const order = atoms.map((_, i) => i).sort((a, b) => proj[a].z - proj[b].z);
    order.forEach(idx => {{
      const a = atoms[idx], p = proj[idx];
      const r = Math.max(10, a.radius * p.scale * 0.95);
      const grad = ctx.createRadialGradient(p.sx - r * 0.32, p.sy - r * 0.32, r * 0.08, p.sx, p.sy, r);
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(0.28, a.color);
      grad.addColorStop(1, "#090d16");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#f8fafc";
      ctx.font = "600 12px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(a.id, p.sx, p.sy);
    }});

    // 4. Permanent Dipole Vector Arrow
    const vecDebye = dipole.total_debye || [0, 0, 0];
    const magD = Math.hypot(vecDebye[0], vecDebye[1], vecDebye[2]);
    if (showDipole && magD > 1e-3) {{
      const len3d = Math.min(2.4, Math.max(0.95, magD * 1.4));
      const ux3 = vecDebye[0] / magD, uy3 = vecDebye[1] / magD, uz3 = vecDebye[2] / magD;
      const p0 = project(-ux3 * len3d * 0.35, -uy3 * len3d * 0.35, -uz3 * len3d * 0.35, w, h);
      const p1 = project(ux3 * len3d * 0.85, uy3 * len3d * 0.85, uz3 * len3d * 0.85, w, h);
      const dx = p1.sx - p0.sx, dy = p1.sy - p0.sy;
      const sLen = Math.hypot(dx, dy);
      if (sLen > 6) {{
        const ux = dx / sLen, uy = dy / sLen;
        ctx.strokeStyle = "#facc15";
        ctx.fillStyle = "#facc15";
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.stroke();

        const head = Math.min(13, sLen * 0.32);
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p1.sx - ux * head - uy * head * 0.55, p1.sy - uy * head + ux * head * 0.55);
        ctx.lineTo(p1.sx - ux * head + uy * head * 0.55, p1.sy - uy * head - ux * head * 0.55);
        ctx.closePath();
        ctx.fill();

        ctx.font = "700 11px monospace";
        ctx.fillText("μ = " + magD.toFixed(3) + " D", p1.sx + ux * 28, p1.sy + uy * 16 - 8);
      }}
    }}

    requestAnimationFrame(render);
  }}
  requestAnimationFrame(render);
}})();
</script>
"""
            return HTML(inline_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_eom() in Jupyter notebooks.")


# -----------------------------------------------------------------------------
# Hybrid Orbitals 3D Visualization
# -----------------------------------------------------------------------------

HYBRID_GEOMETRY_PRESETS: Dict[str, Dict[str, Any]] = {
    # -------------------------------------------------------------------------
    # Predefined Named Hybridization Types (Tinker-Toy Chemistry Model)
    # -------------------------------------------------------------------------
    "sp3": {
        "name": "sp³ Tetrahedral (Td)",
        "default_element": "C",
        "partner_element": "H",
        "bond_length_aa": 1.087,
        "hybridization": "sp3",
        "partners": [
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
        ],
        "sigma_dirs": [
            np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
            np.array([1.0, -1.0, -1.0]) / np.sqrt(3.0),
            np.array([-1.0, 1.0, -1.0]) / np.sqrt(3.0),
            np.array([-1.0, -1.0, 1.0]) / np.sqrt(3.0),
        ],
        "pi_dirs": [],
    },
    "sp2": {
        "name": "sp² Trigonal Planar (D3h)",
        "default_element": "C",
        "partner_element": "H",
        "bond_length_aa": 1.087,
        "hybridization": "sp2",
        "partners": [
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
        ],
        "sigma_dirs": [
            np.array([1.0, 0.0, 0.0]),
            np.array([-0.5, np.sqrt(3.0) / 2.0, 0.0]),
            np.array([-0.5, -np.sqrt(3.0) / 2.0, 0.0]),
        ],
        "pi_dirs": [
            np.array([0.0, 0.0, 1.0]),
        ],
    },
    "sp": {
        "name": "sp Linear (Dinfh)",
        "default_element": "C",
        "partner_element": "H",
        "bond_length_aa": 1.060,
        "hybridization": "sp",
        "partners": [
            {"element": "H", "bond_length_aa": 1.060},
            {"element": "H", "bond_length_aa": 1.060},
        ],
        "sigma_dirs": [
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, -1.0]),
        ],
        "pi_dirs": [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ],
    },
    "sp3_pyramidal": {
        "name": "sp³ Trigonal Pyramidal (C3v)",
        "default_element": "N",
        "partner_element": "H",
        "bond_length_aa": 1.012,
        "hybridization": "sp3_pyramidal",
        "partners": [
            {"element": "H", "bond_length_aa": 1.012},
            {"element": "H", "bond_length_aa": 1.012},
            {"element": "H", "bond_length_aa": 1.012},
        ],
        "sigma_dirs": [
            np.array([
                np.cos(phi) * np.sin(np.radians(107.8 / 2.0)),
                np.sin(phi) * np.sin(np.radians(107.8 / 2.0)),
                -np.cos(np.radians(107.8 / 2.0)),
            ])
            for phi in [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
        ],
        "pi_dirs": [],
    },
    "sp3_bent": {
        "name": "sp³ Bent (C2v)",
        "default_element": "O",
        "partner_element": "H",
        "bond_length_aa": 0.958,
        "hybridization": "sp3_bent",
        "partners": [
            {"element": "H", "bond_length_aa": 0.958},
            {"element": "H", "bond_length_aa": 0.958},
        ],
        "sigma_dirs": [
            np.array([np.sin(np.radians(104.5 / 2.0)), 0.0, np.cos(np.radians(104.5 / 2.0))]),
            np.array([-np.sin(np.radians(104.5 / 2.0)), 0.0, np.cos(np.radians(104.5 / 2.0))]),
        ],
        "pi_dirs": [],
    },
    "sp2_bent": {
        "name": "sp² Trigonal Planar Bent (C2v)",
        "default_element": "O",
        "partner_element": "O",
        "bond_length_aa": 1.28,
        "hybridization": "sp2_bent",
        "partners": [
            {"element": "O", "bond_length_aa": 1.28},
            {"element": "O", "bond_length_aa": 1.28},
        ],
        "sigma_dirs": [
            np.array([np.cos(np.radians(60.0)), np.sin(np.radians(60.0)), 0.0]),
            np.array([np.cos(np.radians(60.0)), -np.sin(np.radians(60.0)), 0.0]),
        ],
        "pi_dirs": [
            np.array([0.0, 0.0, 1.0]),
        ],
    },
    "pure_p": {
        "name": "Pure p Orthogonal (C3v)",
        "default_element": "P",
        "partner_element": "H",
        "bond_length_aa": 1.42,
        "hybridization": "pure_p",
        "partners": [
            {"element": "H", "bond_length_aa": 1.42},
            {"element": "H", "bond_length_aa": 1.42},
            {"element": "H", "bond_length_aa": 1.42},
        ],
        "sigma_dirs": [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ],
        "pi_dirs": [],
    },
    # Transition Metal / d-Orbital Hybridizations
    "dsp2": {
        "name": "dsp² Square Planar (D4h, Ni/Pt)",
        "default_element": "Ni",
        "partner_element": "Cl",
        "bond_length_aa": 2.20,
        "hybridization": "dsp2",
        "partners": [
            {"element": "Cl", "bond_length_aa": 2.20},
            {"element": "Cl", "bond_length_aa": 2.20},
            {"element": "Cl", "bond_length_aa": 2.20},
            {"element": "Cl", "bond_length_aa": 2.20},
        ],
        "sigma_dirs": [
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
        ],
        "pi_dirs": [],
    },
    "d2sp3": {
        "name": "d²sp³ Octahedral (Oh, Fe/Ni)",
        "default_element": "Ni",
        "partner_element": "Cl",
        "bond_length_aa": 2.25,
        "hybridization": "d2sp3",
        "partners": [
            {"element": "Cl", "bond_length_aa": 2.25},
            {"element": "Cl", "bond_length_aa": 2.25},
            {"element": "Cl", "bond_length_aa": 2.25},
            {"element": "Cl", "bond_length_aa": 2.25},
            {"element": "Cl", "bond_length_aa": 2.25},
            {"element": "Cl", "bond_length_aa": 2.25},
        ],
        "sigma_dirs": [
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, -1.0]),
        ],
        "pi_dirs": [],
    },
    "delta": {
        "name": "δ Delta Bonding (Cr2 / Mo2 / Ni)",
        "default_element": "Ni",
        "partner_element": "Ni",
        "bond_length_aa": 2.45,
        "hybridization": "delta",
        "partners": [
            {"element": "Ni", "bond_length_aa": 2.45},
        ],
        "sigma_dirs": [],
        "pi_dirs": [],
        "delta_dirs": [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])],
    },
    # -------------------------------------------------------------------------
    # Realistic Molecular Presets
    # -------------------------------------------------------------------------
    "water": {
        "name": "Water (H2O, C2v)",
        "default_element": "O",
        "partner_element": "H",
        "bond_length_aa": 0.958,
        "partners": [
            {"element": "H", "bond_length_aa": 0.958},
            {"element": "H", "bond_length_aa": 0.958},
        ],
        "sigma_dirs": [
            np.array([np.sin(np.radians(104.5 / 2.0)), 0.0, np.cos(np.radians(104.5 / 2.0))]),
            np.array([-np.sin(np.radians(104.5 / 2.0)), 0.0, np.cos(np.radians(104.5 / 2.0))]),
        ],
        "pi_dirs": [],
    },
    "ammonia": {
        "name": "Ammonia (NH3, C3v)",
        "default_element": "N",
        "partner_element": "H",
        "bond_length_aa": 1.012,
        "partners": [
            {"element": "H", "bond_length_aa": 1.012},
            {"element": "H", "bond_length_aa": 1.012},
            {"element": "H", "bond_length_aa": 1.012},
        ],
        "sigma_dirs": [
            np.array([
                np.cos(phi) * np.sin(np.radians(107.8 / 2.0)),
                np.sin(phi) * np.sin(np.radians(107.8 / 2.0)),
                -np.cos(np.radians(107.8 / 2.0)),
            ])
            for phi in [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
        ],
        "pi_dirs": [],
    },
    "methane": {
        "name": "Methane (CH4, Td)",
        "default_element": "C",
        "partner_element": "H",
        "bond_length_aa": 1.087,
        "partners": [
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
            {"element": "H", "bond_length_aa": 1.087},
        ],
        "sigma_dirs": [
            np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
            np.array([1.0, -1.0, -1.0]) / np.sqrt(3.0),
            np.array([-1.0, 1.0, -1.0]) / np.sqrt(3.0),
            np.array([-1.0, -1.0, 1.0]) / np.sqrt(3.0),
        ],
        "pi_dirs": [],
    },
    "ethylene": {
        "name": "Ethylene (C2H4, D2h)",
        "default_element": "C",
        "partner_element": "H",
        "bond_length_aa": 1.087,
        "partners": [
            {"element": "C", "bond_length_aa": 1.339},  # Double-bonded carbon partner
            {"element": "H", "bond_length_aa": 1.087},  # Hydrogen partner 1
            {"element": "H", "bond_length_aa": 1.087},  # Hydrogen partner 2
        ],
        "sigma_dirs": [
            np.array([1.0, 0.0, 0.0]),                   # C=C bond along +x
            np.array([-0.5195, 0.8544, 0.0]),            # C-H1 bond (121.3 deg from C=C)
            np.array([-0.5195, -0.8544, 0.0]),           # C-H2 bond (121.3 deg from C=C)
        ],
        "pi_dirs": [
            np.array([0.0, 0.0, 1.0]),                   # pi lobe along z
        ],
    },
    "acetylene": {
        "name": "Acetylene (C2H2, Dinfh)",
        "default_element": "C",
        "partner_element": "H",
        "bond_length_aa": 1.060,
        "partners": [
            {"element": "C", "bond_length_aa": 1.203},  # Triple-bonded carbon partner along +z
            {"element": "H", "bond_length_aa": 1.060},  # Hydrogen partner along -z
        ],
        "sigma_dirs": [
            np.array([0.0, 0.0, 1.0]),                   # C#C bond along +z
            np.array([0.0, 0.0, -1.0]),                  # C-H bond along -z
        ],
        "pi_dirs": [
            np.array([1.0, 0.0, 0.0]),                   # pi_x
            np.array([0.0, 1.0, 0.0]),                   # pi_y
        ],
    },
    "diatomic": {
        "name": "Diatomic (Cinfv)",
        "default_element": "N",
        "partner_element": "N",
        "bond_length_aa": 1.098,
        "partners": [
            {"element": "N", "bond_length_aa": 1.098},
        ],
        "sigma_dirs": [
            np.array([0.0, 0.0, 1.0]),
        ],
        "pi_dirs": [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ],
    },
    "carbon_monoxide": {
        "name": "Carbon Monoxide (CO, Cinfv, sp C(-)O(+))",
        "default_element": "C",
        "partner_element": "O",
        "bond_length_aa": 1.128,
        "hybridization": "sp",
        "partners": [
            {"element": "O", "bond_length_aa": 1.128},
        ],
        "sigma_dirs": [
            np.array([0.0, 0.0, 1.0]),
        ],
        "pi_dirs": [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ],
    },
}

HYBRID_ORBITAL_PALETTES = [
    {"pos": "#00e5ff", "neg": "#ff9100", "name": "Cyan / Orange"},
    {"pos": "#a855f7", "neg": "#ec4899", "name": "Purple / Pink"},
    {"pos": "#10b981", "neg": "#059669", "name": "Emerald / Forest"},
    {"pos": "#f59e0b", "neg": "#ef4444", "name": "Amber / Crimson"},
    {"pos": "#3b82f6", "neg": "#1d4ed8", "name": "Blue / Indigo"},
    {"pos": "#84cc16", "neg": "#65a30d", "name": "Lime / Olive"},
]


def classify_hybrid_orbitals(
    orbs: List[Any],
    n_sigma: int,
    n_pi: int,
    partner_names: Optional[List[str]] = None,
    n_delta: int = 0,
) -> List[str]:
    """Provides human-readable chemical labels for hybridized atomic orbitals."""
    labels = []
    core_count = 0
    lp_count = 0
    sigma_count = 0
    pi_count = 0
    delta_count = 0
    for idx, o in enumerate(orbs):
        occ = sum(o.occno)
        eps = o.eigval[0] if o.eigval else 0.0
        if occ == 2.0:
            if eps < -2.0:
                core_count += 1
                labels.append(f"Orbital {idx}: Core {core_count} (occ=2, eps={eps:.3f} Ha)")
            else:
                lp_count += 1
                labels.append(f"Orbital {idx}: Lone Pair {lp_count} (occ=2, eps={eps:.3f} Ha)")
        elif occ == 1.0:
            if delta_count < n_delta and any(abs(c[1]) == 2 for c in o.coefficients):
                delta_count += 1
                d_type = "dx2-y2" if any(c[1] == 2 for c in o.coefficients) else "dxy"
                labels.append(f"Orbital {idx}: delta_{delta_count} ({d_type}) bond (occ=1, eps={eps:.3f} Ha)")
            elif pi_count < n_pi and (sigma_count >= n_sigma or any(abs(c[1]) == 1 for c in o.coefficients)):
                pi_count += 1
                labels.append(f"Orbital {idx}: pi_{pi_count} bond (occ=1, eps={eps:.3f} Ha)")
            else:
                sigma_count += 1
                if partner_names and (sigma_count - 1) < len(partner_names):
                    p_name = partner_names[sigma_count - 1]
                    labels.append(f"Orbital {idx}: sigma({p_name}) hybrid (occ=1, eps={eps:.3f} Ha)")
                else:
                    labels.append(f"Orbital {idx}: sigma_{sigma_count} hybrid (occ=1, eps={eps:.3f} Ha)")
        else:
            labels.append(f"Orbital {idx}: Virtual (occ=0, eps={eps:.3f} Ha)")
    return labels


def generate_hybrid_orbitals_visualization_data(
    element: str = "O",
    basis: str = "DZ",
    geometry: Union[str, Tuple[Sequence[Any], Sequence[Any]]] = "water",
    partners: Optional[Sequence[Union[str, Dict[str, Any], Tuple[Any, ...]]]] = None,
    selected_orbitals: Optional[Sequence[int]] = None,
    isovalue: float = 0.04,
    show_both_phases: bool = True,
    spacing: float = 0.20,
    padding: float = 4.5,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Constructs 3D isosurface meshes and molecular skeleton data for hybridized atomic orbitals.

    Parameters
    ----------
    element : str
        Chemical element symbol (e.g. 'O', 'N', 'C', 'B', 'F').
    basis : str
        Basis set name (e.g. 'DZ', 'ADF-DZ', 'ADF-TZP', 'ADF-TZ2P').
    geometry : Union[str, Tuple[Sequence[Any], Sequence[Any]]]
        Geometry preset name ('water', 'ammonia', 'methane', 'ethylene', 'acetylene', 'diatomic')
        or custom tuple of `(sigma_dirs, pi_dirs)`.
    partners : Optional[Sequence[Union[str, Dict[str, Any], Tuple[Any, ...]]]]
        Optional list of bonding partners (one for each sigma bond), where each partner can be:
        - A string element symbol (e.g. 'C', 'H')
        - A tuple (element, bond_length_aa) (e.g. ('C', 1.339), ('H', 1.087))
        - A dict {'element': 'C', 'bond_length_aa': 1.339}
        If omitted, defaults to the preset's realistic partner list.
    selected_orbitals : Optional[Sequence[int]]
        List of 0-based orbital indices to visualize. If None, defaults to the first valence hybrid.
    isovalue : float
        Wavefunction isosurface threshold in atomic units (default 0.04).
    show_both_phases : bool
        Whether to generate both positive and negative phase lobes (+/- isovalue).
    spacing : float
        Grid resolution in Bohr (default 0.20 Bohr).
    padding : float
        Spatial boundary padding in Bohr (default 4.5 Bohr).
    title : Optional[str]
        Title for the visualization.

    Returns
    -------
    Dict[str, Any]
        Structured JSON dictionary ready for Three.js rendering via generate_html().
    """
    from phatpsy.basis import get_element_basis
    from phatpsy.hybrids import build_atom_orbitals
    from phatpsy.volumetric import compute_hybrid_orbital_grid

    elem_sym = element.strip().capitalize()
    elem = get_element_basis(elem_sym, basis)

    if isinstance(geometry, str):
        preset = HYBRID_GEOMETRY_PRESETS.get(geometry.lower().strip())
        if preset is None:
            raise ValueError(f"Unknown geometry preset '{geometry}'. Available: {list(HYBRID_GEOMETRY_PRESETS.keys())}")
        sigma_dirs = preset["sigma_dirs"]
        pi_dirs = preset["pi_dirs"]
        geom_name = preset["name"]
        default_partners = preset.get("partners")
    else:
        sigma_dirs, pi_dirs = geometry
        geom_name = "Custom Geometry"
        default_partners = None

    if partners is None:
        partners = default_partners

    # Parse and normalize partners list for each sigma direction
    parsed_partners = []
    r_cov_central = get_covalent_radius_bohr(elem_sym) / BOHR_PER_ANGSTROM
    for s_idx in range(len(sigma_dirs)):
        if partners and s_idx < len(partners):
            p = partners[s_idx]
            if isinstance(p, dict):
                p_elem = str(p.get("element", "H")).strip().capitalize()
                p_len = float(p.get("bond_length_aa", p.get("bond_length", 1.0)))
            elif isinstance(p, (tuple, list)):
                p_elem = str(p[0]).strip().capitalize()
                p_len = float(p[1]) if len(p) > 1 else (r_cov_central + get_covalent_radius_bohr(p_elem) / BOHR_PER_ANGSTROM)
            elif isinstance(p, str):
                p_elem = p.strip().capitalize()
                p_len = round(r_cov_central + get_covalent_radius_bohr(p_elem) / BOHR_PER_ANGSTROM, 3)
            else:
                p_elem, p_len = "H", 1.0
        else:
            p_elem = "H"
            p_len = 1.0
        parsed_partners.append({"element": p_elem, "bond_length_aa": p_len})

    hyb_name = preset.get("hybridization") if isinstance(geometry, str) and preset else None
    delta_dirs = preset.get("delta_dirs", ()) if isinstance(geometry, str) and preset else ()

    orbs = build_atom_orbitals(
        elem=elem,
        spin="up",
        sigma_dirs=sigma_dirs,
        pi_dirs=pi_dirs,
        hybridization=hyb_name,
        delta_dirs=delta_dirs,
    )
    n_orbs = len(orbs)
    partner_labels = [f"{elem_sym}-{p['element']}" for p in parsed_partners]
    orbital_labels = classify_hybrid_orbitals(
        orbs,
        len(sigma_dirs),
        len(pi_dirs),
        partner_names=partner_labels,
        n_delta=len(delta_dirs),
    )

    if selected_orbitals is None or len(selected_orbitals) == 0:
        selected_orbitals = [1] if n_orbs > 1 else [0]
    selected_orbitals = [i for i in selected_orbitals if 0 <= i < n_orbs]
    if not selected_orbitals:
        selected_orbitals = [0]

    # Build atoms and bonds list
    atom_data = []
    bond_data = []
    r_aa = get_covalent_radius_bohr(elem_sym) / BOHR_PER_ANGSTROM
    atom_data.append({
        "index": 0,
        "id": f"{elem_sym}1",
        "element": elem_sym,
        "equivalent_to": None,
        "x": 0.0, "y": 0.0, "z": 0.0,
        "x_bohr": 0.0, "y_bohr": 0.0, "z_bohr": 0.0,
        "radius": round(r_aa, 3),
        "color": get_atom_color(elem_sym),
        "spin": "up",
        "fixed": False,
        "virtual": False,
        "symmetry": None,
    })

    # Add partner/ghost atoms along sigma directions with respective elements and bond lengths
    elem_counts = {elem_sym: 1}
    for s_idx, (s_dir, partner_spec) in enumerate(zip(sigma_dirs, parsed_partners)):
        p_elem = partner_spec["element"]
        bond_len_aa = partner_spec["bond_length_aa"]
        cnt = elem_counts.get(p_elem, 0) + 1
        elem_counts[p_elem] = cnt
        p_id = f"{p_elem}{cnt}"

        p_r_aa = get_covalent_radius_bohr(p_elem) / BOHR_PER_ANGSTROM
        s_unit = s_dir / np.linalg.norm(s_dir)
        pos_aa = s_unit * bond_len_aa
        pos_bohr = pos_aa * BOHR_PER_ANGSTROM
        p_idx = len(atom_data)
        atom_data.append({
            "index": p_idx,
            "id": p_id,
            "element": p_elem,
            "equivalent_to": None,
            "x": round(float(pos_aa[0]), 4),
            "y": round(float(pos_aa[1]), 4),
            "z": round(float(pos_aa[2]), 4),
            "x_bohr": round(float(pos_bohr[0]), 4),
            "y_bohr": round(float(pos_bohr[1]), 4),
            "z_bohr": round(float(pos_bohr[2]), 4),
            "radius": round(p_r_aa * 0.75, 3),
            "color": get_atom_color(p_elem),
            "spin": "down",
            "fixed": False,
            "virtual": True,
            "symmetry": None,
        })
        bond_data.append([0, p_idx])

    surfaces = []
    iso = abs(isovalue)
    multi_mode = len(selected_orbitals) > 1

    for sel_pos, orb_idx in enumerate(selected_orbitals):
        orb = orbs[orb_idx]
        orb_label = orbital_labels[orb_idx]
        grid = compute_hybrid_orbital_grid(
            orb, elem, spacing=spacing, padding=padding,
            title=f"{elem_sym} {orb_label}"
        )

        palette = HYBRID_ORBITAL_PALETTES[sel_pos % len(HYBRID_ORBITAL_PALETTES)]
        pos_color = palette["pos"] if multi_mode else "#00e5ff"
        neg_color = palette["neg"] if multi_mode else "#ff9100"

        # Positive phase
        mesh_pos = grid.extract_isosurface(+iso)
        if len(mesh_pos["vertices"]) > 0:
            surfaces.append({
                "name": f"{orb_label} (+{iso:.3f})",
                "isovalue": +iso,
                "color": pos_color,
                "opacity": 0.35,
                "vertices": np.round(mesh_pos["vertices"] / BOHR_PER_ANGSTROM, 3).tolist(),
                "faces": mesh_pos["faces"].tolist(),
                "normals": np.round(mesh_pos["normals"], 3).tolist(),
                "colors": None,
            })

        # Negative phase
        if show_both_phases:
            mesh_neg = grid.extract_isosurface(-iso)
            if len(mesh_neg["vertices"]) > 0:
                surfaces.append({
                    "name": f"{orb_label} (-{iso:.3f})",
                    "isovalue": -iso,
                    "color": neg_color,
                    "opacity": 0.35,
                    "vertices": np.round(mesh_neg["vertices"] / BOHR_PER_ANGSTROM, 3).tolist(),
                    "faces": mesh_neg["faces"].tolist(),
                    "normals": np.round(mesh_neg["normals"], 3).tolist(),
                    "colors": None,
                })

    disp_title = title or f"{elem_sym} Hybrid Orbitals ({geom_name}, {basis})"
    return {
        "title": disp_title,
        "field_type": "orbital",
        "isovalue": iso,
        "has_property": False,
        "atoms": atom_data,
        "bonds": bond_data,
        "surfaces": surfaces,
        "symmetry_planes": [],
        "symmetry_axes": [],
        "inversion_centers": [],
        "stats": {
            "total_atoms": len(atom_data),
            "spin_up": 1,
            "spin_down": max(0, len(atom_data) - 1),
            "virtual": max(0, len(atom_data) - 1),
            "fixed": 0,
            "surfaces": len(surfaces),
            "element": elem_sym,
            "basis": basis,
            "geometry": geom_name,
            "total_orbitals": n_orbs,
            "selected_orbitals": selected_orbitals,
        },
        "orbital_labels": orbital_labels,
    }


def visualize_hybrid_orbitals(
    element: str = "O",
    basis: str = "DZ",
    geometry: Union[str, Tuple[Sequence[Any], Sequence[Any]]] = "water",
    partners: Optional[Sequence[Union[str, Dict[str, Any], Tuple[Any, ...]]]] = None,
    selected_orbitals: Optional[Sequence[int]] = None,
    isovalue: float = 0.04,
    show_both_phases: bool = True,
    spacing: float = 0.20,
    padding: float = 4.5,
    output_path: Optional[Union[str, Path]] = None,
    auto_open: bool = True,
    title: Optional[str] = None,
) -> str:
    """
    Renders an interactive 3D WebGL visualization of hybridized atomic orbitals in an external web browser.

    Parameters
    ----------
    element : str
        Chemical element symbol (e.g. 'O', 'N', 'C', 'B', 'F').
    basis : str
        Basis set name (e.g. 'DZ', 'ADF-DZ', 'ADF-TZP', 'ADF-TZ2P').
    geometry : Union[str, Tuple[Sequence[Any], Sequence[Any]]]
        Geometry preset ('water', 'ammonia', 'methane', 'ethylene', 'acetylene', 'diatomic')
        or custom tuple `(sigma_dirs, pi_dirs)`.
    partners : Optional[Sequence[Union[str, Dict[str, Any], Tuple[Any, ...]]]]
        Optional list of bonding partners (one for each sigma bond).
    selected_orbitals : Optional[Sequence[int]]
        List of 0-based orbital indices to visualize.
    isovalue : float
        Wavefunction isosurface threshold (default 0.04).
    show_both_phases : bool
        Whether to show both positive and negative phases (+/- isovalue).
    spacing : float
        Spatial grid spacing in Bohr (default 0.20).
    padding : float
        Spatial grid padding in Bohr (default 4.5).
    output_path : Optional[Union[str, Path]]
        Path to save the generated HTML file.
    auto_open : bool
        If True, automatically launches the default web browser (default True).
    title : Optional[str]
        Custom title string.

    Returns
    -------
    str
        Generated HTML content.
    """
    data = generate_hybrid_orbitals_visualization_data(
        element=element,
        basis=basis,
        geometry=geometry,
        partners=partners,
        selected_orbitals=selected_orbitals,
        isovalue=isovalue,
        show_both_phases=show_both_phases,
        spacing=spacing,
        padding=padding,
        title=title,
    )
    html_content = generate_html(data, title=data["title"])

    if output_path:
        out_file = Path(output_path)
    elif auto_open:
        temp_dir = Path(tempfile.gettempdir())
        elem_clean = element.strip().capitalize()
        out_file = temp_dir / f"phatpsy_hybrid_{elem_clean}.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if auto_open:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_hybrid_orbitals(
    element: str = "O",
    basis: str = "DZ",
    geometry: Union[str, Tuple[Sequence[Any], Sequence[Any]]] = "water",
    partners: Optional[Sequence[Union[str, Dict[str, Any], Tuple[Any, ...]]]] = None,
    selected_orbitals: Optional[Sequence[int]] = None,
    isovalue: float = 0.04,
    show_both_phases: bool = True,
    spacing: float = 0.20,
    padding: float = 4.5,
    height: int = 600,
    in_browser: bool = False,
    title: Optional[str] = None,
) -> Any:
    """
    Displays an interactive 3D WebGL rendering of hybridized atomic orbitals inline in a Jupyter notebook
    or launches an external browser window.

    Parameters
    ----------
    element : str
        Chemical element symbol (e.g. 'O', 'N', 'C', 'B', 'F').
    basis : str
        Basis set name (e.g. 'DZ', 'ADF-DZ', 'ADF-TZP', 'ADF-TZ2P').
    geometry : Union[str, Tuple[Sequence[Any], Sequence[Any]]]
        Geometry preset ('water', 'ammonia', 'methane', 'ethylene', 'acetylene', 'diatomic')
        or custom tuple `(sigma_dirs, pi_dirs)`.
    partners : Optional[Sequence[Union[str, Dict[str, Any], Tuple[Any, ...]]]]
        Optional list of bonding partners (one for each sigma bond).
    selected_orbitals : Optional[Sequence[int]]
        List of 0-based orbital indices to visualize.
    isovalue : float
        Wavefunction isosurface threshold (default 0.04).
    show_both_phases : bool
        Whether to show both positive and negative phases (+/- isovalue).
    spacing : float
        Spatial grid spacing in Bohr (default 0.20).
    padding : float
        Spatial grid padding in Bohr (default 4.5).
    height : int
        IFrame viewport height in pixels (default 600).
    in_browser : bool
        If True, opens the 3D visualizer in your default web browser instead of inline.
    title : Optional[str]
        Custom title string.

    Returns
    -------
    IPython.display.HTML
        Rendered interactive Three.js 3D WebGL viewer or status badge if launched in browser.
    """
    if in_browser:
        visualize_hybrid_orbitals(
            element=element,
            basis=basis,
            geometry=geometry,
            partners=partners,
            selected_orbitals=selected_orbitals,
            isovalue=isovalue,
            show_both_phases=show_both_phases,
            spacing=spacing,
            padding=padding,
            auto_open=True,
            title=title,
        )
        elem_sym = element.strip().capitalize()
        badge_msg = f"Opened 3D WebGL visualizer for {elem_sym} in default web browser."
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
                from IPython.display import HTML
                return HTML(
                    f'<div style="padding: 10px 16px; background: rgba(56, 189, 248, 0.12); '
                    f'border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 6px; '
                    f'color: #38bdf8; font-family: sans-serif; font-size: 13px; display: inline-flex; align-items: center; gap: 8px;">'
                    f'<span>🌐</span> <span>Opened 3D WebGL visualizer for <b>{elem_sym}</b> in default web browser.</span>'
                    f'</div>'
                )
        except ImportError:
            return badge_msg

    try:
        import html
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            data = generate_hybrid_orbitals_visualization_data(
                element=element,
                basis=basis,
                geometry=geometry,
                partners=partners,
                selected_orbitals=selected_orbitals,
                isovalue=isovalue,
                show_both_phases=show_both_phases,
                spacing=spacing,
                padding=padding,
                title=title,
            )
            html_code = generate_html(data, title=data["title"])
            escaped_html = html.escape(html_code, quote=True)
            iframe_html = (
                f'<div style="width:100%; border-radius:8px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
                f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
                f'sandbox="allow-scripts allow-same-origin allow-popups" '
                f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
                f'</div>'
            )
            return HTML(iframe_html)
    except ImportError:
        raise RuntimeError("IPython is required to use show_hybrid_orbitals() in Jupyter notebooks.")


# ==============================================================================
# Stepwise Valence-Bond Molecular Assembler 3D WebGL UI (Phase 14, M14.4)
# ==============================================================================

def generate_assembler_html(assembler: Any, title: str = "Valence-Bond Molecular Assembler") -> str:
    """
    Generates a full interactive Three.js HTML application for click-to-build molecular assembly.
    """
    import json

    nodes_data = []
    for node in assembler.nodes.values():
        nodes_data.append({
            "id": node.id,
            "element": node.element,
            "position": (node.position / BOHR_PER_ANGSTROM).tolist(),
            "hybridization": node.hybridization,
            "slots": [
                {
                    "index": s.index,
                    "slot_type": s.slot_type.value,
                    "direction": s.direction.tolist(),
                    "target_atom_id": s.target_atom_id,
                    "target_slot_index": s.target_slot_index,
                    "bond_order": s.bond_order,
                    "placeholder_pos": (s.placeholder_pos / BOHR_PER_ANGSTROM).tolist() if s.placeholder_pos is not None else None,
                }
                for s in node.slots
            ]
        })

    bonds_data = [
        {"a1": a1, "s1": s1, "a2": a2, "s2": s2, "order": order}
        for (a1, s1, a2, s2, order) in assembler.bonds
    ]

    init_state_json = json.dumps({"nodes": nodes_data, "bonds": bonds_data})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      display: flex;
      flex-direction: column;
    }}
    #canvas-stage {{
      position: relative;
      flex: 1 1 auto;
      min-height: 0;
      width: 100%;
      overflow: hidden;
    }}
    #canvas-container {{ width: 100%; height: 100%; position: absolute; top: 0; left: 0; }}
    .header-bar {{
      position: relative;
      flex: 0 0 auto;
      width: 100%;
      padding: 8px 12px;
      background: rgba(15, 23, 42, 0.94);
      border-bottom: 1px solid rgba(255, 255, 255, 0.12);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      z-index: 10;
    }}
    .panel {{
      background: rgba(15, 23, 42, 0.88);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 8px;
      padding: 8px 12px;
      pointer-events: auto;
      box-shadow: 0 4px 16px rgba(0,0,0,0.4);
      max-width: 100%;
    }}
    .header-bar .panel {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      box-shadow: none;
      padding: 6px 10px;
    }}
    .btn {{
      background: #1e293b; color: #f8fafc;
      border: 1px solid rgba(255,255,255,0.2);
      border-radius: 6px; padding: 5px 10px;
      cursor: pointer; font-size: 12.5px; font-weight: 500;
      transition: all 0.15s ease;
    }}
    .btn:hover {{ background: #334155; border-color: rgba(255,255,255,0.4); }}
    .btn-primary {{ background: #2563eb; border-color: #3b82f6; }}
    .btn-primary:hover {{ background: #1d4ed8; }}
    .btn-success {{ background: #059669; border-color: #10b981; }}
    .btn-success:hover {{ background: #047857; }}
    .badge {{
      display: inline-block; padding: 3px 8px; border-radius: 9999px;
      background: #334155; font-size: 12px; font-weight: 600; color: #94a3b8;
    }}
    #attach-modal {{
      position: absolute; bottom: 16px; left: 50%; transform: translateX(-50%);
      width: min(360px, calc(100% - 20px));
      max-height: calc(100% - 24px);
      overflow-y: auto;
      display: none; z-index: 20;
    }}
    .elem-grid {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 8px 0;
    }}
    .select-input {{
      width: 100%; background: #1e293b; color: #f8fafc;
      border: 1px solid rgba(255,255,255,0.2); border-radius: 6px;
      padding: 6px 8px; font-size: 13px; margin: 6px 0 10px 0;
    }}
    .help-hint {{
      position: absolute; bottom: 12px; left: 12px; right: 12px; pointer-events: none;
      font-size: 12px; color: #94a3b8; max-width: 520px;
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div class="header-bar">
    <div class="panel">
      <span style="font-weight:700; font-size:14px; letter-spacing:0.5px;">PHATPSY 2.0</span>
      <span style="font-size:13px; color:#cbd5e1;">Molecular Assembler</span>
      <span id="atom-badge" class="badge">Loading...</span>
    </div>
    <div class="panel">
      <button id="btn-cap-all" class="btn btn-success">Cap All with H</button>
      <button id="btn-download-yaml" class="btn">Export Deck (YAML)</button>
      <button id="btn-download-xyz" class="btn">Export XYZ</button>
      <button id="btn-reset-view" class="btn">Reset View</button>
    </div>
  </div>

  <div id="canvas-stage">
  <div id="canvas-container"></div>

  <div class="help-hint panel">
    Tip: Click any translucent <span style="color:#38bdf8; font-weight:bold;">(+) placeholder sphere</span> to attach an atom or cap with hydrogen.
  </div>

  <div id="attach-modal" class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
      <span id="modal-title" style="font-weight:700; font-size:14px; color:#38bdf8;">Attach Atom</span>
      <button id="btn-close-modal" style="background:none; border:none; color:#94a3b8; cursor:pointer; font-size:16px;">&times;</button>
    </div>
    <div style="font-size:12px; color:#94a3b8; margin-bottom:6px;">Target: <strong id="modal-target" style="color:#f8fafc;">C1 (Slot #0)</strong></div>
    
    <label style="font-size:12px; font-weight:600;">Element:</label>
    <div class="elem-grid" id="elem-btns">
      <button class="btn btn-elem active" data-elem="C">C</button>
      <button class="btn btn-elem" data-elem="N">N</button>
      <button class="btn btn-elem" data-elem="O">O</button>
      <button class="btn btn-elem" data-elem="H">H</button>
      <button class="btn btn-elem" data-elem="F">F</button>
      <button class="btn btn-elem" data-elem="Cl">Cl</button>
      <button class="btn btn-elem" data-elem="P">P</button>
      <button class="btn btn-elem" data-elem="S">S</button>
    </div>

    <label style="font-size:12px; font-weight:600;">Hybridization:</label>
    <select id="modal-hyb" class="select-input">
      <option value="sp3">sp³ (Tetrahedral)</option>
      <option value="sp2">sp² (Trigonal Planar)</option>
      <option value="sp">sp (Linear)</option>
      <option value="sp3_pyramidal">sp³ Pyramidal (1 Lone Pair)</option>
      <option value="sp3_bent">sp³ Bent (2 Lone Pairs)</option>
      <option value="dsp2">dsp² (Square Planar)</option>
      <option value="d2sp3">d²sp³ (Octahedral)</option>
      <option value="delta">delta (Face-to-Face 4-Lobe)</option>
      <option value="terminal">Terminal (Hydrogen / Halogen)</option>
    </select>

    <label style="font-size:12px; font-weight:600;">Conformation:</label>
    <div style="display:flex; gap:16px; margin:6px 0 12px 0; font-size:13px;">
      <label><input type="radio" name="conf" value="staggered" checked> Staggered (60°)</label>
      <label><input type="radio" name="conf" value="eclipsed"> Eclipsed (0°)</label>
    </div>

    <div style="display:flex; gap:8px;">
      <button id="btn-modal-attach" class="btn btn-primary" style="flex:1;">Attach</button>
      <button id="btn-modal-cap" class="btn btn-success" style="flex:1;">Cap with H</button>
    </div>
  </div>
  </div>

  <script>
    const INITIAL_STATE = {init_state_json};
    const CPK_COLORS = {{
      "H": 0xffffff, "C": 0x475569, "N": 0x3b82f6, "O": 0xef4444,
      "F": 0x10b981, "Cl": 0x22c55e, "Br": 0xb45309, "I": 0x7c3aed,
      "P": 0xf97316, "S": 0xeab308, "Si": 0x06b6d4, "Cr": 0x8b5cf6,
      "Mo": 0xa855f7, "Re": 0xec4899, "default": 0x94a3b8
    }};
    const CPK_RADII = {{
      "H": 0.28, "C": 0.42, "N": 0.40, "O": 0.38, "F": 0.35,
      "Cl": 0.48, "Br": 0.52, "I": 0.56, "P": 0.48, "S": 0.46,
      "Si": 0.50, "Cr": 0.52, "default": 0.40
    }};

    let scene, camera, renderer, controls;
    let atomGroup, bondGroup, placeholderGroup;
    let state = JSON.parse(JSON.stringify(INITIAL_STATE));
    let selectedPlaceholder = null;
    let selectedElem = "C";

    function init() {{
      const container = document.getElementById("canvas-container");
      scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0f172a);

      const initW = container.clientWidth || window.innerWidth;
      const initH = container.clientHeight || window.innerHeight;
      camera = new THREE.PerspectiveCamera(45, initW / (initH || 1), 0.1, 1000);
      camera.position.set(0, 4, 10);

      renderer = new THREE.WebGLRenderer({{ antialias: true }});
      renderer.setSize(initW, initH);
      renderer.setPixelRatio(window.devicePixelRatio);
      container.appendChild(renderer.domElement);

      controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.05;

      const ambLight = new THREE.AmbientLight(0xffffff, 0.7);
      scene.add(ambLight);
      const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
      dirLight1.position.set(10, 20, 15);
      scene.add(dirLight1);
      const dirLight2 = new THREE.DirectionalLight(0x38bdf8, 0.3);
      dirLight2.position.set(-10, -10, -10);
      scene.add(dirLight2);

      atomGroup = new THREE.Group();
      bondGroup = new THREE.Group();
      placeholderGroup = new THREE.Group();
      scene.add(atomGroup);
      scene.add(bondGroup);
      scene.add(placeholderGroup);

      renderMolecule();
      setupEvents();
      animate();
    }}

    function renderMolecule() {{
      while(atomGroup.children.length) atomGroup.remove(atomGroup.children[0]);
      while(bondGroup.children.length) bondGroup.remove(bondGroup.children[0]);
      while(placeholderGroup.children.length) placeholderGroup.remove(placeholderGroup.children[0]);

      let openCount = 0;
      const idToNode = {{}};

      state.nodes.forEach(node => {{
        idToNode[node.id] = node;
        const color = CPK_COLORS[node.element] || CPK_COLORS.default;
        const radius = CPK_RADII[node.element] || CPK_RADII.default;
        const geom = new THREE.SphereGeometry(radius, 32, 32);
        const mat = new THREE.MeshStandardMaterial({{ color: color, roughness: 0.3, metalness: 0.1 }});
        const mesh = new THREE.Mesh(geom, mat);
        mesh.position.set(...node.position);
        atomGroup.add(mesh);

        // Placeholders
        (node.slots || []).forEach(slot => {{
          if (slot.slot_type === "placeholder" && slot.placeholder_pos) {{
            openCount++;
            const pGeom = new THREE.SphereGeometry(0.18, 16, 16);
            const pMat = new THREE.MeshStandardMaterial({{
              color: 0x38bdf8,
              transparent: true,
              opacity: 0.65,
              roughness: 0.2,
              wireframe: false
            }});
            const pMesh = new THREE.Mesh(pGeom, pMat);
            pMesh.position.set(...slot.placeholder_pos);
            pMesh.userData = {{ parentId: node.id, slotIndex: slot.index }};
            placeholderGroup.add(pMesh);

            // Connect dotted line from parent to placeholder
            const lineGeom = new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(...node.position),
              new THREE.Vector3(...slot.placeholder_pos)
            ]);
            const lineMat = new THREE.LineDashedMaterial({{ color: 0x38bdf8, dashSize: 0.1, gapSize: 0.05, transparent: true, opacity: 0.4 }});
            const line = new THREE.Line(lineGeom, lineMat);
            line.computeLineDistances();
            placeholderGroup.add(line);
          }}
        }});
      }});

      // Bonds
      state.bonds.forEach(b => {{
        const n1 = idToNode[b.a1];
        const n2 = idToNode[b.a2];
        if (!n1 || !n2) return;
        const p1 = new THREE.Vector3(...n1.position);
        const p2 = new THREE.Vector3(...n2.position);
        const dist = p1.distanceTo(p2);
        const cylGeom = new THREE.CylinderGeometry(0.08, 0.08, dist, 16);
        const cylMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.4 }});
        const cyl = new THREE.Mesh(cylGeom, cylMat);
        cyl.position.copy(p1).add(p2).multiplyScalar(0.5);
        cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), p2.clone().sub(p1).normalize());
        bondGroup.add(cyl);
      }});

      document.getElementById("atom-badge").innerText = `${{state.nodes.length}} atoms | ${{state.bonds.length}} bonds | ${{openCount}} open slots`;
    }}

    function setupEvents() {{
      const raycaster = new THREE.Raycaster();
      const mouse = new THREE.Vector2();

      const syncSize = () => {{
        const container = document.getElementById("canvas-container");
        const w = (container && container.clientWidth) || window.innerWidth;
        const h = (container && container.clientHeight) || window.innerHeight;
        if (w > 0 && h > 0) {{
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }}
      }};
      window.addEventListener("resize", syncSize);
      if (typeof ResizeObserver !== "undefined") {{
        const c = document.getElementById("canvas-container");
        if (c) new ResizeObserver(syncSize).observe(c);
      }}

      renderer.domElement.addEventListener("pointerdown", (event) => {{
        const rect = renderer.domElement.getBoundingClientRect();
        mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(mouse, camera);
        const intersects = raycaster.intersectObjects(placeholderGroup.children);
        if (intersects.length > 0 && intersects[0].object.userData.parentId) {{
          openAttachModal(intersects[0].object.userData);
        }}
      }});

      // Element button clicks
      document.querySelectorAll(".btn-elem").forEach(btn => {{
        btn.addEventListener("click", () => {{
          document.querySelectorAll(".btn-elem").forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          selectedElem = btn.getAttribute("data-elem");
          if (selectedElem === "H" || selectedElem === "F" || selectedElem === "Cl") {{
            document.getElementById("modal-hyb").value = "terminal";
          }} else if (selectedElem === "O" || selectedElem === "S") {{
            document.getElementById("modal-hyb").value = "sp3_bent";
          }} else if (selectedElem === "N" || selectedElem === "P") {{
            document.getElementById("modal-hyb").value = "sp3_pyramidal";
          }} else {{
            document.getElementById("modal-hyb").value = "sp3";
          }}
        }});
      }});

      document.getElementById("btn-close-modal").addEventListener("click", closeAttachModal);

      document.getElementById("btn-modal-cap").addEventListener("click", () => {{
        if (!selectedPlaceholder) return;
        attachToPlaceholder(selectedPlaceholder.parentId, selectedPlaceholder.slotIndex, "H", null);
        closeAttachModal();
      }});

      document.getElementById("btn-modal-attach").addEventListener("click", () => {{
        if (!selectedPlaceholder) return;
        const hyb = document.getElementById("modal-hyb").value;
        const conf = document.querySelector('input[name="conf"]:checked').value;
        attachToPlaceholder(selectedPlaceholder.parentId, selectedPlaceholder.slotIndex, selectedElem, hyb === "terminal" ? null : hyb, conf);
        closeAttachModal();
      }});

      document.getElementById("btn-cap-all").addEventListener("click", capAllPlaceholders);

      document.getElementById("btn-download-yaml").addEventListener("click", downloadDeckYAML);
      document.getElementById("btn-download-xyz").addEventListener("click", downloadXYZ);
      document.getElementById("btn-reset-view").addEventListener("click", () => {{
        camera.position.set(0, 4, 10);
        controls.target.set(0, 0, 0);
      }});
    }}

    function openAttachModal(targetData) {{
      selectedPlaceholder = targetData;
      document.getElementById("modal-target").innerText = `${{targetData.parentId}} (Slot #${{targetData.slotIndex}})`;
      document.getElementById("attach-modal").style.display = "block";
    }}

    function closeAttachModal() {{
      document.getElementById("attach-modal").style.display = "none";
      selectedPlaceholder = null;
    }}

    function attachToPlaceholder(pId, slotIdx, elem, hyb, conf) {{
      const pNode = state.nodes.find(n => n.id === pId);
      if (!pNode) return;
      const slot = pNode.slots.find(s => s.index === slotIdx);
      if (!slot) return;

      const elemCount = state.nodes.filter(n => n.element === elem).length + 1;
      const newId = `${{elem}}${{elemCount}}`;
      const bondLen = 1.09; // AA
      const newPos = [
        pNode.position[0] + slot.direction[0] * bondLen,
        pNode.position[1] + slot.direction[1] * bondLen,
        pNode.position[2] + slot.direction[2] * bondLen,
      ];

      // Mark slot as bonded
      slot.slot_type = "bonding";
      slot.target_atom_id = newId;

      const newSlots = [];
      if (hyb === "sp3") {{
        // Add 3 open arms
        const u = slot.direction;
        const p1 = [u[1], -u[0], 0]; // perp
        newSlots.push({{ index: 0, slot_type: "bonding", direction: [-u[0], -u[1], -u[2]] }});
        newSlots.push({{ index: 1, slot_type: "placeholder", direction: [u[0]*0.33 + 0.94, u[1], u[2]], placeholder_pos: [newPos[0]+1, newPos[1], newPos[2]] }});
        newSlots.push({{ index: 2, slot_type: "placeholder", direction: [u[0]*0.33 - 0.47, u[1]+0.81, u[2]], placeholder_pos: [newPos[0]-0.5, newPos[1]+0.8, newPos[2]] }});
        newSlots.push({{ index: 3, slot_type: "placeholder", direction: [u[0]*0.33 - 0.47, u[1]-0.81, u[2]], placeholder_pos: [newPos[0]-0.5, newPos[1]-0.8, newPos[2]] }});
      }}

      state.nodes.push({{
        id: newId,
        element: elem,
        position: newPos,
        hybridization: hyb,
        slots: newSlots
      }});
      state.bonds.push({{ a1: pId, s1: slotIdx, a2: newId, s2: 0, order: 1 }});
      renderMolecule();
    }}

    function capAllPlaceholders() {{
      const toCap = [];
      state.nodes.forEach(n => {{
        (n.slots || []).forEach(s => {{
          if (s.slot_type === "placeholder") toCap.push({{ pId: n.id, sIdx: s.index }});
        }});
      }});
      toCap.forEach(item => attachToPlaceholder(item.pId, item.sIdx, "H", null));
    }}

    function downloadXYZ() {{
      let text = `${{state.nodes.length}}\\nPHATPSY 2.0 Assembled Molecule\\n`;
      state.nodes.forEach(n => {{
        text += `${{n.element.padEnd(4)}} ${{n.position[0].toFixed(6).padStart(12)}} ${{n.position[1].toFixed(6).padStart(12)}} ${{n.position[2].toFixed(6).padStart(12)}}\\n`;
      }});
      downloadFile(text, "assembled_molecule.xyz", "text/plain");
    }}

    function downloadDeckYAML() {{
      let yaml = `title: "Assembled Molecule (PHATPSY 2.0)"\\ncontrol:\\n  convergence: 1.0e-6\\ngeometry:\\n`;
      state.nodes.forEach(n => {{
        const bX = (n.position[0] * 1.88972612).toFixed(6);
        const bY = (n.position[1] * 1.88972612).toFixed(6);
        const bZ = (n.position[2] * 1.88972612).toFixed(6);
        yaml += `  - id: "${{n.id}}"\\n    element: "${{n.element}}"\\n    xyz: [${{bX}}, ${{bY}}, ${{bZ}}]\\n`;
        if (n.hybridization) yaml += `    hybridization: "${{n.hybridization}}"\\n`;
      }});
      downloadFile(yaml, "assembled_deck.yaml", "text/yaml");
    }}

    function downloadFile(content, fileName, contentType) {{
      const a = document.createElement("a");
      const file = new Blob([content], {{ type: contentType }});
      a.href = URL.createObjectURL(file);
      a.download = fileName;
      a.click();
      URL.revokeObjectURL(a.href);
    }}

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}

    window.onload = init;
  </script>
</body>
</html>
"""


def visualize_assembler(
    assembler: Any,
    output_path: Optional[Union[str, Path]] = None,
    auto_open: bool = False,
    title: str = "PHATPSY Valence-Bond Molecular Assembler",
) -> str:
    """
    Exports the assembled molecule into a standalone interactive 3D WebGL HTML viewer.
    """
    html_content = generate_assembler_html(assembler, title=title)
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html_content, encoding="utf-8")
        if auto_open:
            import webbrowser
            webbrowser.open(f"file://{{p.resolve()}}")
    return html_content


def show_assembler(assembler: Any, height: int = 600, in_browser: bool = False):
    """
    Displays the interactive 3D molecular assembler inside a Jupyter notebook or browser.
    """
    badge_msg = f"PHATPSY 3D Assembler: {len(assembler.nodes)} atoms, {len(assembler.bonds)} bonds, {len(assembler.get_open_slots())} open slots."
    if in_browser:
        import tempfile
        import webbrowser
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
            f.write(generate_assembler_html(assembler))
            tmp_path = f.name
        try:
            webbrowser.open(f"file://{tmp_path}")
            return badge_msg
        except Exception:
            return badge_msg

    try:
        import html
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            html_code = generate_assembler_html(assembler)
            escaped_html = html.escape(html_code, quote=True)
            iframe_html = (
                f'<div style="width:100%; border-radius:8px; overflow:hidden; border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
                f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
                f'sandbox="allow-scripts allow-same-origin allow-popups" '
                f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
                f'</div>'
            )
            return HTML(iframe_html)
    except ImportError:
        return badge_msg


def generate_vb_orbitals_visualization_data(
    calculation_results: Union[Dict[str, Any], Any],
    orbital_indices: Optional[Sequence[int]] = None,
    orthonormal: bool = False,
    isovalue: float = 0.05,
    spacing: float = 0.25,
    padding: float = 4.0,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build structured JSON mesh data (+/- phase lobes) for Localized VB orbitals.
    """
    import numpy as np
    from phatpsy.volumetric import compute_vb_orbital_grid

    res = calculation_results
    vb_orbs = res.get("localized_orbitals")
    if vb_orbs is None or len(vb_orbs) == 0:
        raise ValueError("calculation_results must include 'localized_orbitals'.")
    vb_arr = np.asarray(vb_orbs, dtype=float)
    n_vb = vb_arr.shape[0]
    roles = res.get("vb_roles") or [f"vb-{i + 1}" for i in range(n_vb)]
    oac_map = res.get("own_atom_character") or {}
    binfo = res.get("basis_info") or {}
    iatomx = binfo.get("iatomx")
    deck = res.get("deck") or getattr(calculation_results, "deck", None)

    coords = np.asarray(res["atom_coordinates"], dtype=float)
    natom = coords.shape[1]
    atoms_list = []
    if deck is not None and hasattr(deck, "geometry"):
        deck_vis = generate_visualization_data(deck)
        atom_data = deck_vis["atoms"]
        bond_data = deck_vis["bonds"]
        stats_base = deck_vis["stats"]
        control_dict = deck_vis.get("control", {})
    else:
        for idx in range(natom):
            elem = f"Z{int(round(res['atom_charges'][0, idx]))}" if "atom_charges" in res else "X"
            atoms_list.append(AtomConfig(id=f"{elem}{idx + 1}", element=elem, xyz=coords[:, idx].tolist()))
        deck_vis = generate_visualization_data(atoms_list)
        atom_data = deck_vis["atoms"]
        bond_data = deck_vis["bonds"]
        stats_base = deck_vis["stats"]
        control_dict = {
            "method": res.get("method", "localized_vb"),
            "domain_mode": res.get("domain_mode", "bond_local"),
        }

    # Precompute 1-based orbital selection and per-orbital own-atom character label
    if orbital_indices is None:
        roles_lower = [
            str(roles[k] if k < len(roles) else f"vb-{k + 1}").strip().lower()
            for k in range(n_vb)
        ]
        has_inactive = any(r == "inactive" for r in roles_lower)
        has_active = any(r != "inactive" for r in roles_lower)
        if has_inactive and has_active:
            visible_set = {k + 1 for k, r in enumerate(roles_lower) if r != "inactive"}
        else:
            visible_set = set(range(1, n_vb + 1))
    else:
        visible_set = {int(i) for i in orbital_indices}
    iso = abs(float(isovalue))
    surfaces = []
    orbital_items = []
    orbital_labels = []

    for orb_1 in range(1, n_vb + 1):
        k = orb_1 - 1
        role = roles[k] if k < len(roles) else f"vb-{orb_1}"
        # Identify dominant atom and retrieve own-atom character summary if available
        dom_aid = ""
        oac_suffix = ""
        if iatomx is not None and k < vb_arr.shape[0]:
            dom_ao = int(np.argmax(np.abs(vb_arr[k])))
            ia0 = int(iatomx[dom_ao]) - 1
            if 0 <= ia0 < len(atom_data):
                dom_aid = atom_data[ia0].get("id", f"A{ia0 + 1}")
                atom_oacs = oac_map.get(dom_aid)
                if atom_oacs:
                    oac_suffix = f", own-atom={float(np.mean(atom_oacs)):.3f}"
        loc_tag = f" ({dom_aid}{oac_suffix})" if dom_aid else (f" ({oac_suffix.lstrip(', ')})" if oac_suffix else "")
        label = f"#{orb_1} {role}{loc_tag}"
        is_vis = orb_1 in visible_set
        orbital_labels.append(label)
        orbital_items.append({"index": k, "label": label, "role": str(role), "visible": is_vis})

        grid = compute_vb_orbital_grid(
            res,
            orbital_index=orb_1,
            orthonormal=orthonormal,
            spacing=spacing,
            padding=padding,
        )
        mesh_pos = grid.extract_isosurface(+iso)
        if len(mesh_pos["vertices"]) > 0:
            surfaces.append({
                "name": f"{label} (+{iso:.3f})",
                "orbital_index": k,
                "visible": is_vis,
                "isovalue": +iso,
                "color": "#00e5ff",
                "opacity": 0.35,
                "vertices": np.round(mesh_pos["vertices"] / BOHR_PER_ANGSTROM, 3).tolist(),
                "faces": mesh_pos["faces"].tolist(),
                "normals": np.round(mesh_pos["normals"], 2).tolist(),
                "colors": None,
            })
        mesh_neg = grid.extract_isosurface(-iso)
        if len(mesh_neg["vertices"]) > 0:
            surfaces.append({
                "name": f"{label} (-{iso:.3f})",
                "orbital_index": k,
                "visible": is_vis,
                "isovalue": -iso,
                "color": "#ff9100",
                "opacity": 0.35,
                "vertices": np.round(mesh_neg["vertices"] / BOHR_PER_ANGSTROM, 3).tolist(),
                "faces": mesh_neg["faces"].tolist(),
                "normals": np.round(mesh_neg["normals"], 2).tolist(),
                "colors": None,
            })

    stats = dict(stats_base)
    stats["surfaces"] = len(surfaces)
    return {
        "title": title or f"PHATPSY Localized VB Orbitals ({res.get('domain_mode', 'bond_local')})",
        "field_type": "orbital",
        "isovalue": iso,
        "has_property": False,
        "atoms": atom_data,
        "bonds": bond_data,
        "control": control_dict,
        "surfaces": surfaces,
        "symmetry_planes": [],
        "symmetry_axes": [],
        "inversion_centers": [],
        "stats": stats,
        "orbital_labels": orbital_labels,
        "vb_orbital_items": orbital_items,
    }


def visualize_vb_orbitals(
    calculation_results: Union[Dict[str, Any], Any],
    orbital_indices: Optional[Sequence[int]] = None,
    orthonormal: bool = False,
    isovalue: float = 0.05,
    spacing: float = 0.25,
    padding: float = 4.0,
    output_path: Optional[Union[str, Path]] = None,
    auto_open: bool = False,
    title: Optional[str] = None,
) -> str:
    """
    Render an interactive 3D WebGL viewer of localized VB orbitals (+/- phases)
    with per-orbital toggle checkboxes labeled by role and own-atom character.
    """
    data = generate_vb_orbitals_visualization_data(
        calculation_results=calculation_results,
        orbital_indices=orbital_indices,
        orthonormal=orthonormal,
        isovalue=isovalue,
        spacing=spacing,
        padding=padding,
        title=title,
    )
    html_content = generate_html(data, title=data["title"])
    if output_path:
        out_file = Path(output_path)
    elif auto_open:
        out_file = Path(tempfile.gettempdir()) / "phatpsy_vb_orbitals.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if auto_open:
            webbrowser.open(out_file.resolve().as_uri())

    return html_content


_VB_ORBITALS_INLINE_SCRIPT_TEMPLATE = r"""
<script>
(function() {
  var UID = "__UID__";
  var DEFAULT_HEIGHT = __HEIGHT__;
  var MOL_DATA = __PAYLOAD__;

  var root = document.getElementById(UID + "_root");
  var canvas = document.getElementById(UID + "_canvas");
  var hud = document.getElementById(UID + "_hud");
  if (!root || !canvas || !hud) return;

  var backendBadge = document.getElementById(UID + "_backend");
  var toggleSurf = document.getElementById(UID + "_toggle_surf");
  var opacitySlider = document.getElementById(UID + "_opacity");
  var opacityVal = document.getElementById(UID + "_opac_val");
  var toggleWire = document.getElementById(UID + "_toggle_wire");
  var toggleBonds = document.getElementById(UID + "_toggle_bonds");
  var toggleLabels = document.getElementById(UID + "_toggle_labels");
  var btnReset = document.getElementById(UID + "_btn_reset");
  var btnAll = document.getElementById(UID + "_btn_all");
  var btnActive = document.getElementById(UID + "_btn_active");
  var btnNone = document.getElementById(UID + "_btn_none");

  var atoms = MOL_DATA.atoms || [];
  var bonds = MOL_DATA.bonds || [];
  var rawSurfaces = MOL_DATA.surfaces || [];
  var orbitalItems = MOL_DATA.vb_orbital_items || [];

  var orbVisible = {};
  for (var i = 0; i < orbitalItems.length; i++) {
    orbVisible[orbitalItems[i].index] = (orbitalItems[i].visible !== false);
  }

  // Center coordinates around atomic centroid
  var cx = 0, cy = 0, cz = 0;
  if (atoms.length > 0) {
    for (var i = 0; i < atoms.length; i++) {
      cx += atoms[i].x || 0;
      cy += atoms[i].y || 0;
      cz += atoms[i].z || 0;
    }
    cx /= atoms.length;
    cy /= atoms.length;
    cz /= atoms.length;
  }

  var maxDist = 2.6;
  for (var i = 0; i < atoms.length; i++) {
    var dx = (atoms[i].x || 0) - cx;
    var dy = (atoms[i].y || 0) - cy;
    var dz = (atoms[i].z || 0) - cz;
    var da = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.6;
    if (da > maxDist) maxDist = da;
  }
  for (var si = 0; si < rawSurfaces.length; si++) {
    var sv = rawSurfaces[si].vertices || [];
    var step = Math.max(1, Math.floor(sv.length / 200));
    for (var vi = 0; vi < sv.length; vi += step) {
      var vx = sv[vi][0] - cx;
      var vy = sv[vi][1] - cy;
      var vz = sv[vi][2] - cz;
      var dv = Math.sqrt(vx * vx + vy * vy + vz * vz);
      if (dv > maxDist) maxDist = dv;
    }
  }

  var defaultYaw = 0.55;
  var defaultPitch = 0.35;
  var defaultDist = Math.max(5.5, maxDist * 3.6);
  var rotY = defaultYaw;
  var rotX = defaultPitch;
  var camDist = defaultDist;
  var panX = 0.0;
  var panY = 0.0;

  var showSurfaces = toggleSurf ? !!toggleSurf.checked : true;
  var surfaceOpacity = opacitySlider ? parseFloat(opacitySlider.value) : 0.35;
  var wireframe = toggleWire ? !!toggleWire.checked : true;
  var showBonds = toggleBonds ? !!toggleBonds.checked : true;
  var showLabels = toggleLabels ? !!toggleLabels.checked : true;
  var dirty = true;

  function hexToRgb01(hex) {
    if (!hex || typeof hex !== "string") return [0.22, 0.74, 0.97];
    var h = hex.replace("#", "");
    if (h.length === 3) {
      h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    }
    var n = parseInt(h, 16);
    if (isNaN(n)) return [0.22, 0.74, 0.97];
    return [((n >> 16) & 255) / 255.0, ((n >> 8) & 255) / 255.0, (n & 255) / 255.0];
  }

  // Column-major 4x4 matrix math
  function mat4Identity() {
    var m = new Float32Array(16);
    m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
    return m;
  }

  function mat4Perspective(fovyRad, aspect, near, far) {
    var f = 1.0 / Math.tan(fovyRad * 0.5);
    var nf = 1.0 / (near - far);
    var m = new Float32Array(16);
    m[0] = f / Math.max(0.05, aspect);
    m[5] = f;
    m[10] = (far + near) * nf;
    m[11] = -1.0;
    m[14] = 2.0 * far * near * nf;
    return m;
  }

  function mat4Mul(a, b) {
    var out = new Float32Array(16);
    for (var col = 0; col < 4; col++) {
      var b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
      out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function mat4View(yaw, pitch, dist, px, py) {
    var cy = Math.cos(yaw), sy = Math.sin(yaw);
    var cxv = Math.cos(pitch), sx = Math.sin(pitch);
    // R = R_x(pitch) * R_y(yaw)
    var m = new Float32Array(16);
    m[0] = cy;        m[1] = sx * sy;  m[2] = -cxv * sy; m[3] = 0;
    m[4] = 0;         m[5] = cxv;      m[6] = sx;        m[7] = 0;
    m[8] = sy;        m[9] = -sx * cy; m[10] = cxv * cy; m[11] = 0;
    m[12] = -px;      m[13] = -py;     m[14] = -dist;    m[15] = 1;
    return m;
  }

  function mat4FromTRS(tx, ty, tz, rx, ry, rz, ux, uy, uz, sValX, sValY, sValZ) {
    // Basis vectors rx, ry, rz (unit orthogonal axes scaled by sValX, sValY, sValZ) and translation
    var m = new Float32Array(16);
    m[0] = rx * sValX; m[1] = ry * sValX; m[2] = rz * sValX; m[3] = 0;
    m[4] = ux * sValY; m[5] = uy * sValY; m[6] = uz * sValY; m[7] = 0;
    var bx = ry * uz - rz * uy;
    var by = rz * ux - rx * uz;
    var bz = rx * uy - ry * ux;
    m[8]  = bx * sValZ; m[9]  = by * sValZ; m[10] = bz * sValZ; m[11] = 0;
    m[12] = tx;         m[13] = ty;         m[14] = tz;         m[15] = 1;
    return m;
  }

  function mat4UniformScaleTranslate(tx, ty, tz, s) {
    var m = new Float32Array(16);
    m[0] = s;  m[5] = s;  m[10] = s; m[15] = 1;
    m[12] = tx; m[13] = ty; m[14] = tz;
    return m;
  }

  function mat3NormalFromMat4(m) {
    var a00 = m[0], a10 = m[1], a20 = m[2];
    var a01 = m[4], a11 = m[5], a21 = m[6];
    var a02 = m[8], a12 = m[9], a22 = m[10];
    var c00 = a11 * a22 - a12 * a21;
    var c01 = a12 * a20 - a10 * a22;
    var c02 = a10 * a21 - a11 * a20;
    var det = a00 * c00 + a01 * c01 + a02 * c02;
    var invDet = Math.abs(det) > 1e-10 ? (1.0 / det) : 1.0;
    var out = new Float32Array(9);
    out[0] = c00 * invDet;
    out[1] = (a02 * a21 - a01 * a22) * invDet;
    out[2] = (a01 * a12 - a02 * a11) * invDet;
    out[3] = c01 * invDet;
    out[4] = (a00 * a22 - a02 * a20) * invDet;
    out[5] = (a02 * a10 - a00 * a12) * invDet;
    out[6] = c02 * invDet;
    out[7] = (a01 * a20 - a00 * a21) * invDet;
    out[8] = (a00 * a11 - a01 * a10) * invDet;
    return out;
  }

  function mulMat4Vec4(m, v) {
    return [
      m[0] * v[0] + m[4] * v[1] + m[8]  * v[2] + m[12] * v[3],
      m[1] * v[0] + m[5] * v[1] + m[9]  * v[2] + m[13] * v[3],
      m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
      m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3]
    ];
  }

  function projectToScreen(x, y, z, viewProj, w, h) {
    var clip = mulMat4Vec4(viewProj, [x, y, z, 1.0]);
    if (clip[3] <= 0.05) return null;
    var nx = clip[0] / clip[3];
    var ny = clip[1] / clip[3];
    return [(nx * 0.5 + 0.5) * w, (0.5 - ny * 0.5) * h];
  }

  // Procedural unit UV sphere (radius 1) and unit Y cylinder (radius 1, height 1)
  function buildUnitSphere(latBands, lonBands) {
    var pos = [], norm = [], idx = [];
    for (var lat = 0; lat <= latBands; lat++) {
      var theta = (lat * Math.PI) / latBands;
      var sinT = Math.sin(theta), cosT = Math.cos(theta);
      for (var lon = 0; lon <= lonBands; lon++) {
        var phi = (lon * 2.0 * Math.PI) / lonBands;
        var x = Math.cos(phi) * sinT;
        var y = cosT;
        var z = Math.sin(phi) * sinT;
        pos.push(x, y, z);
        norm.push(x, y, z);
      }
    }
    for (var lat = 0; lat < latBands; lat++) {
      for (var lon = 0; lon < lonBands; lon++) {
        var first = lat * (lonBands + 1) + lon;
        var second = first + lonBands + 1;
        idx.push(first, first + 1, second);
        idx.push(second, first + 1, second + 1);
      }
    }
    return {
      positions: new Float32Array(pos),
      normals: new Float32Array(norm),
      indices: new Uint16Array(idx)
    };
  }

  function buildUnitCylinder(segments) {
    var pos = [], norm = [], idx = [];
    for (var i = 0; i <= segments; i++) {
      var phi = (i * 2.0 * Math.PI) / segments;
      var x = Math.cos(phi), z = Math.sin(phi);
      pos.push(x, -0.5, z); norm.push(x, 0, z);
      pos.push(x,  0.5, z); norm.push(x, 0, z);
    }
    for (var i = 0; i < segments; i++) {
      var b0 = i * 2, t0 = b0 + 1, b1 = b0 + 2, t1 = b0 + 3;
      idx.push(b0, t0, b1);
      idx.push(t0, t1, b1);
    }
    return {
      positions: new Float32Array(pos),
      normals: new Float32Array(norm),
      indices: new Uint16Array(idx)
    };
  }

  function buildSurfaceChunks(surface, allowUint32) {
    var verts = surface.vertices || [];
    var faces = surface.faces || [];
    var norms = surface.normals || [];
    if (verts.length === 0 || faces.length === 0) return [];

    function makeEdges(faceArr, nVerts) {
      var seen = new Set();
      var edges = [];
      var stride = Math.max(nVerts + 1, 100000);
      for (var i = 0; i < faceArr.length; i += 3) {
        var pairs = [
          [faceArr[i], faceArr[i + 1]],
          [faceArr[i + 1], faceArr[i + 2]],
          [faceArr[i + 2], faceArr[i]]
        ];
        for (var p = 0; p < 3; p++) {
          var a = pairs[p][0], b = pairs[p][1];
          if (a === b) continue;
          var lo = a < b ? a : b;
          var hi = a < b ? b : a;
          var key = lo * stride + hi;
          if (!seen.has(key)) {
            seen.add(key);
            edges.push(lo, hi);
          }
        }
      }
      return edges;
    }

    var nV = verts.length;
    if (allowUint32 || nV <= 65532) {
      var pArr = new Float32Array(nV * 3);
      var nArr = new Float32Array(nV * 3);
      var hasN = (norms.length === nV);
      for (var i = 0; i < nV; i++) {
        pArr[i * 3]     = verts[i][0] - cx;
        pArr[i * 3 + 1] = verts[i][1] - cy;
        pArr[i * 3 + 2] = verts[i][2] - cz;
        if (hasN) {
          nArr[i * 3]     = norms[i][0];
          nArr[i * 3 + 1] = norms[i][1];
          nArr[i * 3 + 2] = norms[i][2];
        } else {
          nArr[i * 3 + 2] = 1.0;
        }
      }
      var fFlat = allowUint32 ? new Uint32Array(faces.length * 3) : new Uint16Array(faces.length * 3);
      for (var i = 0; i < faces.length; i++) {
        fFlat[i * 3]     = faces[i][0];
        fFlat[i * 3 + 1] = faces[i][1];
        fFlat[i * 3 + 2] = faces[i][2];
      }
      var eRaw = makeEdges(fFlat, nV);
      var eFlat = allowUint32 ? new Uint32Array(eRaw) : new Uint16Array(eRaw);
      return [{
        positions: pArr,
        normals: nArr,
        indices: fFlat,
        edges: eFlat,
        useUint32: !!allowUint32
      }];
    }

    // Uint16 fallback with <= 65532 vertices per bucket
    var chunks = [];
    var MAX_V = 65532;
    var remap = new Map();
    var cPos = [];
    var cNorm = [];
    var cIdx = [];
    var hasN = (norms.length === nV);

    function flushChunk() {
      if (cIdx.length === 0) return;
      var eRaw = makeEdges(cIdx, Math.floor(cPos.length / 3));
      chunks.push({
        positions: new Float32Array(cPos),
        normals: new Float32Array(cNorm),
        indices: new Uint16Array(cIdx),
        edges: new Uint16Array(eRaw),
        useUint32: false
      });
      remap.clear();
      cPos = [];
      cNorm = [];
      cIdx = [];
    }

    for (var fi = 0; fi < faces.length; fi++) {
      var f = faces[fi];
      var need = 0;
      for (var k = 0; k < 3; k++) {
        if (!remap.has(f[k])) need++;
      }
      if (Math.floor(cPos.length / 3) + need > MAX_V) {
        flushChunk();
      }
      for (var k = 0; k < 3; k++) {
        var gi = f[k];
        var li = remap.get(gi);
        if (li === undefined) {
          li = Math.floor(cPos.length / 3);
          remap.set(gi, li);
          cPos.push(verts[gi][0] - cx, verts[gi][1] - cy, verts[gi][2] - cz);
          if (hasN) {
            cNorm.push(norms[gi][0], norms[gi][1], norms[gi][2]);
          } else {
            cNorm.push(0.0, 0.0, 1.0);
          }
        }
        cIdx.push(li);
      }
    }
    flushChunk();
    return chunks;
  }

  // Attempt WebGL1 initialization
  var gl = null;
  try {
    var glOpts = { antialias: true, alpha: false, premultipliedAlpha: false };
    gl = canvas.getContext("webgl", glOpts) || canvas.getContext("experimental-webgl", glOpts);
  } catch (err) {
    gl = null;
  }

  var mode = gl ? "webgl" : "2d";
  var glState = null;

  if (gl) {
    var vsSrc = [
      "attribute vec3 aPos;",
      "attribute vec3 aNorm;",
      "uniform mat4 uProj;",
      "uniform mat4 uView;",
      "uniform mat4 uModel;",
      "uniform mat3 uNormalMat;",
      "varying vec3 vNorm;",
      "varying vec3 vPosView;",
      "void main(void) {",
      "  vec4 pView = uView * uModel * vec4(aPos, 1.0);",
      "  vPosView = pView.xyz;",
      "  vNorm = uNormalMat * aNorm;",
      "  gl_Position = uProj * pView;",
      "}"
    ].join("\n");

    var fsSrc = [
      "precision mediump float;",
      "uniform vec3 uColor;",
      "uniform float uAlpha;",
      "uniform float uFlipNormal;",
      "uniform float uUnlit;",
      "varying vec3 vNorm;",
      "varying vec3 vPosView;",
      "void main(void) {",
      "  if (uUnlit > 0.5) {",
      "    gl_FragColor = vec4(uColor, uAlpha);",
      "    return;",
      "  }",
      "  vec3 n = normalize(vNorm) * uFlipNormal;",
      "  if (!gl_FrontFacing) n = -n;",
      "  vec3 v = normalize(-vPosView);",
      "  if (dot(n, v) < 0.0) n = -n;",
      "  vec3 l1 = normalize(vec3(0.55, 0.85, 0.70));",
      "  vec3 l2 = normalize(vec3(-0.70, -0.45, 0.35));",
      "  float diff1 = max(dot(n, l1), 0.0);",
      "  float diff2 = max(dot(n, l2), 0.0);",
      "  vec3 h1 = normalize(l1 + v);",
      "  float spec = pow(max(dot(n, h1), 0.0), 36.0) * 0.28;",
      "  float rim = pow(1.0 - max(dot(n, v), 0.0), 2.5) * 0.16;",
      "  vec3 col = uColor * (0.34 + 0.62 * diff1 + 0.22 * diff2) + vec3(spec) + uColor * rim;",
      "  gl_FragColor = vec4(col, uAlpha);",
      "}"
    ].join("\n");

    function compileShader(type, src) {
      var sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        return null;
      }
      return sh;
    }

    var vs = compileShader(gl.VERTEX_SHADER, vsSrc);
    var fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
    var prog = (vs && fs) ? gl.createProgram() : null;
    if (prog) {
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        prog = null;
      }
    }

    if (!prog) {
      gl = null;
      mode = "2d";
    } else {
      var extUint32 = null;
      try { extUint32 = gl.getExtension("OES_element_index_uint"); } catch (e) { extUint32 = null; }
      var allowUint32 = !!extUint32;

      function createArrayBuffer(typedArr, target) {
        var buf = gl.createBuffer();
        gl.bindBuffer(target, buf);
        gl.bufferData(target, typedArr, gl.STATIC_DRAW);
        return buf;
      }

      var unitSphere = buildUnitSphere(20, 28);
      var unitCyl = buildUnitCylinder(18);
      var sphereBuffers = {
        pos: createArrayBuffer(unitSphere.positions, gl.ARRAY_BUFFER),
        norm: createArrayBuffer(unitSphere.normals, gl.ARRAY_BUFFER),
        idx: createArrayBuffer(unitSphere.indices, gl.ELEMENT_ARRAY_BUFFER),
        count: unitSphere.indices.length
      };
      var cylBuffers = {
        pos: createArrayBuffer(unitCyl.positions, gl.ARRAY_BUFFER),
        norm: createArrayBuffer(unitCyl.normals, gl.ARRAY_BUFFER),
        idx: createArrayBuffer(unitCyl.indices, gl.ELEMENT_ARRAY_BUFFER),
        count: unitCyl.indices.length
      };

      var glSurfaces = [];
      for (var si = 0; si < rawSurfaces.length; si++) {
        var s = rawSurfaces[si];
        var chunksRaw = buildSurfaceChunks(s, allowUint32);
        var glChunks = [];
        for (var ci = 0; ci < chunksRaw.length; ci++) {
          var ch = chunksRaw[ci];
          glChunks.push({
            pos: createArrayBuffer(ch.positions, gl.ARRAY_BUFFER),
            norm: createArrayBuffer(ch.normals, gl.ARRAY_BUFFER),
            idx: createArrayBuffer(ch.indices, gl.ELEMENT_ARRAY_BUFFER),
            edgeIdx: createArrayBuffer(ch.edges, gl.ELEMENT_ARRAY_BUFFER),
            triCount: ch.indices.length,
            edgeCount: ch.edges.length,
            idxType: ch.useUint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT
          });
        }
        glSurfaces.push({
          orbital_index: s.orbital_index,
          color: hexToRgb01(s.color),
          chunks: glChunks
        });
      }

      glState = {
        prog: prog,
        aPos: gl.getAttribLocation(prog, "aPos"),
        aNorm: gl.getAttribLocation(prog, "aNorm"),
        uProj: gl.getUniformLocation(prog, "uProj"),
        uView: gl.getUniformLocation(prog, "uView"),
        uModel: gl.getUniformLocation(prog, "uModel"),
        uNormalMat: gl.getUniformLocation(prog, "uNormalMat"),
        uColor: gl.getUniformLocation(prog, "uColor"),
        uAlpha: gl.getUniformLocation(prog, "uAlpha"),
        uFlipNormal: gl.getUniformLocation(prog, "uFlipNormal"),
        uUnlit: gl.getUniformLocation(prog, "uUnlit"),
        sphere: sphereBuffers,
        cyl: cylBuffers,
        surfaces: glSurfaces
      };
    }
  }

  var ctx2d = (mode === "2d") ? canvas.getContext("2d") : null;
  if (backendBadge) {
    backendBadge.textContent = (mode === "webgl") ? "WebGL" : "2D Canvas";
  }

  function bondModelMatrix(a1, a2) {
    var p1x = (a1.x || 0) - cx, p1y = (a1.y || 0) - cy, p1z = (a1.z || 0) - cz;
    var p2x = (a2.x || 0) - cx, p2y = (a2.y || 0) - cy, p2z = (a2.z || 0) - cz;
    var vx = p2x - p1x, vy = p2y - p1y, vz = p2z - p1z;
    var dist = Math.sqrt(vx * vx + vy * vy + vz * vz);
    if (dist < 1e-5) return null;
    var ux = vx / dist, uy = vy / dist, uz = vz / dist;
    // Choose stable perpendicular vector for cylinder X-axis
    var refX = Math.abs(uy) < 0.9 ? 0.0 : 1.0;
    var refY = Math.abs(uy) < 0.9 ? 1.0 : 0.0;
    var refZ = 0.0;
    var rx = uy * refZ - uz * refY;
    var ry = uz * refX - ux * refZ;
    var rz = ux * refY - uy * refX;
    var rLen = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1.0;
    rx /= rLen; ry /= rLen; rz /= rLen;
    var mx = 0.5 * (p1x + p2x), my = 0.5 * (p1y + p2y), mz = 0.5 * (p1z + p2z);
    return mat4FromTRS(mx, my, mz, rx, ry, rz, ux, uy, uz, 0.075, dist, 0.075);
  }

  function renderWebGL(w, h, viewMat, projMat) {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(15 / 255, 23 / 255, 42 / 255, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(glState.prog);
    gl.enableVertexAttribArray(glState.aPos);
    gl.enableVertexAttribArray(glState.aNorm);
    gl.uniformMatrix4fv(glState.uProj, false, projMat);
    gl.uniformMatrix4fv(glState.uView, false, viewMat);
    gl.uniform1f(glState.uUnlit, 0.0);
    gl.uniform1f(glState.uFlipNormal, 1.0);

    var identModel = mat4Identity();
    var mvIdent = mat4Mul(viewMat, identModel);
    var nrmIdent = mat3NormalFromMat4(mvIdent);

    function drawMesh(bufs, modelMat, colorRgb, alpha, flipSign, asLines) {
      var mv = mat4Mul(viewMat, modelMat);
      gl.uniformMatrix4fv(glState.uModel, false, modelMat);
      gl.uniformMatrix3fv(glState.uNormalMat, false, mat3NormalFromMat4(mv));
      gl.uniform3f(glState.uColor, colorRgb[0], colorRgb[1], colorRgb[2]);
      gl.uniform1f(glState.uAlpha, alpha);
      gl.uniform1f(glState.uFlipNormal, flipSign);

      gl.bindBuffer(gl.ARRAY_BUFFER, bufs.pos);
      gl.vertexAttribPointer(glState.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufs.norm);
      gl.vertexAttribPointer(glState.aNorm, 3, gl.FLOAT, false, 0, 0);
      if (asLines) {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufs.edgeIdx);
        gl.drawElements(gl.LINES, bufs.edgeCount, bufs.idxType, 0);
      } else {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufs.idx);
        gl.drawElements(gl.TRIANGLES, bufs.triCount || bufs.count, bufs.idxType || gl.UNSIGNED_SHORT, 0);
      }
    }

    // Pass 1: Opaque active atoms + bonds
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);

    for (var i = 0; i < atoms.length; i++) {
      var a = atoms[i];
      if (a.active === false || a.virtual) continue;
      var rad = Math.max(0.32, (a.radius || 0.6) * 0.44);
      var mAtom = mat4UniformScaleTranslate((a.x || 0) - cx, (a.y || 0) - cy, (a.z || 0) - cz, rad);
      drawMesh(glState.sphere, mAtom, hexToRgb01(a.color), 1.0, 1.0, false);
    }

    if (showBonds) {
      for (var bi = 0; bi < bonds.length; bi++) {
        var pair = bonds[bi];
        var a1 = atoms[pair[0]], a2 = atoms[pair[1]];
        if (!a1 || !a2) continue;
        var mBond = bondModelMatrix(a1, a2);
        if (mBond) {
          drawMesh(glState.cyl, mBond, [0.42, 0.48, 0.58], 1.0, 1.0, false);
        }
      }
    }

    // Pass 2: Translucent spectator / virtual atoms
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);

    for (var i = 0; i < atoms.length; i++) {
      var a = atoms[i];
      if (a.active !== false && !a.virtual) continue;
      var rad = Math.max(0.30, (a.radius || 0.6) * 0.42);
      var col = a.virtual ? [0.75, 0.52, 0.99] : [0.39, 0.45, 0.55];
      var mAtom = mat4UniformScaleTranslate((a.x || 0) - cx, (a.y || 0) - cy, (a.z || 0) - cz, rad);
      drawMesh(glState.sphere, mAtom, col, 0.46, 1.0, false);
    }

    // Pass 3: Translucent localized VB orbital isosurfaces
    if (showSurfaces) {
      gl.uniformMatrix4fv(glState.uModel, false, identModel);
      gl.uniformMatrix3fv(glState.uNormalMat, false, nrmIdent);

      for (var si = 0; si < glState.surfaces.length; si++) {
        var s = glState.surfaces[si];
        if (!orbVisible[s.orbital_index]) continue;

        if (wireframe) {
          gl.disable(gl.CULL_FACE);
          gl.uniform1f(glState.uUnlit, 1.0);
          gl.uniform3f(glState.uColor, s.color[0], s.color[1], s.color[2]);
          gl.uniform1f(glState.uAlpha, Math.max(0.28, surfaceOpacity));
          for (var ci = 0; ci < s.chunks.length; ci++) {
            var ch = s.chunks[ci];
            gl.bindBuffer(gl.ARRAY_BUFFER, ch.pos);
            gl.vertexAttribPointer(glState.aPos, 3, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, ch.norm);
            gl.vertexAttribPointer(glState.aNorm, 3, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ch.edgeIdx);
            gl.drawElements(gl.LINES, ch.edgeCount, ch.idxType, 0);
          }
          gl.uniform1f(glState.uUnlit, 0.0);
        } else {
          gl.enable(gl.CULL_FACE);
          gl.uniform3f(glState.uColor, s.color[0], s.color[1], s.color[2]);
          gl.uniform1f(glState.uAlpha, surfaceOpacity);
          for (var pass = 0; pass < 2; pass++) {
            gl.cullFace(pass === 0 ? gl.FRONT : gl.BACK);
            gl.uniform1f(glState.uFlipNormal, pass === 0 ? -1.0 : 1.0);
            for (var ci = 0; ci < s.chunks.length; ci++) {
              var ch = s.chunks[ci];
              gl.bindBuffer(gl.ARRAY_BUFFER, ch.pos);
              gl.vertexAttribPointer(glState.aPos, 3, gl.FLOAT, false, 0, 0);
              gl.bindBuffer(gl.ARRAY_BUFFER, ch.norm);
              gl.vertexAttribPointer(glState.aNorm, 3, gl.FLOAT, false, 0, 0);
              gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ch.idx);
              gl.drawElements(gl.TRIANGLES, ch.triCount, ch.idxType, 0);
            }
          }
        }
      }
    }

    gl.disable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  function render2DFallback(w, h, dpr, viewMat, viewProj) {
    if (!ctx2d) return;
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx2d.fillStyle = "#0f172a";
    ctx2d.fillRect(0, 0, w, h);

    var drawQueue = [];
    var focalPx = 0.5 * h / Math.tan(42.0 * Math.PI / 360.0);

    // Project atoms
    var atomProj = [];
    for (var i = 0; i < atoms.length; i++) {
      var a = atoms[i];
      var ax = (a.x || 0) - cx, ay = (a.y || 0) - cy, az = (a.z || 0) - cz;
      var pv = mulMat4Vec4(viewMat, [ax, ay, az, 1.0]);
      var sc = projectToScreen(ax, ay, az, viewProj, w, h);
      var rad = Math.max(0.32, (a.radius || 0.6) * 0.44);
      var pr = sc ? Math.max(5, (rad * focalPx) / Math.max(0.4, -pv[2])) : 0;
      atomProj.push({ sc: sc, z: pv[2], r: pr, atom: a });
      if (sc) {
        drawQueue.push({ type: "atom", z: pv[2], item: atomProj[i] });
      }
    }

    // Bonds
    if (showBonds) {
      for (var bi = 0; bi < bonds.length; bi++) {
        var pair = bonds[bi];
        var p1 = atomProj[pair[0]], p2 = atomProj[pair[1]];
        if (!p1 || !p2 || !p1.sc || !p2.sc) continue;
        drawQueue.push({
          type: "bond",
          z: 0.5 * (p1.z + p2.z),
          p1: p1,
          p2: p2
        });
      }
    }

    // Surfaces (projected triangles)
    if (showSurfaces) {
      for (var si = 0; si < rawSurfaces.length; si++) {
        var s = rawSurfaces[si];
        if (!orbVisible[s.orbital_index]) continue;
        var verts = s.vertices || [];
        var faces = s.faces || [];
        if (verts.length === 0 || faces.length === 0) continue;
        var rgb = hexToRgb01(s.color);
        var projV = new Array(verts.length);
        for (var vi = 0; vi < verts.length; vi++) {
          var vx = verts[vi][0] - cx, vy = verts[vi][1] - cy, vz = verts[vi][2] - cz;
          var pv = mulMat4Vec4(viewMat, [vx, vy, vz, 1.0]);
          var sc = projectToScreen(vx, vy, vz, viewProj, w, h);
          projV[vi] = sc ? [sc[0], sc[1], pv[2], pv[0], pv[1]] : null;
        }
        for (var fi = 0; fi < faces.length; fi++) {
          var f = faces[fi];
          var a = projV[f[0]], b = projV[f[1]], c = projV[f[2]];
          if (!a || !b || !c) continue;
          var zAvg = (a[2] + b[2] + c[2]) / 3.0;
          var e1x = b[3] - a[3], e1y = b[4] - a[4], e1z = b[2] - a[2];
          var e2x = c[3] - a[3], e2y = c[4] - a[4], e2z = c[2] - a[2];
          var nx = e1y * e2z - e1z * e2y;
          var ny = e1z * e2x - e1x * e2z;
          var nz = e1x * e2y - e1y * e2x;
          var nLen = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1.0;
          if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
          var diff = Math.max(0, (nx * 0.55 + ny * 0.85 + nz * 0.70) / (nLen * 1.23));
          var shade = 0.38 + 0.62 * diff;
          drawQueue.push({
            type: "tri",
            z: zAvg,
            a: a,
            b: b,
            c: c,
            r: Math.min(255, Math.round(rgb[0] * 255 * shade)),
            g: Math.min(255, Math.round(rgb[1] * 255 * shade)),
            bcol: Math.min(255, Math.round(rgb[2] * 255 * shade)),
            baseRgb: rgb
          });
        }
      }
    }

    drawQueue.sort(function(u, v) { return u.z - v.z; });
    for (var qi = 0; qi < drawQueue.length; qi++) {
      var q = drawQueue[qi];
      if (q.type === "bond") {
        ctx2d.strokeStyle = "#64748b";
        ctx2d.lineWidth = Math.max(2.5, Math.min(9.0, 0.22 * (q.p1.r + q.p2.r)));
        ctx2d.lineCap = "round";
        ctx2d.beginPath();
        ctx2d.moveTo(q.p1.sc[0], q.p1.sc[1]);
        ctx2d.lineTo(q.p2.sc[0], q.p2.sc[1]);
        ctx2d.stroke();
      } else if (q.type === "atom") {
        var at = q.item.atom, sc = q.item.sc, r = q.item.r;
        var col = (at.active === false) ? "#64748b" : (at.color || "#94a3b8");
        var grad = ctx2d.createRadialGradient(sc[0] - r * 0.3, sc[1] - r * 0.3, r * 0.1, sc[0], sc[1], r);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.32, col);
        grad.addColorStop(1, "#0b1120");
        ctx2d.save();
        if (at.active === false || at.virtual) ctx2d.globalAlpha = 0.48;
        ctx2d.fillStyle = grad;
        ctx2d.beginPath();
        ctx2d.arc(sc[0], sc[1], r, 0, Math.PI * 2);
        ctx2d.fill();
        ctx2d.restore();
      } else if (q.type === "tri") {
        ctx2d.beginPath();
        ctx2d.moveTo(q.a[0], q.a[1]);
        ctx2d.lineTo(q.b[0], q.b[1]);
        ctx2d.lineTo(q.c[0], q.c[1]);
        ctx2d.closePath();
        if (wireframe) {
          ctx2d.strokeStyle = "rgba(" + Math.round(q.baseRgb[0] * 255) + "," + Math.round(q.baseRgb[1] * 255) + "," + Math.round(q.baseRgb[2] * 255) + "," + Math.max(0.3, surfaceOpacity) + ")";
          ctx2d.lineWidth = 0.8;
          ctx2d.stroke();
        } else {
          ctx2d.fillStyle = "rgba(" + q.r + "," + q.g + "," + q.bcol + "," + surfaceOpacity + ")";
          ctx2d.fill();
        }
      }
    }
  }

  function renderHudLabels(w, h, dpr, viewProj) {
    var hCtx = hud.getContext ? hud.getContext("2d") : null;
    if (!hCtx) return;
    hCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    hCtx.clearRect(0, 0, w, h);
    if (!showLabels) return;
    hCtx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
    hCtx.textAlign = "center";
    hCtx.textBaseline = "middle";
    for (var i = 0; i < atoms.length; i++) {
      var a = atoms[i];
      var sc = projectToScreen((a.x || 0) - cx, (a.y || 0) - cy, (a.z || 0) - cz, viewProj, w, h);
      if (!sc) continue;
      var text = a.id || (a.element + (i + 1));
      var tw = (hCtx.measureText ? hCtx.measureText(text).width : text.length * 7) + 8;
      var lx = sc[0], ly = sc[1] - 18;
      hCtx.fillStyle = "rgba(15, 23, 42, 0.78)";
      hCtx.fillRect(lx - tw * 0.5, ly - 8, tw, 16);
      hCtx.fillStyle = (a.active === false) ? "#94a3b8" : "#f8fafc";
      hCtx.fillText(text, lx, ly);
    }
  }

  // Event listeners for UI controls
  var orbCheckboxes = root.querySelectorAll(".vb-orb-toggle");
  for (var i = 0; i < orbCheckboxes.length; i++) {
    orbCheckboxes[i].addEventListener("change", function(e) {
      var idx = parseInt(e.target.getAttribute("data-orbital-idx"), 10);
      orbVisible[idx] = !!e.target.checked;
      dirty = true;
    });
  }

  function setOrbitalSelection(modeSel) {
    for (var i = 0; i < orbCheckboxes.length; i++) {
      var cb = orbCheckboxes[i];
      var idx = parseInt(cb.getAttribute("data-orbital-idx"), 10);
      var role = (cb.getAttribute("data-role") || "").toLowerCase();
      var vis = (modeSel === "all") ? true : (modeSel === "active" ? (role !== "inactive") : false);
      cb.checked = vis;
      orbVisible[idx] = vis;
    }
    dirty = true;
  }

  if (btnAll) btnAll.addEventListener("click", function() { setOrbitalSelection("all"); });
  if (btnActive) btnActive.addEventListener("click", function() { setOrbitalSelection("active"); });
  if (btnNone) btnNone.addEventListener("click", function() { setOrbitalSelection("none"); });

  if (toggleSurf) toggleSurf.addEventListener("change", function(e) { showSurfaces = !!e.target.checked; dirty = true; });
  if (opacitySlider) opacitySlider.addEventListener("input", function(e) {
    surfaceOpacity = parseFloat(e.target.value);
    if (opacityVal) opacityVal.textContent = surfaceOpacity.toFixed(2);
    dirty = true;
  });
  if (toggleWire) toggleWire.addEventListener("change", function(e) { wireframe = !!e.target.checked; dirty = true; });
  if (toggleBonds) toggleBonds.addEventListener("change", function(e) { showBonds = !!e.target.checked; dirty = true; });
  if (toggleLabels) toggleLabels.addEventListener("change", function(e) { showLabels = !!e.target.checked; dirty = true; });
  if (btnReset) btnReset.addEventListener("click", function() {
    rotY = defaultYaw;
    rotX = defaultPitch;
    camDist = defaultDist;
    panX = 0.0;
    panY = 0.0;
    dirty = true;
  });

  // Mouse orbit / pan / zoom
  var dragMode = null;
  var lastMouseX = 0, lastMouseY = 0;
  canvas.addEventListener("contextmenu", function(e) { e.preventDefault(); });
  canvas.addEventListener("mousedown", function(e) {
    dragMode = (e.shiftKey || e.button === 2) ? "pan" : "orbit";
    lastMouseX = e.clientX;
    lastMouseY = e.clientY;
    canvas.style.cursor = "grabbing";
  });
  window.addEventListener("mouseup", function() {
    dragMode = null;
    canvas.style.cursor = "grab";
  });
  window.addEventListener("mousemove", function(e) {
    if (!dragMode) return;
    var dx = e.clientX - lastMouseX;
    var dy = e.clientY - lastMouseY;
    lastMouseX = e.clientX;
    lastMouseY = e.clientY;
    if (dragMode === "orbit") {
      rotY += dx * 0.009;
      rotX = Math.max(-1.52, Math.min(1.52, rotX + dy * 0.009));
    } else {
      var scalePan = camDist * 0.0018;
      panX -= dx * scalePan;
      panY += dy * scalePan;
    }
    dirty = true;
  });
  canvas.addEventListener("wheel", function(e) {
    e.preventDefault();
    var factor = (e.deltaY > 0) ? 1.09 : 0.917;
    camDist = Math.max(1.2, Math.min(120.0, camDist * factor));
    dirty = true;
  }, { passive: false });

  var lastW = 0, lastH = 0, lastDpr = 0;
  var wasMounted = false;
  var rafFn = (typeof requestAnimationFrame === "function") ? requestAnimationFrame : null;

  function renderFrame() {
    var mounted = !document.body || document.body.contains(root);
    if (mounted) {
      wasMounted = true;
    } else if (wasMounted) {
      return;
    }

    var w = canvas.clientWidth || root.clientWidth || 760;
    var h = canvas.clientHeight || root.clientHeight || DEFAULT_HEIGHT;
    var dpr = (typeof window !== "undefined" && window.devicePixelRatio) ? Math.min(2.0, window.devicePixelRatio) : 1.0;

    if (w > 0 && h > 0 && (w !== lastW || h !== lastH || dpr !== lastDpr)) {
      lastW = w; lastH = h; lastDpr = dpr;
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      hud.width = canvas.width;
      hud.height = canvas.height;
      dirty = true;
    }

    if (dirty && w > 0 && h > 0) {
      dirty = false;
      var aspect = w / Math.max(1, h);
      var projMat = mat4Perspective(42.0 * Math.PI / 180.0, aspect, 0.1, Math.max(200.0, camDist * 6.0));
      var viewMat = mat4View(rotY, rotX, camDist, panX, panY);
      var viewProj = mat4Mul(projMat, viewMat);

      if (mode === "webgl" && glState) {
        renderWebGL(w, h, viewMat, projMat);
      } else {
        render2DFallback(w, h, dpr, viewMat, viewProj);
      }
      renderHudLabels(w, h, dpr, viewProj);
    }

    if (rafFn) {
      rafFn(renderFrame);
    }
  }

  renderFrame();
})();
</script>
"""


def _generate_vb_orbitals_inline_html(data: Dict[str, Any], height: int = 600) -> str:
    """
    Generate a zero-dependency, self-contained inline WebGL1 (+ 2D Canvas fallback)
    HTML widget for Jupyter/VS Code notebooks without <iframe srcdoc> or external CDNs.
    """
    import html
    import uuid

    uid = f"phatpsy_vborb_{uuid.uuid4().hex[:8]}"
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")

    title_str = html.escape(str(data.get("title", "PHATPSY Localized VB Orbitals")))
    stats = data.get("stats") or {}
    ctrl = data.get("control") or {}
    total_atoms = int(stats.get("total_atoms", len(data.get("atoms", []))))
    n_active = int(stats.get("active_atoms", total_atoms))
    n_spec = int(stats.get("spectator_atoms", 0))
    method = html.escape(str(ctrl.get("method", "localized_vb")))
    domain_mode = html.escape(str(ctrl.get("domain_mode", "bond_local")))
    iso = float(data.get("isovalue", 0.05))

    orbital_rows = []
    for item in data.get("vb_orbital_items", []):
        idx = int(item.get("index", 0))
        role_attr = html.escape(str(item.get("role", "")), quote=True)
        label = html.escape(str(item.get("label", f"#{idx + 1}")))
        checked = "checked" if item.get("visible", True) else ""
        orbital_rows.append(
            f'<label style="display:flex;align-items:center;gap:6px;font-size:11.5px;color:#e2e8f0;margin:2px 0;cursor:pointer;line-height:1.25;">'
            f'<input type="checkbox" class="vb-orb-toggle" data-orbital-idx="{idx}" data-role="{role_attr}" {checked} style="accent-color:#38bdf8;cursor:pointer;flex-shrink:0;">'
            f'<span>{label}</span></label>'
        )
    orbital_rows_html = "".join(orbital_rows)

    btn_style = (
        "background:#1e293b;color:#cbd5e1;border:1px solid rgba(255,255,255,0.18);"
        "border-radius:4px;padding:1px 6px;font-size:10.5px;font-weight:600;cursor:pointer;"
    )

    markup = f"""<div id="{uid}_root" style="position:relative;width:100%;height:{int(height)}px;border-radius:10px;overflow:hidden;border:1px solid rgba(255,255,255,0.15);background:radial-gradient(circle at 50% 45%,#1e293b 0%,#0f172a 100%);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#f8fafc;user-select:none;">
  <canvas id="{uid}_canvas" style="position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;"></canvas>
  <canvas id="{uid}_hud" style="position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none;"></canvas>

  <div style="position:absolute;top:12px;left:12px;background:rgba(15,23,42,0.86);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,0.14);border-radius:10px;padding:10px 14px;z-index:10;max-width:390px;">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">
      <span style="font-size:13.5px;font-weight:700;color:#38bdf8;">{title_str}</span>
      <span id="{uid}_backend" style="padding:1px 6px;border-radius:4px;font-size:10px;font-weight:700;background:rgba(56,189,248,0.16);color:#7dd3fc;border:1px solid rgba(56,189,248,0.35);">WebGL</span>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:5px;">
      <span style="padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;background:rgba(56,189,248,0.18);color:#38bdf8;border:1px solid rgba(56,189,248,0.38);">Total: {total_atoms} Atoms</span>
      <span style="padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;background:rgba(168,85,247,0.18);color:#c084fc;border:1px solid rgba(168,85,247,0.38);">Method: {method} ({domain_mode})</span>
      <span style="padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;background:rgba(56,189,248,0.14);color:#7dd3fc;border:1px solid rgba(56,189,248,0.32);">Active / Spectator: {n_active} / {n_spec}</span>
      <span style="padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;background:rgba(249,115,22,0.16);color:#fdba74;border:1px solid rgba(249,115,22,0.35);">Iso: &plusmn;{iso:.4f} au</span>
    </div>
  </div>

  <div style="position:absolute;top:12px;right:12px;width:270px;background:rgba(15,23,42,0.88);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,0.14);border-radius:10px;padding:10px 12px;z-index:10;">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.1);padding-bottom:5px;">
      <span style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:#94a3b8;">Localized VB Orbitals</span>
      <span style="display:flex;gap:3px;">
        <button type="button" id="{uid}_btn_all" style="{btn_style}">All</button>
        <button type="button" id="{uid}_btn_active" style="{btn_style}">Active</button>
        <button type="button" id="{uid}_btn_none" style="{btn_style}">None</button>
      </span>
    </div>
    <div style="max-height:155px;overflow-y:auto;padding-right:4px;margin-bottom:8px;">
      {orbital_rows_html}
    </div>
    <div style="border-top:1px solid rgba(255,255,255,0.1);padding-top:7px;display:flex;flex-direction:column;gap:5px;font-size:11.5px;color:#cbd5e1;">
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;"><input type="checkbox" id="{uid}_toggle_surf" checked style="accent-color:#38bdf8;cursor:pointer;"> 3D Isosurface Envelope</label>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
        <label for="{uid}_opacity" style="white-space:nowrap;">Opacity: <span id="{uid}_opac_val" style="color:#38bdf8;font-weight:600;">0.35</span></label>
        <input type="range" id="{uid}_opacity" min="0.10" max="1.00" step="0.05" value="0.35" style="width:125px;accent-color:#38bdf8;cursor:pointer;">
      </div>
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;"><input type="checkbox" id="{uid}_toggle_wire" checked style="accent-color:#38bdf8;cursor:pointer;"> Wireframe Mode</label>
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;"><input type="checkbox" id="{uid}_toggle_bonds" checked style="accent-color:#38bdf8;cursor:pointer;"> Covalent Bonds</label>
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;"><input type="checkbox" id="{uid}_toggle_labels" checked style="accent-color:#38bdf8;cursor:pointer;"> Atom Labels</label>
      <button type="button" id="{uid}_btn_reset" style="margin-top:2px;background:#1e293b;color:#38bdf8;border:1px solid rgba(56,189,248,0.4);border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer;">Reset Camera</button>
    </div>
  </div>

  <div style="position:absolute;bottom:12px;left:12px;background:rgba(15,23,42,0.85);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,0.12);border-radius:9px;padding:8px 12px;font-size:11.5px;display:flex;flex-direction:column;gap:4px;z-index:10;">
    <div style="display:flex;align-items:center;gap:8px;"><span style="width:10px;height:10px;border-radius:50%;background:#00e5ff;box-shadow:0 0 6px #00e5ff;display:inline-block;"></span> <b>Positive Phase (+)</b>: +{iso:.4f} au (Cyan)</div>
    <div style="display:flex;align-items:center;gap:8px;"><span style="width:10px;height:10px;border-radius:50%;background:#ff9100;box-shadow:0 0 6px #ff9100;display:inline-block;"></span> <b>Negative Phase (-)</b>: &minus;{iso:.4f} au (Orange)</div>
    <div style="font-size:10.5px;color:#94a3b8;margin-top:1px;">Drag: Orbit &middot; Shift/Right-Drag: Pan &middot; Scroll: Zoom</div>
  </div>
</div>"""

    script = (
        _VB_ORBITALS_INLINE_SCRIPT_TEMPLATE
        .replace("__UID__", uid)
        .replace("__HEIGHT__", str(int(height)))
        .replace("__PAYLOAD__", payload)
    )
    return markup + script


def show_vb_orbitals(
    calculation_results: Union[Dict[str, Any], Any],
    orbital_indices: Optional[Sequence[int]] = None,
    orthonormal: bool = False,
    isovalue: float = 0.05,
    spacing: float = 0.25,
    padding: float = 4.0,
    height: int = 600,
    in_browser: bool = False,
    title: Optional[str] = None,
) -> Any:
    """
    Display interactive 3D Localized VB orbitals inline in a Jupyter notebook or browser.
    """
    if in_browser:
        visualize_vb_orbitals(
            calculation_results=calculation_results,
            orbital_indices=orbital_indices,
            orthonormal=orthonormal,
            isovalue=isovalue,
            spacing=spacing,
            padding=padding,
            auto_open=True,
            title=title,
        )
        badge_msg = "PHATPSY 3D Localized VB Orbitals launched in browser."
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
                from IPython.display import HTML
                return HTML(
                    '<div style="padding:10px 16px; background:rgba(56,189,248,0.12); '
                    'border:1px solid rgba(56,189,248,0.35); border-radius:6px; '
                    'color:#38bdf8; font-family:sans-serif; font-size:13px; display:inline-flex; align-items:center; gap:8px;">'
                    '<span>🌐</span> <span>Opened 3D Localized VB Orbitals in default web browser.</span>'
                    '</div>'
                )
        except ImportError:
            return badge_msg

    data = generate_vb_orbitals_visualization_data(
        calculation_results=calculation_results,
        orbital_indices=orbital_indices,
        orthonormal=orthonormal,
        isovalue=isovalue,
        spacing=spacing,
        padding=padding,
        title=title,
    )
    inline_html = _generate_vb_orbitals_inline_html(data, height=height)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            return HTML(inline_html)
    except ImportError:
        return inline_html


# ---------------------------------------------------------------------------
# Multi-state Diabatic Crossing Viewer (with Legacy Sheet-Level Fallback)
# ---------------------------------------------------------------------------

CHARACTER_TAG_COLORS: Dict[str, str] = {
    "covalent": "#38bdf8",    # Sky blue
    "ionic": "#f59e0b",       # Amber
    "spin-sheet": "#10b981",  # Emerald
}

_LEGACY_SHEET_PALETTE: Tuple[str, ...] = (
    "#38bdf8",
    "#f59e0b",
    "#10b981",
    "#a78bfa",
    "#f472b6",
    "#fb7185",
)

_ADIABATIC_CURVE_COLORS: Tuple[str, ...] = (
    "#f8fafc",
    "#cbd5e1",
    "#94a3b8",
    "#64748b",
)


def _compute_atoms_and_bonds_bohr(
    elements: Sequence[str],
    coords_bohr: Sequence[Sequence[float]],
    atom_labels: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build compact per-frame atom/bond lists directly from Bohr coordinates."""
    atoms: List[Dict[str, Any]] = []
    radii: List[float] = []
    for i, (elem, xyz) in enumerate(zip(elements, coords_bohr)):
        el = str(elem).strip()
        r_bohr = float(get_covalent_radius_bohr(el))
        radii.append(r_bohr)
        lbl = str(atom_labels[i]) if atom_labels is not None and i < len(atom_labels) else f"{el}{i + 1}"
        atoms.append(
            {
                "index": i,
                "element": el,
                "label": lbl,
                "xyz_bohr": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
                "color": get_atom_color(el),
                "radius_bohr": round(r_bohr, 4),
            }
        )

    bonds: List[Dict[str, Any]] = []
    n_atoms = len(atoms)
    for i in range(n_atoms):
        x1, y1, z1 = atoms[i]["xyz_bohr"]
        for j in range(i + 1, n_atoms):
            x2, y2, z2 = atoms[j]["xyz_bohr"]
            dist = float(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2))
            if dist <= 1.3 * (radii[i] + radii[j]):
                bonds.append(
                    {
                        "atom1": i,
                        "atom2": j,
                        "distance_bohr": round(dist, 4),
                    }
                )
    return atoms, bonds


def _element_from_atom_label(label: str) -> str:
    """Extract leading alphabetic element symbol from an atom label like 'C1' or 'Ni3'."""
    chars: List[str] = []
    for ch in label.strip():
        if ch.isalpha():
            chars.append(ch)
        else:
            break
    if not chars:
        return "X"
    sym = "".join(chars)
    return sym[0].upper() + sym[1:].lower()


def _extract_legacy_sheet_data(
    payload: Dict[str, Any],
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Gracefully extract sheet-level energies from legacy JSONs lacking ``diabatic_series``."""
    resolved_title = (
        title
        or payload.get("title")
        or payload.get("step")
        or payload.get("stage")
        or "Legacy Sheet-Level Pathway"
    )
    coords: List[float] = []
    coord_label = str(payload.get("coordinate_label") or "Point index")
    coord_units = str(payload.get("coordinate_units") or "index")
    sheet_map: Dict[str, List[Optional[float]]] = {}
    frame_atoms: List[List[Dict[str, Any]]] = []
    frame_bonds: List[List[Dict[str, Any]]] = []
    frame_labels: List[str] = []

    raw_points = payload.get("points")
    if isinstance(raw_points, list) and len(raw_points) > 0 and isinstance(raw_points[0], dict):
        # Detect legacy IRC / trajectory format (points[].energy_ha) or
        # multi-sheet diagnostic format (points[].forward / points[].reverse).
        sample = raw_points[0]
        if "s_bohr_amu_half" in sample:
            coord_label = "IRC s (bohr·amu^1/2)"
            coord_units = "bohr·amu^1/2"
        elif "r_no_bohr" in sample:
            coord_label = "R(N-O) (bohr)"
            coord_units = "bohr"
        elif "coordinate" in sample:
            coord_label = str(payload.get("coordinate_label") or "Coordinate")

        for idx, pt in enumerate(raw_points):
            if "s_bohr_amu_half" in pt:
                coords.append(float(pt["s_bohr_amu_half"]))
            elif "r_no_bohr" in pt:
                coords.append(float(pt["r_no_bohr"]))
            elif "coordinate" in pt:
                coords.append(float(pt["coordinate"]))
            else:
                coords.append(float(idx))
            frame_labels.append(str(pt.get("label") or pt.get("point_id") or f"Point {idx}"))

            # Energies: single-sheet energy_ha or directional sheets (forward/reverse)
            if "energy_ha" in pt and isinstance(pt["energy_ha"], (int, float)):
                sheet_map.setdefault("sheet_0", []).append(float(pt["energy_ha"]))
            else:
                found_sheet = False
                for branch_key in ("forward", "reverse"):
                    branch = pt.get(branch_key)
                    if isinstance(branch, dict):
                        for e_key in ("e_oo_pdft_ha", "e_pdft_0_ha", "e_vb_1hop_ha", "energy_ha"):
                            val = branch.get(e_key)
                            if isinstance(val, (int, float)):
                                sheet_map.setdefault(branch_key, [None] * idx).append(float(val))
                                found_sheet = True
                                break
                if not found_sheet:
                    for e_key in ("e_oo_pdft_ha", "e_vb_1hop_ha", "energy"):
                        val = pt.get(e_key)
                        if isinstance(val, (int, float)):
                            sheet_map.setdefault("sheet_0", [None] * idx).append(float(val))
                            break

            # Optional geometry extraction
            atoms_list: List[Dict[str, Any]] = []
            bonds_list: List[Dict[str, Any]] = []
            if isinstance(pt.get("adsorbate_xyz_bohr"), dict):
                adsorbate = pt["adsorbate_xyz_bohr"]
                lbls = list(adsorbate.keys())
                elems = [_element_from_atom_label(k) for k in lbls]
                xyzs = [adsorbate[k] for k in lbls]
                atoms_list, bonds_list = _compute_atoms_and_bonds_bohr(elems, xyzs, lbls)
            elif isinstance(pt.get("coordinates"), list) and len(pt["coordinates"]) > 0:
                xyzs = pt["coordinates"]
                net_charges = pt.get("net_charges")
                if isinstance(net_charges, dict) and len(net_charges) == len(xyzs):
                    lbls = list(net_charges.keys())
                    elems = [_element_from_atom_label(k) for k in lbls]
                else:
                    lbls = [f"A{k + 1}" for k in range(len(xyzs))]
                    elems = ["X"] * len(xyzs)
                atoms_list, bonds_list = _compute_atoms_and_bonds_bohr(elems, xyzs, lbls)
            frame_atoms.append(atoms_list)
            frame_bonds.append(bonds_list)

        # Pad any sheet lists that didn't appear on every point
        n_pts = len(raw_points)
        for vals in sheet_map.values():
            while len(vals) < n_pts:
                vals.append(None)

    elif isinstance(payload.get("energies_hartree") or payload.get("energies"), list):
        raw_energies = payload.get("energies_hartree") or payload.get("energies")
        n_pts = len(raw_energies)
        raw_coords = payload.get("coordinates") or payload.get("path_distances")
        if isinstance(raw_coords, list) and len(raw_coords) == n_pts:
            coords = [float(c) for c in raw_coords]
            coord_label = str(payload.get("coordinate_label") or "Path coordinate")
        else:
            coords = [float(i) for i in range(n_pts)]
        sheet_map["sheet_0"] = [float(e) for e in raw_energies]
        raw_images = payload.get("images")
        for idx in range(n_pts):
            frame_labels.append(f"Image {idx}")
            atoms_list = []
            bonds_list = []
            if isinstance(raw_images, list) and idx < len(raw_images) and isinstance(raw_images[idx], dict):
                raw_atoms = raw_images[idx].get("atoms", [])
                if raw_atoms:
                    elems = [str(a.get("element", "X")) for a in raw_atoms]
                    xyzs = [a.get("xyz", [0.0, 0.0, 0.0]) for a in raw_atoms]
                    atoms_list, bonds_list = _compute_atoms_and_bonds_bohr(elems, xyzs)
            frame_atoms.append(atoms_list)
            frame_bonds.append(bonds_list)

    if not coords or not sheet_map:
        raise ValueError(
            "Input JSON has no 'diabatic_series' block and no recognizable legacy "
            "sheet/pathway energy series (expected 'points' or 'energies_hartree')."
        )

    sheet_curves = []
    for idx, (sid, vals) in enumerate(sheet_map.items()):
        sheet_curves.append(
            {
                "id": sid,
                "label": sid,
                "character_tag": None,
                "color": _LEGACY_SHEET_PALETTE[idx % len(_LEGACY_SHEET_PALETTE)],
                "energies_ha": vals,
            }
        )

    frames = []
    for i in range(len(coords)):
        sheet_entries = []
        for sc in sheet_curves:
            val = sc["energies_ha"][i]
            if val is not None:
                sheet_entries.append(
                    {
                        "id": sc["id"],
                        "energy_ha": val,
                        "character_tag": None,
                        "color": sc["color"],
                    }
                )
        frames.append(
            {
                "point_index": i,
                "coordinate": coords[i],
                "label": frame_labels[i],
                "atoms": frame_atoms[i],
                "bonds": frame_bonds[i],
                "sheet_energies": sheet_entries,
                "structure_weights": [],
                "adiabatic_eigenvalues": [],
                "adiabatic_gap_ha": None,
            }
        )

    return {
        "mode": "legacy_sheet_fallback",
        "schema_version": None,
        "title": str(resolved_title),
        "coordinate_label": coord_label,
        "coordinate_units": coord_units,
        "energy_units": "hartree",
        "fallback_notice": "Legacy sheet-level view (no diabatic_series block present)",
        "coordinates": coords,
        "sheet_curves": sheet_curves,
        "structure_curves": [],
        "adiabatic_curves": [],
        "crossing_marker": None,
        "character_legend": [],
        "frames": frames,
    }


def generate_diabatic_crossing_data(
    result: Union[Dict[str, Any], Any, str, Path],
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Build visualization payload for the diabatic crossing viewer or legacy fallback.

    Accepts a :class:`~phatpsy.diabatic_series.DiabaticSeries`, a path/NEB/MECP
    result dict (with or without ``diabatic_series``), a raw ``diabatic_series``
    dict, or a path to a JSON file on disk.

    When ``diabatic_series`` is present, validates strictly (schema violations
    raise :class:`~phatpsy.diabatic_series.DiabaticSeriesValidationError`) and
    computes all curves, character-tag colors, and the minimum adiabatic gap
    marker directly from the computed energies and weights.  When absent,
    degrades gracefully to a legacy sheet-level view.
    """
    from phatpsy.diabatic_series import (
        DiabaticSeries,
        extract_diabatic_series,
        validate_diabatic_series,
    )

    series: Optional[DiabaticSeries] = None
    raw_payload: Dict[str, Any] = {}

    if isinstance(result, (str, Path)):
        raw_payload = json.loads(Path(result).read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError("JSON file must contain a top-level object.")
    elif isinstance(result, DiabaticSeries):
        series = result
    elif isinstance(result, dict):
        raw_payload = result
    else:
        raise TypeError(
            f"Unsupported input type {type(result).__name__}; expected DiabaticSeries, dict, or JSON path."
        )

    if series is None:
        if "diabatic_series" in raw_payload:
            series = extract_diabatic_series(raw_payload)
        elif (
            "schema_version" in raw_payload
            and "points" in raw_payload
            and isinstance(raw_payload["points"], list)
            and len(raw_payload["points"]) > 0
            and isinstance(raw_payload["points"][0], dict)
            and "adiabatic_eigenvalues" in raw_payload["points"][0]
        ):
            series = validate_diabatic_series(raw_payload)

    if series is None:
        return _extract_legacy_sheet_data(raw_payload, title=title)

    resolved_title = (
        title
        or raw_payload.get("title")
        or str(series.metadata.get("title", "Diabatic Crossing Viewer"))
    )

    coords = [pt.coordinate for pt in series.points]
    sheet_ids = series.sheet_ids()
    structure_ids = series.structure_ids()

    # Determine character tags from points (every curve colored by character tag)
    seen_tags: Dict[str, str] = {}
    sheet_curves = []
    for sid in sheet_ids:
        tag = next(
            (pt.character_tags[sid] for pt in series.points if sid in pt.character_tags),
            "covalent",
        )
        color = CHARACTER_TAG_COLORS[tag]
        seen_tags[tag] = color
        sheet_curves.append(
            {
                "id": sid,
                "label": sid,
                "character_tag": tag,
                "color": color,
                "energies_ha": [pt.sheet_energies.get(sid) for pt in series.points],
            }
        )

    structure_curves = []
    for st_id in structure_ids:
        tag = next(
            (pt.character_tags[st_id] for pt in series.points if st_id in pt.character_tags),
            "covalent",
        )
        color = CHARACTER_TAG_COLORS[tag]
        seen_tags[tag] = color
        structure_curves.append(
            {
                "id": st_id,
                "label": st_id,
                "character_tag": tag,
                "color": color,
                "energies_ha": [pt.structure_energies.get(st_id) for pt in series.points],
            }
        )

    max_states = max(len(pt.adiabatic_eigenvalues) for pt in series.points)
    adiabatic_curves = []
    for k in range(max_states):
        adiabatic_curves.append(
            {
                "state_index": k,
                "label": f"Adiabatic E{k}",
                "color": _ADIABATIC_CURVE_COLORS[k % len(_ADIABATIC_CURVE_COLORS)],
                "energies_ha": [
                    float(pt.adiabatic_eigenvalues[k]) if k < len(pt.adiabatic_eigenvalues) else None
                    for pt in series.points
                ],
            }
        )

    crossing_marker = series.minimum_adiabatic_gap()

    raw_point_status = series.metadata.get("point_status")
    status_by_idx: Dict[int, Dict[str, Any]] = {}
    if isinstance(raw_point_status, list):
        for entry in raw_point_status:
            if isinstance(entry, dict) and "point_index" in entry:
                status_by_idx[int(entry["point_index"])] = entry

    frames = []
    for pt in series.points:
        atoms, bonds = _compute_atoms_and_bonds_bohr(
            pt.geometry.elements,
            pt.geometry.coords_bohr,
            pt.geometry.atom_labels,
        )
        weight_entries = []
        for st_id in structure_ids:
            if st_id in pt.structure_weights:
                tag = pt.character_tags[st_id]
                weight_entries.append(
                    {
                        "id": st_id,
                        "weight": float(pt.structure_weights[st_id]),
                        "energy_ha": float(pt.structure_energies[st_id]),
                        "character_tag": tag,
                        "color": CHARACTER_TAG_COLORS[tag],
                    }
                )
        sheet_entries = []
        for sid in sheet_ids:
            if sid in pt.sheet_energies:
                tag = pt.character_tags[sid]
                sheet_entries.append(
                    {
                        "id": sid,
                        "energy_ha": float(pt.sheet_energies[sid]),
                        "character_tag": tag,
                        "color": CHARACTER_TAG_COLORS[tag],
                    }
                )
        st_rec = status_by_idx.get(pt.point_index)
        is_obstructed = bool(st_rec.get("obstructed", False)) if st_rec else False
        frames.append(
            {
                "point_index": pt.point_index,
                "coordinate": pt.coordinate,
                "label": pt.label or f"Point {pt.point_index}",
                "atoms": atoms,
                "bonds": bonds,
                "sheet_energies": sheet_entries,
                "structure_weights": weight_entries,
                "adiabatic_eigenvalues": [float(e) for e in pt.adiabatic_eigenvalues],
                "adiabatic_gap_ha": pt.adiabatic_gap_ha,
                "obstructed": is_obstructed,
                "convergence_status": st_rec,
            }
        )

    character_legend = [
        {"tag": tag, "color": color} for tag, color in seen_tags.items()
    ]
    n_obstructed = sum(1 for f in frames if f["obstructed"])

    return {
        "mode": "diabatic_crossing",
        "schema_version": series.schema_version,
        "title": str(resolved_title),
        "synthetic": bool(series.metadata.get("synthetic", raw_payload.get("synthetic", False))),
        "coordinate_label": series.coordinate_label,
        "coordinate_units": series.coordinate_units,
        "energy_units": series.energy_units,
        "fallback_notice": None,
        "n_obstructed_points": n_obstructed,
        "obstruction_note": series.metadata.get("obstruction_note"),
        "coordinates": coords,
        "sheet_curves": sheet_curves,
        "structure_curves": structure_curves,
        "adiabatic_curves": adiabatic_curves,
        "crossing_marker": crossing_marker,
        "diabatic_crossing_bohr": (
            raw_payload.get("diabatic_crossing_bohr")
            if isinstance(raw_payload, dict)
            else None
        ) or series.metadata.get("diabatic_crossing_bohr"),
        "description": (
            raw_payload.get("description")
            if isinstance(raw_payload, dict)
            else None
        ) or series.metadata.get("description"),
        "character_legend": character_legend,
        "frames": frames,
    }


def generate_diabatic_crossing_html(
    result: Union[Dict[str, Any], Any, str, Path],
    title: Optional[str] = None,
) -> str:
    """Generate standalone zero-CDN HTML for the character-colored diabatic crossing scrubber."""
    import html as html_lib

    data = generate_diabatic_crossing_data(result, title=title)
    safe_title = html_lib.escape(data["title"])
    payload_json = json.dumps(data).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{safe_title} - PHATPSY Diabatic Crossing Viewer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      min-height: 100vh;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 12px;
      padding: 12px 18px;
    }}
    .header h1 {{
      font-size: 1.1rem;
      font-weight: 700;
      color: #f8fafc;
    }}
    .badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    .badge {{
      font-size: 0.76rem;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 9999px;
      border: 1px solid rgba(148, 163, 184, 0.3);
      background: rgba(15, 23, 42, 0.7);
      color: #e2e8f0;
    }}
    .badge-crossing {{
      background: rgba(244, 63, 94, 0.16);
      border-color: rgba(244, 63, 94, 0.45);
      color: #fda4af;
    }}
    .badge-fallback {{
      background: rgba(245, 158, 11, 0.16);
      border-color: rgba(245, 158, 11, 0.45);
      color: #fcd34d;
    }}
    .panel {{
      background: rgba(30, 41, 59, 0.78);
      border: 1px solid rgba(148, 163, 184, 0.2);
      border-radius: 12px;
      padding: 14px 16px;
    }}
    .panel-title {{
      font-size: 0.85rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #94a3b8;
      margin-bottom: 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    #energy-svg {{
      width: 100%;
      height: 310px;
      display: block;
      cursor: crosshair;
      background: rgba(15, 23, 42, 0.65);
      border-radius: 8px;
    }}
    .legend-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-top: 10px;
      font-size: 0.8rem;
      color: #cbd5e1;
    }}
    .legend-item {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .swatch {{
      width: 18px;
      height: 3px;
      border-radius: 2px;
      display: inline-block;
    }}
    .swatch-dashed {{
      width: 18px;
      height: 0;
      border-top: 2px dashed #e2e8f0;
      display: inline-block;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: minmax(260px, 1fr) minmax(300px, 1.3fr);
      gap: 14px;
    }}
    @media (max-width: 780px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
    #geom-svg {{
      width: 100%;
      height: 220px;
      display: block;
      background: rgba(15, 23, 42, 0.65);
      border-radius: 8px;
      cursor: grab;
    }}
    .geom-meta {{
      margin-top: 8px;
      font-size: 0.78rem;
      color: #94a3b8;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .weight-row {{
      margin-bottom: 10px;
    }}
    .weight-header {{
      display: flex;
      justify-content: space-between;
      font-size: 0.82rem;
      margin-bottom: 4px;
    }}
    .weight-track {{
      width: 100%;
      height: 12px;
      background: rgba(15, 23, 42, 0.8);
      border-radius: 6px;
      overflow: hidden;
    }}
    .weight-fill {{
      height: 100%;
      border-radius: 6px;
      transition: width 80ms linear;
    }}
    .energy-table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 0.78rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .energy-table th, .energy-table td {{
      padding: 5px 8px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.14);
      text-align: left;
    }}
    .energy-table th {{
      color: #94a3b8;
      font-weight: 600;
    }}
    .scrubber {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      background: rgba(30, 41, 59, 0.9);
      border: 1px solid rgba(148, 163, 184, 0.24);
      border-radius: 12px;
      padding: 12px 16px;
    }}
    .scrubber button {{
      background: rgba(56, 189, 248, 0.16);
      color: #e0f2fe;
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .scrubber button:hover {{
      background: rgba(56, 189, 248, 0.28);
    }}
    .scrubber input[type="range"] {{
      flex: 1 1 220px;
      accent-color: #38bdf8;
    }}
    .scrubber-readout {{
      font-size: 0.82rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #e2e8f0;
      min-width: 210px;
      text-align: right;
    }}
    .fallback-box {{
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(245, 158, 11, 0.12);
      border: 1px solid rgba(245, 158, 11, 0.35);
      color: #fde68a;
      font-size: 0.82rem;
      margin-bottom: 10px;
    }}
    .caveat-banner {{
      padding: 10px 14px;
      border-radius: 10px;
      background: rgba(56, 189, 248, 0.10);
      border: 1px solid rgba(56, 189, 248, 0.32);
      color: #cbd5e1;
      font-size: 0.8rem;
      line-height: 1.45;
    }}
  </style>
</head>
<body>
  <div class="header">
    <h1>{safe_title}</h1>
    <div class="badges" id="header-badges"></div>
  </div>
  <div class="caveat-banner" id="caveat-banner" style="display:none;"></div>

  <div class="panel">
    <div class="panel-title">
      <span id="plot-heading">Diabatic &amp; Adiabatic Energy Profiles</span>
      <span id="gap-readout"></span>
    </div>
    <svg id="energy-svg" viewBox="0 0 820 310" role="img" aria-label="Diabatic and adiabatic energy curves"></svg>
    <div class="legend-bar" id="legend-bar"></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="panel-title">
        <span>Geometry Display (Bohr)</span>
        <span id="geom-frame-label"></span>
      </div>
      <svg id="geom-svg" viewBox="0 0 360 220" role="img" aria-label="Molecular geometry at current reaction coordinate"></svg>
      <div class="geom-meta" id="geom-meta"></div>
    </div>

    <div class="panel">
      <div class="panel-title">
        <span id="weights-heading">VB Structure Weights &amp; Energies</span>
        <span id="weights-sum"></span>
      </div>
      <div id="weights-container"></div>
    </div>
  </div>

  <div class="scrubber">
    <button type="button" id="prev-btn">Prev</button>
    <button type="button" id="play-btn">Play</button>
    <button type="button" id="next-btn">Next</button>
    <button type="button" id="crossing-btn" style="display:none;">Jump to Crossing</button>
    <input type="range" id="scrubber-slider" min="0" max="0" step="1" value="0" aria-label="Reaction coordinate scrubber">
    <div class="scrubber-readout" id="scrubber-readout"></div>
  </div>

  <script>
    const DATA = {payload_json};
    const frames = DATA.frames || [];
    const coords = DATA.coordinates || [];
    const isDiabatic = DATA.mode === "diabatic_crossing";

    let currentIdx = 0;
    let playTimer = null;
    let rotYaw = 0.45;
    let rotPitch = 0.25;

    // Header badges
    const badgesEl = document.getElementById("header-badges");
    if (isDiabatic) {{
      badgesEl.innerHTML += `<span class="badge">diabatic_series v${{DATA.schema_version}}</span>`;
      if (DATA.diabatic_crossing_bohr && DATA.diabatic_crossing_bohr.r_cross_bohr !== undefined) {{
        const dc = DATA.diabatic_crossing_bohr;
        badgesEl.innerHTML += `<span class="badge badge-crossing">Crossing: R_c = ${{Number(dc.r_cross_bohr).toFixed(4)}} Bohr</span>`;
      }}
      if (DATA.crossing_marker) {{
        const cm = DATA.crossing_marker;
        badgesEl.innerHTML += `<span class="badge badge-crossing">Min Gap: ΔE = ${{cm.gap_ha.toFixed(6)}} Ha @ q = ${{cm.coordinate.toFixed(3)}}</span>`;
      }}
      if (DATA.description) {{
        const bannerEl = document.getElementById("caveat-banner");
        if (bannerEl) {{
          bannerEl.textContent = String(DATA.description);
          bannerEl.style.display = "block";
        }}
      }}
      if (DATA.n_obstructed_points && DATA.n_obstructed_points > 0) {{
        badgesEl.innerHTML += `<span class="badge badge-fallback">Unconverged/Obstructed: ${{DATA.n_obstructed_points}}/${{frames.length}} pts</span>`;
      }}
    }} else {{
      document.getElementById("plot-heading").textContent = "Sheet-Level Energy Profile (Legacy Fallback)";
      document.getElementById("weights-heading").textContent = "Sheet-Level Energies";
      badgesEl.innerHTML += `<span class="badge badge-fallback">${{DATA.fallback_notice || "Legacy sheet-level view"}}</span>`;
    }}

    // Compute energy bounds across all curves
    const allEnergies = [];
    (DATA.sheet_curves || []).forEach(c => (c.energies_ha || []).forEach(v => {{ if (v !== null) allEnergies.push(v); }}));
    (DATA.structure_curves || []).forEach(c => (c.energies_ha || []).forEach(v => {{ if (v !== null) allEnergies.push(v); }}));
    (DATA.adiabatic_curves || []).forEach(c => (c.energies_ha || []).forEach(v => {{ if (v !== null) allEnergies.push(v); }}));

    const minX = Math.min(...coords);
    const maxX = Math.max(...coords);
    const rawMinY = Math.min(...allEnergies);
    const rawMaxY = Math.max(...allEnergies);
    const spanY = Math.max(rawMaxY - rawMinY, 1e-6);
    const minY = rawMinY - 0.08 * spanY;
    const maxY = rawMaxY + 0.08 * spanY;

    const W = 820, H = 310;
    const padL = 78, padR = 26, padT = 22, padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const sx = (q) => padL + (maxX > minX ? ((q - minX) / (maxX - minX)) * plotW : plotW / 2);
    const sy = (e) => padT + plotH - ((e - minY) / (maxY - minY)) * plotH;

    function buildPolyline(energies) {{
      const pts = [];
      for (let i = 0; i < coords.length; i++) {{
        const v = energies[i];
        if (v !== null && v !== undefined) {{
          pts.push(`${{sx(coords[i]).toFixed(2)}},${{sy(v).toFixed(2)}}`);
        }}
      }}
      return pts.join(" ");
    }}

    function renderLegend() {{
      const el = document.getElementById("legend-bar");
      const items = [];
      if (isDiabatic) {{
        (DATA.character_legend || []).forEach(item => {{
          items.push(`<span class="legend-item"><span class="swatch" style="background:${{item.color}}"></span>${{item.tag}} (diabatic)</span>`);
        }});
        (DATA.adiabatic_curves || []).forEach(c => {{
          items.push(`<span class="legend-item"><span class="swatch-dashed" style="border-top-color:${{c.color}}"></span>${{c.label}}</span>`);
        }});
        if (DATA.crossing_marker) {{
          items.push(`<span class="legend-item"><span class="swatch" style="background:#f43f5e"></span>Minimum Adiabatic Gap</span>`);
        }}
      }} else {{
        (DATA.sheet_curves || []).forEach(c => {{
          items.push(`<span class="legend-item"><span class="swatch" style="background:${{c.color}}"></span>${{c.label}}</span>`);
        }});
      }}
      el.innerHTML = items.join("");
    }}

    function renderEnergyPlot() {{
      const svg = document.getElementById("energy-svg");
      let parts = [];

      // Grid & ticks
      for (let t = 0; t <= 4; t++) {{
        const frac = t / 4;
        const y = padT + frac * plotH;
        const val = maxY - frac * (maxY - minY);
        parts.push(`<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{padL + plotW}}" y2="${{y.toFixed(1)}}" stroke="rgba(148,163,184,0.14)" />`);
        parts.push(`<text x="${{padL - 8}}" y="${{(y + 4).toFixed(1)}}" fill="#94a3b8" font-size="11" text-anchor="end">${{val.toFixed(4)}}</text>`);
      }}
      for (let t = 0; t <= 4; t++) {{
        const frac = t / 4;
        const x = padL + frac * plotW;
        const val = minX + frac * (maxX - minX);
        parts.push(`<line x1="${{x.toFixed(1)}}" y1="${{padT}}" x2="${{x.toFixed(1)}}" y2="${{padT + plotH}}" stroke="rgba(148,163,184,0.10)" />`);
        parts.push(`<text x="${{x.toFixed(1)}}" y="${{padT + plotH + 16}}" fill="#94a3b8" font-size="11" text-anchor="middle">${{val.toFixed(2)}}</text>`);
      }}

      // Axes
      parts.push(`<line x1="${{padL}}" y1="${{padT + plotH}}" x2="${{padL + plotW}}" y2="${{padT + plotH}}" stroke="#64748b" />`);
      parts.push(`<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT + plotH}}" stroke="#64748b" />`);
      parts.push(`<text x="${{padL + plotW / 2}}" y="${{H - 6}}" fill="#cbd5e1" font-size="12" text-anchor="middle">${{DATA.coordinate_label}}</text>`);
      parts.push(`<text x="16" y="${{padT + plotH / 2}}" fill="#cbd5e1" font-size="12" transform="rotate(-90 16 ${{padT + plotH / 2}})" text-anchor="middle">Energy (Ha)</text>`);

      // Diabatic sheet curves (colored by character tag)
      (DATA.sheet_curves || []).forEach(c => {{
        const pts = buildPolyline(c.energies_ha || []);
        if (pts) {{
          parts.push(`<polyline fill="none" stroke="${{c.color}}" stroke-width="2.6" points="${{pts}}" data-curve-id="${{c.id}}" data-character-tag="${{c.character_tag || ''}}" />`);
        }}
      }});

      // Adiabatic eigenvalue curves (dashed neutral lines showing avoided crossing)
      (DATA.adiabatic_curves || []).forEach(c => {{
        const pts = buildPolyline(c.energies_ha || []);
        if (pts) {{
          parts.push(`<polyline fill="none" stroke="${{c.color}}" stroke-width="2.0" stroke-dasharray="6,4" points="${{pts}}" data-adiabatic-state="${{c.state_index}}" />`);
        }}
      }});

      // Crossing marker at minimum adiabatic gap
      if (DATA.crossing_marker) {{
        const cm = DATA.crossing_marker;
        const cx = sx(cm.coordinate);
        const midY = sy(0.5 * (cm.e0_ha + cm.e1_ha));
        parts.push(`<line x1="${{cx.toFixed(2)}}" y1="${{padT}}" x2="${{cx.toFixed(2)}}" y2="${{padT + plotH}}" stroke="#f43f5e" stroke-width="1.6" stroke-dasharray="4,4" data-crossing-marker="true" />`);
        parts.push(`<polygon points="${{cx.toFixed(1)}},${{(midY - 7).toFixed(1)}} ${{(cx + 7).toFixed(1)}},${{midY.toFixed(1)}} ${{cx.toFixed(1)}},${{(midY + 7).toFixed(1)}} ${{(cx - 7).toFixed(1)}},${{midY.toFixed(1)}}" fill="#f43f5e" stroke="#fff" stroke-width="1.2" />`);
        parts.push(`<text x="${{(cx + 8).toFixed(1)}}" y="${{(padT + 14).toFixed(1)}}" fill="#fda4af" font-size="11" font-weight="600">Crossing (ΔE=${{cm.gap_ha.toFixed(4)}} Ha)</text>`);
      }}

      // Active scrubber cursor
      const activeQ = coords[currentIdx];
      const curX = sx(activeQ);
      parts.push(`<line x1="${{curX.toFixed(2)}}" y1="${{padT}}" x2="${{curX.toFixed(2)}}" y2="${{padT + plotH}}" stroke="#38bdf8" stroke-width="1.8" opacity="0.85" />`);

      // Active dots on sheet and adiabatic curves
      (DATA.sheet_curves || []).forEach(c => {{
        const v = (c.energies_ha || [])[currentIdx];
        if (v !== null && v !== undefined) {{
          parts.push(`<circle cx="${{curX.toFixed(2)}}" cy="${{sy(v).toFixed(2)}}" r="4.5" fill="${{c.color}}" stroke="#0f172a" stroke-width="1.5" />`);
        }}
      }});
      (DATA.adiabatic_curves || []).forEach(c => {{
        const v = (c.energies_ha || [])[currentIdx];
        if (v !== null && v !== undefined) {{
          parts.push(`<circle cx="${{curX.toFixed(2)}}" cy="${{sy(v).toFixed(2)}}" r="3.5" fill="${{c.color}}" stroke="#0f172a" stroke-width="1.2" />`);
        }}
      }});

      svg.innerHTML = parts.join("");
    }}

    function renderGeometry(frame) {{
      const svg = document.getElementById("geom-svg");
      const meta = document.getElementById("geom-meta");
      document.getElementById("geom-frame-label").textContent = frame.label || `Point ${{frame.point_index}}`;

      const atoms = frame.atoms || [];
      if (atoms.length === 0) {{
        svg.innerHTML = `<text x="180" y="114" fill="#94a3b8" font-size="12" text-anchor="middle">No nuclear coordinates in dataset</text>`;
        meta.textContent = "";
        return;
      }}

      // Center coordinates and project orthogonally with interactive yaw/pitch
      const cx0 = atoms.reduce((s, a) => s + a.xyz_bohr[0], 0) / atoms.length;
      const cy0 = atoms.reduce((s, a) => s + a.xyz_bohr[1], 0) / atoms.length;
      const cz0 = atoms.reduce((s, a) => s + a.xyz_bohr[2], 0) / atoms.length;

      const cosY = Math.cos(rotYaw), sinY = Math.sin(rotYaw);
      const cosP = Math.cos(rotPitch), sinP = Math.sin(rotPitch);

      const projected = atoms.map(a => {{
        const dx = a.xyz_bohr[0] - cx0;
        const dy = a.xyz_bohr[1] - cy0;
        const dz = a.xyz_bohr[2] - cz0;
        // Put z along horizontal axis by default so diatomics stretch left-to-right cleanly
        const x1 = dz * cosY + dx * sinY;
        const z1 = -dz * sinY + dx * cosY;
        const y2 = dy * cosP - z1 * sinP;
        const z2 = dy * sinP + z1 * cosP;
        return {{ atom: a, px: x1, py: y2, pz: z2 }};
      }});

      const maxSpan = Math.max(
        2.0,
        ...projected.map(p => Math.max(Math.abs(p.px), Math.abs(p.py)))
      );
      const scale = 82 / maxSpan;
      const gx = (x) => 180 + x * scale;
      const gy = (y) => 110 - y * scale;

      const parts = [];
      // Draw bonds or interatomic line for diatomic
      const bonds = frame.bonds || [];
      bonds.forEach(b => {{
        const p1 = projected[b.atom1], p2 = projected[b.atom2];
        if (!p1 || !p2) return;
        parts.push(`<line x1="${{gx(p1.px).toFixed(1)}}" y1="${{gy(p1.py).toFixed(1)}}" x2="${{gx(p2.px).toFixed(1)}}" y2="${{gy(p2.py).toFixed(1)}}" stroke="#94a3b8" stroke-width="3.5" stroke-linecap="round" />`);
      }});
      if (bonds.length === 0 && projected.length === 2) {{
        const p1 = projected[0], p2 = projected[1];
        parts.push(`<line x1="${{gx(p1.px).toFixed(1)}}" y1="${{gy(p1.py).toFixed(1)}}" x2="${{gx(p2.px).toFixed(1)}}" y2="${{gy(p2.py).toFixed(1)}}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,4" />`);
      }}

      // Depth-sort atoms back-to-front
      projected.slice().sort((a, b) => a.pz - b.pz).forEach(p => {{
        const rPx = Math.max(10, Math.min(24, (p.atom.radius_bohr || 1.2) * 7.5));
        const x = gx(p.px), y = gy(p.py);
        parts.push(`<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{rPx.toFixed(1)}}" fill="${{p.atom.color}}" stroke="#0f172a" stroke-width="1.8" />`);
        parts.push(`<text x="${{x.toFixed(1)}}" y="${{(y + 4).toFixed(1)}}" fill="#0f172a" font-size="11" font-weight="700" text-anchor="middle">${{p.atom.label}}</text>`);
      }});

      svg.innerHTML = parts.join("");

      if (atoms.length === 2) {{
        const a0 = atoms[0].xyz_bohr, a1 = atoms[1].xyz_bohr;
        const d = Math.hypot(a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]);
        meta.textContent = `R(${{atoms[0].label}}-${{atoms[1].label}}) = ${{d.toFixed(4)}} bohr (${{(d / 1.8897261246).toFixed(4)}} Å)`;
      }} else {{
        meta.textContent = `${{atoms.length}} atoms | ${{bonds.length}} bonds (drag to rotate)`;
      }}
    }}

    function renderWeights(frame) {{
      const container = document.getElementById("weights-container");
      const sumEl = document.getElementById("weights-sum");
      const gapEl = document.getElementById("gap-readout");

      if (!isDiabatic) {{
        sumEl.textContent = "";
        gapEl.textContent = "";
        let rows = (frame.sheet_energies || []).map(s =>
          `<tr><td><span class="swatch" style="background:${{s.color}}; vertical-align:middle; margin-right:6px;"></span>${{s.id}}</td><td>${{s.energy_ha.toFixed(6)}} Ha</td></tr>`
        ).join("");
        container.innerHTML =
          `<div class="fallback-box">${{DATA.fallback_notice || "Legacy sheet-level view (no diabatic_series block)"}}</div>` +
          `<table class="energy-table"><thead><tr><th>Sheet</th><th>Energy</th></tr></thead><tbody>${{rows}}</tbody></table>`;
        return;
      }}

      const weights = frame.structure_weights || [];
      const wSum = weights.reduce((acc, w) => acc + w.weight, 0);
      sumEl.textContent = `Σw = ${{wSum.toFixed(6)}}`;
      gapEl.textContent = frame.adiabatic_gap_ha !== null && frame.adiabatic_gap_ha !== undefined
        ? `Local ΔE = ${{frame.adiabatic_gap_ha.toFixed(6)}} Ha`
        : "";

      const bars = weights.map(w => {{
        const pct = Math.max(0, Math.min(100, w.weight * 100));
        return `
          <div class="weight-row">
            <div class="weight-header">
              <span><strong>${{w.id}}</strong> <span style="color:${{w.color}}">[${{w.character_tag}}]</span></span>
              <span>${{pct.toFixed(2)}}% | H = ${{w.energy_ha.toFixed(6)}} Ha</span>
            </div>
            <div class="weight-track">
              <div class="weight-fill" style="width:${{pct.toFixed(2)}}%; background:${{w.color}};"></div>
            </div>
          </div>`;
      }}).join("");

      const eigRows = (frame.adiabatic_eigenvalues || []).map((e, k) =>
        `<tr><td>Adiabatic E${{k}}</td><td>${{e.toFixed(6)}} Ha</td></tr>`
      ).join("");

      let obstructionHtml = "";
      if (frame.obstructed) {{
        const cs = frame.convergence_status || {{}};
        const detail = (cs.oo1_stop_reason || cs.oo2_stop_reason)
          ? ` (E1: ${{cs.oo1_stop_reason || "n/a"}}, E2: ${{cs.oo2_stop_reason || "n/a"}})`
          : "";
        obstructionHtml = `<div class="fallback-box">Unconverged / obstructed point${{detail}}</div>`;
      }}

      container.innerHTML =
        obstructionHtml +
        bars +
        `<table class="energy-table"><thead><tr><th>Adiabatic State</th><th>Eigenvalue</th></tr></thead><tbody>${{eigRows}}</tbody></table>`;
    }}

    function applyFrame(idx) {{
      currentIdx = Math.max(0, Math.min(frames.length - 1, idx));
      const frame = frames[currentIdx];
      const slider = document.getElementById("scrubber-slider");
      slider.value = String(currentIdx);
      document.getElementById("scrubber-readout").textContent =
        `Point ${{currentIdx + 1}} / ${{frames.length}} | q = ${{frame.coordinate.toFixed(3)}}`;
      renderEnergyPlot();
      renderGeometry(frame);
      renderWeights(frame);
    }}

    // Wire scrubber controls
    const slider = document.getElementById("scrubber-slider");
    slider.max = String(Math.max(0, frames.length - 1));
    slider.addEventListener("input", (e) => applyFrame(parseInt(e.target.value, 10)));
    document.getElementById("prev-btn").addEventListener("click", () => applyFrame(currentIdx - 1));
    document.getElementById("next-btn").addEventListener("click", () => applyFrame(currentIdx + 1));

    const playBtn = document.getElementById("play-btn");
    playBtn.addEventListener("click", () => {{
      if (playTimer) {{
        clearInterval(playTimer);
        playTimer = null;
        playBtn.textContent = "Play";
      }} else {{
        playBtn.textContent = "Pause";
        playTimer = setInterval(() => applyFrame((currentIdx + 1) % frames.length), 160);
      }}
    }});

    if (DATA.crossing_marker) {{
      const cBtn = document.getElementById("crossing-btn");
      cBtn.style.display = "inline-block";
      cBtn.addEventListener("click", () => applyFrame(DATA.crossing_marker.point_index));
    }}

    // Click on energy SVG to scrub directly
    const energySvg = document.getElementById("energy-svg");
    energySvg.addEventListener("click", (evt) => {{
      const rect = energySvg.getBoundingClientRect();
      const xSvg = ((evt.clientX - rect.left) / rect.width) * W;
      let bestIdx = 0, bestDist = Infinity;
      for (let i = 0; i < coords.length; i++) {{
        const d = Math.abs(sx(coords[i]) - xSvg);
        if (d < bestDist) {{ bestDist = d; bestIdx = i; }}
      }}
      applyFrame(bestIdx);
    }});

    // Drag on geometry SVG to rotate 3D projection
    const geomSvg = document.getElementById("geom-svg");
    let dragging = false, lastX = 0, lastY = 0;
    geomSvg.addEventListener("mousedown", (e) => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
    window.addEventListener("mouseup", () => {{ dragging = false; }});
    window.addEventListener("mousemove", (e) => {{
      if (!dragging) return;
      rotYaw += (e.clientX - lastX) * 0.015;
      rotPitch += (e.clientY - lastY) * 0.015;
      lastX = e.clientX;
      lastY = e.clientY;
      renderGeometry(frames[currentIdx]);
    }});

    renderLegend();
    applyFrame(0);
  </script>
</body>
</html>
"""


def visualize_diabatic_crossing(
    result: Union[Dict[str, Any], Any, str, Path],
    output_path: Optional[Union[str, Path]] = None,
    open_browser: bool = False,
    title: Optional[str] = None,
) -> str:
    """Render standalone HTML for the diabatic crossing scrubber (or legacy fallback)."""
    html_content = generate_diabatic_crossing_html(result, title=title)
    if output_path:
        out_file: Optional[Path] = Path(output_path)
    elif open_browser:
        out_file = Path(tempfile.gettempdir()) / "phatpsy_diabatic_crossing.html"
    else:
        out_file = None

    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        if open_browser:
            webbrowser.open(out_file.as_uri())

    return html_content


def show_diabatic_crossing(
    result: Union[Dict[str, Any], Any, str, Path],
    height: int = 720,
    title: Optional[str] = None,
):
    """Display the interactive diabatic crossing viewer inside Jupyter notebooks."""
    import html as html_lib
    import warnings

    html_code = generate_diabatic_crossing_html(result, title=title)
    escaped_html = html_lib.escape(html_code, quote=True)
    iframe_html = (
        f'<div style="width:100%; border-radius:8px; overflow:hidden; '
        f'border:1px solid rgba(255,255,255,0.15); background:#0f172a;">'
        f'<iframe srcdoc="{escaped_html}" width="100%" height="{height}" '
        f'sandbox="allow-scripts allow-same-origin allow-popups" '
        f'style="border:none; width:100%; height:{height}px; display:block; background:#0f172a;"></iframe>'
        f'</div>'
    )
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="IPython.*")
            from IPython.display import HTML
            return HTML(iframe_html)
    except ImportError:
        return iframe_html






