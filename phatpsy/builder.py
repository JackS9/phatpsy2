# phatpsy/builder.py
"""
High-level molecule builder for PHATPSY calculations.
Constructs CalculationDecks from standard Cartesian coordinates, XYZ files,
or diatomic specifications, automatically binding Clementi & Roetti and Thakkar
STO basis functions, exponents, and starting orbital configurations.
"""
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any, Union, Sequence
import re
import numpy as np

from phatpsy.schema import (
    CalculationDeck,
    ControlConfig,
    AtomConfig,
    ElementConfig,
    SymmetrySpec,
    ValenceOrbital,
    ATOMIC_NUMBERS,
    n_valence_orbitals,
    occupied_valency,
    valence_net_spin,
)
from phatpsy.basis import list_available_elements, get_element_basis

BOHR_PER_ANGSTROM: float = 1.8897261245650618


def parse_geometry(
    geometry: Union[str, Path, List[Any]],
    units: str = "bohr",
) -> List[AtomConfig]:
    """
    Parses molecular geometry from various Python representations or XYZ files.

    Supported inputs:
    - Path or file path to an .xyz file
    - Multi-line XYZ string or list of lines
    - List of tuples: [("C", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 2.132])]
    - List of 4-tuples: [("C", 0.0, 0.0, 0.0), ("O", 0.0, 0.0, 2.132)]
    - List of dicts: [{"element": "C", "xyz": [0, 0, 0]}, ...]
    - List of AtomConfig objects

    Args:
        geometry: Input geometry representation.
        units: 'bohr' (default, atomic units) or 'angstrom' / 'aa'.

    Returns:
        List of AtomConfig objects with Cartesian coordinates in Bohr.
    """
    to_bohr = BOHR_PER_ANGSTROM if units.lower() in ("angstrom", "angstroms", "aa", "a") else 1.0

    # 0. ASE Atoms object or duck-typed structure
    if hasattr(geometry, "get_positions") and hasattr(geometry, "get_chemical_symbols"):
        from phatpsy.formats import from_ase
        return from_ase(geometry, units=units)

    # 1. Path or filename
    if isinstance(geometry, (str, Path)):
        from phatpsy.formats import (
            detect_format,
            parse_pdb,
            parse_gaussian,
            parse_poscar,
            parse_mol2,
            parse_cml,
            parse_ase,
            HAS_ASE,
        )
        s_str = str(geometry)
        is_path_file = False
        if "\n" not in s_str and "\r" not in s_str:
            try:
                is_path_file = Path(s_str).is_file()
            except (OSError, ValueError):
                is_path_file = False

        fmt = detect_format(geometry)
        if fmt == "pdb":
            return parse_pdb(geometry, units=units)
        elif fmt == "gaussian":
            atoms, _, _, _ = parse_gaussian(geometry, units=units)
            return atoms
        elif fmt == "poscar":
            atoms, _, _ = parse_poscar(geometry, units=units)
            return atoms
        elif fmt == "mol2":
            return parse_mol2(geometry, units=units)
        elif fmt == "cml":
            return parse_cml(geometry, units=units)
        elif fmt in ("cif", "gro", "mol", "sdf", "gen", "car", "arc", "res", "cell", "extxyz", "lammps-data", "ase"):
            return parse_ase(geometry, format=fmt if fmt not in ("ase", "lammps-data") else None, units=units)
        elif is_path_file:
            content = Path(s_str).read_text(encoding="utf-8")
            xyz_atoms = _parse_xyz_string(content, to_bohr)
            if xyz_atoms:
                return xyz_atoms
            if HAS_ASE:
                try:
                    return parse_ase(Path(s_str), units=units)
                except Exception:
                    pass
            raise ValueError(f"Geometry file could not be parsed: {geometry}")
        elif isinstance(geometry, str) and ("\n" in geometry or ";" in geometry):
            # Check if string is Mol2 format
            if fmt == "mol2" or "@<TRIPOS>" in geometry:
                return parse_mol2(geometry, units=units)
            # Check if string is CML format
            if fmt == "cml" or "<molecule" in geometry.lower() or "<cml" in geometry.lower() or "xml-cml.org" in geometry.lower():
                return parse_cml(geometry, units=units)
            # Check if string is CIF format
            if HAS_ASE and (fmt == "cif" or "data_" in geometry[:50]):
                try:
                    return parse_ase(geometry, format="cif", units=units)
                except Exception:
                    pass
            return _parse_xyz_string(geometry, to_bohr)
        else:
            raise ValueError(f"Geometry string could not be resolved as a file or XYZ block: {geometry}")

    # 2. List of inputs
    if not isinstance(geometry, (list, tuple)):
        raise TypeError(f"Unsupported geometry type: {type(geometry)}")

    atom_configs: List[AtomConfig] = []
    for item in geometry:
        if isinstance(item, AtomConfig):
            # Scale coordinates if requested
            if to_bohr != 1.0:
                xyz_scaled = [c * to_bohr for c in item.xyz]
                atom_configs.append(AtomConfig(
                    element=item.element,
                    id=item.id,
                    xyz=xyz_scaled,
                    equivalent_to=item.equivalent_to,
                    symmetry_op=item.symmetry_op,
                    symmetry_axis=item.symmetry_axis,
                    symmetry=item.symmetry,
                    charge=item.charge,
                    clamped=(item.clamped if getattr(item, "_clamped_explicit", False) and not getattr(item, "_used_fixed_alias", False) else None),
                    fixed=(item.fixed if getattr(item, "_clamped_explicit", False) and getattr(item, "_used_fixed_alias", False) else None),
                    fixed_state=item.fixed_state,
                    virtual=(item.virtual if getattr(item, "_virtual_explicit", False) else None),
                    active=item.active,
                    spin_flip=item.spin_flip,
                    spin=item.spin,
                    basis=item.basis,
                    hybridization=item.hybridization,
                    valence_config=item.valence_config,
                    embedded_state=item.embedded_state,
                    starting_orbitals=item.starting_orbitals,
                ))
            else:
                atom_configs.append(item)

        elif isinstance(item, dict):
            raw_sym = str(item.get("element", item.get("symbol", ""))).strip()
            sym, is_virt, is_fix, spin_tag = _extract_atom_modifiers(raw_sym)
            xyz = item.get("xyz", [0.0, 0.0, 0.0])
            xyz_b = [float(c) * to_bohr for c in xyz]
            symm = item.get("symmetry")
            symm_obj = SymmetrySpec(**symm) if isinstance(symm, dict) else symm
            spin_val = item.get("spin", spin_tag)
            spin_flip_val = bool(item.get("spin_flip", spin_val == "down"))
            raw_clamped = item.get("clamped")
            if raw_clamped is not None:
                raw_clamped = bool(raw_clamped)
            if "fixed" in item and item["fixed"] is not None:
                raw_fixed = bool(item["fixed"])
            elif "is_fixed" in item and item["is_fixed"] is not None:
                raw_fixed = bool(item["is_fixed"])
            elif is_fix:
                raw_fixed = True
            else:
                raw_fixed = None
            raw_fixed_state = bool(item["fixed_state"]) if item.get("fixed_state") is not None else None
            if "virtual" in item and item["virtual"] is not None:
                raw_virtual = bool(item["virtual"])
            elif "is_virtual" in item and item["is_virtual"] is not None:
                raw_virtual = bool(item["is_virtual"])
            elif is_virt:
                raw_virtual = True
            else:
                raw_virtual = None
            atom_configs.append(AtomConfig(
                element=sym,
                id=item.get("id"),
                xyz=xyz_b,
                equivalent_to=item.get("equivalent_to", item.get("eq")),
                symmetry_op=item.get("symmetry_op", item.get("sym")),
                symmetry_axis=item.get("symmetry_axis", item.get("axis")),
                symmetry=symm_obj,
                charge=float(item.get("charge", 0.0)),
                clamped=raw_clamped,
                fixed=raw_fixed,
                fixed_state=raw_fixed_state,
                virtual=raw_virtual,
                active=(bool(item["active"]) if item.get("active") is not None else None),
                spin_flip=spin_flip_val,
                spin=spin_val,
                basis=item.get("basis"),
                hybridization=item.get("hybridization"),
                valence_config=item.get("valence_config"),
                embedded_state=item.get("embedded_state"),
                starting_orbitals=item.get("starting_orbitals"),
            ))

        elif isinstance(item, (list, tuple)):
            if len(item) == 2:
                # ("C", [x, y, z]) or ("C", (x, y, z))
                raw_sym = str(item[0]).strip()
                sym, is_virt, is_fix, spin_tag = _extract_atom_modifiers(raw_sym)
                coords = [float(c) * to_bohr for c in item[1]]
                if len(coords) != 3:
                    raise ValueError(f"Expected 3 coordinates for atom {sym}, got {len(coords)}")
                atom_configs.append(AtomConfig(
                    element=sym,
                    xyz=coords,
                    fixed=is_fix,
                    virtual=is_virt,
                    spin_flip=(spin_tag == "down"),
                    spin=spin_tag,
                ))
            elif len(item) == 3 and isinstance(item[2], (dict, str)):
                # ("C", [x, y, z], {...}) or ("C", [x, y, z], "virtual")
                raw_sym = str(item[0]).strip()
                sym, is_virt, is_fix, spin_tag = _extract_atom_modifiers(raw_sym)
                coords = [float(c) * to_bohr for c in item[1]]
                opts = item[2]
                basis_val = None
                hyb_val = None
                val_cfg_val = None
                id_val = None
                if isinstance(opts, str):
                    opt_lower = opts.lower()
                    is_virt = is_virt or ("virt" in opt_lower or "ghost" in opt_lower)
                    is_fix = is_fix or ("fix" in opt_lower)
                    if opt_lower in ("down", "beta", "flip", "-"):
                        spin_tag = "down"
                    elif opt_lower in ("up", "alpha", "+"):
                        spin_tag = "up"
                    symm_obj = None
                    charge = 0.0
                else:
                    id_val = opts.get("id")
                    is_virt = bool(opts.get("virtual", is_virt))
                    is_fix = bool(opts.get("fixed", is_fix))
                    spin_tag = opts.get("spin", spin_tag)
                    if opts.get("spin_flip"):
                        spin_tag = "down"
                    charge = float(opts.get("charge", 0.0))
                    symm = opts.get("symmetry")
                    symm_obj = SymmetrySpec(**symm) if isinstance(symm, dict) else symm
                    basis_val = opts.get("basis")
                    hyb_val = opts.get("hybridization")
                    val_cfg_val = opts.get("valence_config")
                atom_configs.append(AtomConfig(
                    element=sym,
                    id=id_val,
                    xyz=coords,
                    symmetry=symm_obj,
                    charge=charge,
                    fixed=is_fix,
                    virtual=is_virt,
                    spin_flip=(spin_tag == "down"),
                    spin=spin_tag,
                    basis=basis_val,
                    hybridization=hyb_val,
                    valence_config=val_cfg_val,
                ))
            elif len(item) == 4:
                # ("C", x, y, z)
                raw_sym = str(item[0]).strip()
                sym, is_virt, is_fix, spin_tag = _extract_atom_modifiers(raw_sym)
                coords = [float(item[1]) * to_bohr, float(item[2]) * to_bohr, float(item[3]) * to_bohr]
                atom_configs.append(AtomConfig(
                    element=sym,
                    xyz=coords,
                    fixed=is_fix,
                    virtual=is_virt,
                    spin_flip=(spin_tag == "down"),
                    spin=spin_tag,
                ))
            else:
                raise ValueError(f"Unrecognized atom tuple format with length {len(item)}: {item}")
        else:
            raise TypeError(f"Unrecognized atom item in geometry list: {item}")

    return atom_configs


def _extract_atom_modifiers(raw_sym: str) -> Tuple[str, bool, bool, Optional[str]]:
    """Helper to detect ghost/virtual, fixed, or spin-flipped prefixes on element symbols."""
    is_virt = False
    is_fix = False
    spin = None
    clean = raw_sym.strip()

    if re.match(r"^(gh\.|x\.|bq\.|ghost[-_])", clean, re.IGNORECASE):
        is_virt = True
        clean = re.sub(r"^(gh\.|x\.|bq\.|ghost[-_])", "", clean, flags=re.IGNORECASE)
    elif re.match(r"^(fixed[\.\-_])", clean, re.IGNORECASE):
        is_fix = True
        clean = re.sub(r"^(fixed[\.\-_])", "", clean, flags=re.IGNORECASE)
    elif re.match(r"^(flip[\.\-_]|down[\.\-_]|beta[\.\-_])", clean, re.IGNORECASE):
        spin = "down"
        clean = re.sub(r"^(flip[\.\-_]|down[\.\-_]|beta[\.\-_])", "", clean, flags=re.IGNORECASE)
    elif re.match(r"^(up[\.\-_]|alpha[\.\-_])", clean, re.IGNORECASE):
        spin = "up"
        clean = re.sub(r"^(up[\.\-_]|alpha[\.\-_])", "", clean, flags=re.IGNORECASE)

    return clean.capitalize(), is_virt, is_fix, spin


def _parse_xyz_string(text: str, to_bohr: float) -> List[AtomConfig]:
    """Helper to parse raw XYZ text format with optional modifiers."""
    lines = [line.strip() for line in text.replace(";", "\n").splitlines() if line.strip()]
    if not lines:
        return []

    start_idx = 0
    if lines[0].isdigit():
        start_idx = 2  # skip count and comment line

    atoms: List[AtomConfig] = []
    for line in lines[start_idx:]:
        tokens = line.split()
        if len(tokens) >= 4:
            sym, is_virt, is_fix, spin_tag = _extract_atom_modifiers(tokens[0])
            if not sym.isalpha():
                continue
            x = float(tokens[1]) * to_bohr
            y = float(tokens[2]) * to_bohr
            z = float(tokens[3]) * to_bohr

            if len(tokens) >= 5:
                tag = tokens[4].strip().lower()
                if "virt" in tag or "ghost" in tag:
                    is_virt = True
                if "fix" in tag:
                    is_fix = True
                if tag in ("down", "beta", "flip", "-"):
                    spin_tag = "down"
                elif tag in ("up", "alpha", "+"):
                    spin_tag = "up"

            atoms.append(AtomConfig(
                element=sym,
                xyz=[x, y, z],
                fixed=is_fix,
                virtual=is_virt,
                spin_flip=(spin_tag == "down"),
                spin=spin_tag,
            ))

    return atoms


def build_molecule(
    geometry: Union[str, Path, List[Any]],
    basis: Union[str, Dict[str, str]] = "DZP",
    title: Optional[str] = None,
    control: Optional[ControlConfig] = None,
    units: str = "bohr",
    spin_unrestricted: bool = True,
    spins: Optional[Union[List[str], Dict[str, str], str]] = None,
    net_spin: Optional[int] = None,
    physical_net_spin: Optional[int] = None,
    ferromagnetic_links: Optional[List[Tuple[Union[str, int], Union[str, int]]]] = None,
    auto_spin_flip: Optional[bool] = None,
    require_bipartite: bool = False,
    embedded_atoms: Optional[Dict[Union[str, int], Any]] = None,
    hybridization: Optional[Union[str, Sequence[Optional[str]], Dict[str, str]]] = None,
    valence_configs: Optional[Union[Sequence[Optional[List[Any]]], Dict[Union[str, int], List[Any]]]] = None,
    seed_hybrids: bool = False,
    extra_namelist: Optional[Dict[str, Any]] = None,
) -> CalculationDeck:
    """
    Builds a complete, validated CalculationDeck for any molecule.

    Args:
        geometry: Atoms and coordinates (list of tuples/dicts, or XYZ text/file).
        basis: Global basis set name ('DZ', 'SZ', 'THAKKAR') or per-element dict
               (e.g. {'C': 'DZ', 'H': 'THAKKAR'}).
        title: Title for the calculation deck.
        control: Optional ControlConfig instance.
        units: 'bohr' (default) or 'angstrom'.
        spin_unrestricted: True for UHF (QOPEN=T), False for RHF.
        spins: Explicit per-atom spin assignments ('up' or 'down'). Can be a list of strings
               matching atoms, a dict of {atom_id: 'up'/'down'}, or a uniform string.
        net_spin: Integer (n_up - n_down), default 0. Asserts (n_up - n_down) == net_spin.
        ferromagnetic_links: Optional list of bond pairs [(id1, id2), ...] selected as
                             ferromagnetic couplings in frustrated (non-bipartite) rings.
        auto_spin_flip: [DEPRECATED] Automated alternating spin guessing. Identifies and
                        reports ferromagnetic couplings, or raises if require_bipartite=True.
        require_bipartite: If True, strictly refuses non-bipartite graphs with NonBipartiteSpinGraphError.
        embedded_atoms: Optional mapping of atom ID, index, or element to EmbeddedAtomState
                        or dict, overriding default basis starting orbitals.
        extra_namelist: Additional &CTLINP parameters.

    Returns:
        A ready-to-run CalculationDeck.
    """
    import warnings
    parsed_title = ""
    poscar_cell = None
    poscar_pbc = None

    if hasattr(geometry, "get_positions") and hasattr(geometry, "get_chemical_symbols"):
        if not title:
            parsed_title = "PHATPSY Calculation (ASE)"
        try:
            magmoms = geometry.get_initial_magnetic_moments()
            n_up = sum(1 for m in magmoms if m > 0)
            n_down = sum(1 for m in magmoms if m < 0)
            if net_spin is None and (n_up > 0 or n_down > 0):
                net_spin = n_up - n_down
            if spins is None and (n_up > 0 or n_down > 0):
                if all(m != 0 for m in magmoms):
                    spins = ["up" if m > 0 else "down" for m in magmoms]
        except Exception:
            pass

    elif isinstance(geometry, (str, Path)):
        from phatpsy.formats import detect_format, parse_gaussian, parse_poscar
        fmt = detect_format(geometry)
        if fmt == "gaussian":
            _, g_charge, g_mult, parsed_title = parse_gaussian(geometry, units=units)
            if net_spin is None and g_mult > 1:
                net_spin = g_mult - 1
        elif fmt == "poscar":
            _, poscar_cell, poscar_title = parse_poscar(geometry, units=units)
            parsed_title = poscar_title
            poscar_pbc = [True, True, True]

    if not title:
        title = parsed_title or "PHATPSY Calculation"

    atoms = parse_geometry(geometry, units=units)
    if not atoms:
        raise ValueError("Cannot build molecule deck from empty geometry.")

    elem_counts: Dict[str, int] = {}
    for a in atoms:
        sym = a.element.strip().capitalize()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        if not a.id:
            a.id = f"{sym}{elem_counts[sym]}"

    detected_ferromagnetic_reports: List[Any] = []
    detected_ferromagnetic_links: List[Tuple[str, str]] = []

    # Deprecated auto_spin_flip shim
    if auto_spin_flip is not None:
        warnings.warn(
            "The 'auto_spin_flip' parameter in build_molecule is deprecated and will be removed in a future release. "
            "Specify explicit per-atom spins or pass 'spins' parameter instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if auto_spin_flip and spins is None:
            from phatpsy.spin import assign_alternating_spin
            atoms, reports = assign_alternating_spin(
                atoms,
                ferromagnetic_links=ferromagnetic_links,
                require_bipartite=require_bipartite,
                return_reports=True,
            )
            detected_ferromagnetic_reports = reports
            detected_ferromagnetic_links = [r.atom_pair for r in reports]


    # Assign explicit spins if provided
    if spins is not None:
        if isinstance(spins, (list, tuple)):
            if len(spins) != len(atoms):
                raise ValueError(
                    f"Length of explicit spins list ({len(spins)}) must match number of atoms ({len(atoms)})."
                )
            for idx, s in enumerate(spins):
                if s is None:
                    raise ValueError(f"Explicit spin at index {idx} is None. Spin must be 'up' or 'down'.")
                atoms[idx].spin = s
        elif isinstance(spins, dict):
            for idx, a in enumerate(atoms):
                s = spins.get(a.id) if a.id else None
                if s is None:
                    s = spins.get(idx, spins.get(str(idx), spins.get(a.element)))
                if s is not None:
                    atoms[idx].spin = s
        elif isinstance(spins, str):
            for a in atoms:
                a.spin = spins

    if hybridization is not None:
        if isinstance(hybridization, str):
            for a in atoms:
                a.hybridization = hybridization.strip().lower()
        elif isinstance(hybridization, (list, tuple)):
            if len(hybridization) != len(atoms):
                raise ValueError(
                    f"Length of hybridization list ({len(hybridization)}) must match number of atoms ({len(atoms)})."
                )
            for idx, h in enumerate(hybridization):
                if h is not None:
                    atoms[idx].hybridization = str(h).strip().lower()
        elif isinstance(hybridization, dict):
            for idx, a in enumerate(atoms):
                h = hybridization.get(a.id) if a.id else None
                if h is None:
                    h = hybridization.get(idx, hybridization.get(str(idx), hybridization.get(a.element)))
                if h is not None:
                    a.hybridization = str(h).strip().lower()

    if valence_configs is not None:
        if isinstance(valence_configs, (list, tuple)):
            if len(valence_configs) != len(atoms):
                raise ValueError(
                    f"Length of valence_configs list ({len(valence_configs)}) must match number of atoms ({len(atoms)})."
                )
            for idx, vc in enumerate(valence_configs):
                if vc is not None:
                    atoms[idx].valence_config = [
                        v if isinstance(v, ValenceOrbital) else ValenceOrbital.from_dict(v)
                        for v in vc
                    ]
        elif isinstance(valence_configs, dict):
            for idx, a in enumerate(atoms):
                vc = valence_configs.get(a.id) if a.id else None
                if vc is None:
                    vc = valence_configs.get(idx, valence_configs.get(str(idx), valence_configs.get(a.element)))
                if vc is not None:
                    a.valence_config = [
                        v if isinstance(v, ValenceOrbital) else ValenceOrbital.from_dict(v)
                        for v in vc
                    ]

    # Re-validate atom-local valence_config if spins, hybridization, or valence_configs were updated
    for a in atoms:
        if a.valence_config is not None:
            a.validate_valence_config()

    # Restricted (closed-shell) decks have one spin channel; per-atom labels are optional
    # and ignored by the engine.
    restricted = (not control.spin_unrestricted) if control is not None else (not spin_unrestricted)
    if restricted and all(a.spin is None for a in atoms):
        resolved_net_spin = 0 if net_spin is None else net_spin
    else:
        # Enforce Requirement 1: Explicit per-atom spins, no None
        for a in atoms:
            if a.spin not in ("up", "down"):
                raise ValueError(
                    f"Atom '{a.id or a.element}' has unassigned or invalid spin ({a.spin!r}). "
                    f"Every atom in a built deck must carry an explicit spin ('up' or 'down'). "
                    f"None anywhere in the spin path is a hard error."
                )

        # Enforce Requirement 2: Net spin check (n_up - n_down == net_spin)
        n_up = sum(1 for a in atoms if a.spin == "up")
        n_down = sum(1 for a in atoms if a.spin == "down")
        calc_net = n_up - n_down

        if net_spin is None:
            resolved_net_spin = calc_net
        else:
            if calc_net != net_spin:
                raise ValueError(
                    f"Net spin mismatch in build_molecule: calculated n_up ({n_up}) - n_down ({n_down}) = {calc_net}, "
                    f"but net_spin={net_spin} was requested."
                )
            resolved_net_spin = net_spin

    if embedded_atoms:
        for idx, atom in enumerate(atoms):
            emb = None
            if atom.id and atom.id in embedded_atoms:
                emb = embedded_atoms[atom.id]
            elif idx in embedded_atoms:
                emb = embedded_atoms[idx]
            elif str(idx) in embedded_atoms:
                emb = embedded_atoms[str(idx)]
            elif atom.element in embedded_atoms:
                emb = embedded_atoms[atom.element]
            if emb is not None:
                atom.embedded_state = emb

    if isinstance(basis, dict):
        for idx, atom in enumerate(atoms):
            if atom.id and atom.id in basis:
                atom.basis = basis[atom.id]
            elif idx in basis:
                atom.basis = basis[idx]
            elif str(idx) in basis:
                atom.basis = basis[str(idx)]

    if control is None:
        ctrl_extra = dict(extra_namelist or {})
        control = ControlConfig(
            spin_unrestricted=spin_unrestricted,
            extra_namelist=ctrl_extra,
            default_basis=(basis if isinstance(basis, str) else basis.get("default", basis.get("*")) if isinstance(basis, dict) else None),
        )
    else:
        if extra_namelist:
            control.extra_namelist.update(extra_namelist)
        if control.default_basis is None:
            if isinstance(basis, str):
                control.default_basis = basis
            elif isinstance(basis, dict) and ("default" in basis or "*" in basis):
                control.default_basis = basis.get("default", basis.get("*"))

    # Determine unique elements and populate ElementConfigs
    unique_symbols = []
    for atom in atoms:
        if atom.element not in unique_symbols:
            unique_symbols.append(atom.element)

    elements_dict: Dict[str, ElementConfig] = {}
    for sym in unique_symbols:
        b_name = None
        if isinstance(basis, dict) and sym in basis:
            b_name = basis[sym]
        elif isinstance(basis, str):
            b_name = basis

        if b_name:
            ed = get_element_basis(sym, basis_name=b_name)
            elements_dict[sym] = ElementConfig(
                symbol=sym,
                atomic_number=ed.atomic_number,
                basis=ed.basis_name,
                description=ed.description,
                functions=ed.functions,
            )

    resolved_f_links = detected_ferromagnetic_links or (
        [tuple(str(x) for x in link) for link in ferromagnetic_links] if ferromagnetic_links else []
    )
    deck = CalculationDeck(
        title=title,
        control=control,
        geometry=atoms,
        elements=elements_dict,
        basis=(basis if isinstance(basis, str) else None),
        net_spin=resolved_net_spin,
        ferromagnetic_links=resolved_f_links,
        ferromagnetic_reports=detected_ferromagnetic_reports,
    )

    if physical_net_spin is not None:
        calc_phys = deck.physical_net_spin
        if calc_phys is None:
            raise ValueError(
                f"Cannot verify physical_net_spin={physical_net_spin}: not all non-virtual atoms have a "
                f"valence_config or starting_orbitals spin source."
            )
        if calc_phys != int(physical_net_spin):
            raise ValueError(
                f"Physical net spin (2S) mismatch in build_molecule: sum of net_orbital_spin across atoms is "
                f"{calc_phys}, but physical_net_spin={physical_net_spin} was requested."
            )

    if hasattr(geometry, "cell") and np.any(geometry.cell):
        deck.cell = (np.array(geometry.cell, dtype=np.float64) * BOHR_PER_ANGSTROM).tolist()
    elif poscar_cell is not None:
        deck.cell = poscar_cell.tolist()

    if hasattr(geometry, "pbc"):
        deck.pbc = geometry.pbc.tolist() if hasattr(geometry.pbc, "tolist") else list(geometry.pbc)
    elif poscar_pbc is not None:
        deck.pbc = poscar_pbc

    if seed_hybrids and bool(deck.elements):
        from phatpsy.hybrids import apply_hybrid_seeds
        apply_hybrid_seeds(deck)
    elif bool(deck.elements):
        if (
            len(deck.geometry) == 2
            and all(getattr(a, "hybridization", None) == "sp" for a in deck.geometry)
            and any(not a.starting_orbitals and not a.embedded_state for a in deck.geometry)
        ):
            from phatpsy.hybrids import apply_hybrid_seeds
            apply_hybrid_seeds(deck, bonds={(0, 1): 3})
        elif any(
            getattr(a, "valence_config", None) and not a.starting_orbitals and not a.embedded_state
            for a in deck.geometry
        ):
            from phatpsy.hybrids import build_atom_orbitals_from_valence_config
            elems_res = deck.resolve_elements()
            atoms_by_id = {a.id: a for a in deck.geometry if getattr(a, "id", None)}
            for a in deck.geometry:
                if (
                    getattr(a, "valence_config", None)
                    and not a.starting_orbitals
                    and not a.embedded_state
                    and not getattr(a, "virtual", False)
                    and not getattr(a, "equivalent_to", None)
                ):
                    sym = a.element.strip().capitalize()
                    a.starting_orbitals = build_atom_orbitals_from_valence_config(
                        elem=elems_res[sym],
                        atom=a,
                        atoms_by_id=atoms_by_id,
                    )

    return deck


def build_diatomic(
    element1: str,
    element2: Optional[str] = None,
    bond_length: float = 2.0744,
    basis: Union[str, Dict[str, str]] = "DZP",
    units: str = "bohr",
    use_symmetry: bool = True,
    spin_unrestricted: Optional[bool] = None,
    spins: Optional[Union[List[str], Tuple[str, str]]] = None,
    net_spin: Optional[int] = None,
    physical_net_spin: Optional[int] = None,
    spin_flip: Optional[bool] = None,
    hybridization: Optional[Union[str, Sequence[Optional[str]]]] = None,
    valence_configs: Optional[Union[Sequence[Optional[List[Any]]], Dict[Union[str, int], List[Any]]]] = None,
    charges: Optional[Union[Sequence[float], Dict[Union[str, int], float]]] = None,
    seed_hybrids: bool = False,
    title: Optional[str] = None,
    control: Optional[ControlConfig] = None,
    extra_namelist: Optional[Dict[str, Any]] = None,
) -> CalculationDeck:
    """
    Convenience builder for diatomic molecules with explicit spin assignment.

    In PHATPSY methodology, spin-flipping (QFLIP=T) is utilized for homonuclear
    diatomics (e.g. N2, H2) to generate an alternating-spin Perfect-Pairing
    Valence-Bond (PP-VB) state (['up', 'down'], net_spin=0).
    For heteronuclear diatomics (e.g. CO), atoms default to un-flipped configuration
    (['up', 'up'], net_spin=2) reproducing the physical closed-shell ground-state basin.
    For closed-shell restricted or Localized VB decks, pass ``spin_unrestricted=False``
    (or ``control=ControlConfig.localized_vb(...)``).

    Args:
        element1: Symbol of the first atom (e.g. 'N', 'C', 'Ag').
        element2: Symbol of second atom. Defaults to element1 (homodiatomic).
        bond_length: Interatomic distance (default: 2.0744 Bohr for N2).
        basis: Basis set ('DZ', 'SZ', 'THAKKAR').
        units: 'bohr' or 'angstrom'.
        use_symmetry: If True and homodiatomic, use reflection/inversion symmetry card.
        spin_unrestricted: Override ``control.spin_unrestricted`` (False for restricted / Localized VB).
        spins: Explicit 2-element spin list (e.g. ['up', 'down'] or ['up', 'up']).
        net_spin: Integer (n_up - n_down). Defaults to 0 for alternating spins, 2 for un-flipped.
        spin_flip: [DEPRECATED] Backward compatibility shim. Maps to spins=['up', 'down'] (True)
                   or spins=['up', 'up'] (False). Emits DeprecationWarning.
        title: Deck title.
        control: ControlConfig options.
        extra_namelist: Additional namelist options.

    Returns:
        CalculationDeck for the diatomic system with validated explicit spins.
    """
    import warnings

    sym1 = element1.strip().capitalize()
    sym2 = (element2 or element1).strip().capitalize()
    is_homo = (sym1 == sym2)

    eff_spin_unrestricted = (
        bool(spin_unrestricted)
        if spin_unrestricted is not None
        else (bool(control.spin_unrestricted) if control is not None else True)
    )
    if control is not None and spin_unrestricted is not None:
        control.spin_unrestricted = eff_spin_unrestricted

    # Deprecated spin_flip migration shim
    if spin_flip is not None:
        warnings.warn(
            "The 'spin_flip' parameter in build_diatomic is deprecated and will be removed in a future release. "
            "Use explicit 'spins' (e.g. spins=['up', 'down']) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if spins is None:
            spins = ["up", "down"] if spin_flip else ["up", "up"]

    if not eff_spin_unrestricted and spins is None:
        s1: Optional[str] = None
        s2: Optional[str] = None
        do_flip = False
        resolved_net_spin = 0 if net_spin is None else int(net_spin)
        geom_spins: Optional[List[str]] = None
    else:
        # Explicit default spin lists (Requirement 4 & 6)
        if spins is None:
            if is_homo:
                # Homonuclear PP-VB alternating pattern
                spins = ["up", "down"]
            else:
                # Heteronuclear diatomic gets no flip unless explicitly requested
                spins = ["up", "up"]

        if len(spins) != 2:
            raise ValueError(f"Diatomic spins must contain exactly 2 spin values, got {len(spins)}: {spins}")

        s1_raw = str(spins[0]).strip().lower() if spins[0] is not None else None
        s2_raw = str(spins[1]).strip().lower() if spins[1] is not None else None

        spin_map = {"up": "up", "alpha": "up", "+1": "up", "1": "up", "+": "up",
                    "down": "down", "beta": "down", "-1": "down", "-": "down"}
        s1 = spin_map.get(s1_raw)
        s2 = spin_map.get(s2_raw)

        if s1 is None or s2 is None:
            raise ValueError(
                f"Explicit spins must be 'up' or 'down', got {spins}. None anywhere in spin path is forbidden."
            )

        n_up = (1 if s1 == "up" else 0) + (1 if s2 == "up" else 0)
        n_down = (1 if s1 == "down" else 0) + (1 if s2 == "down" else 0)
        calc_net = n_up - n_down

        if net_spin is None:
            resolved_net_spin = calc_net
        else:
            if calc_net != net_spin:
                raise ValueError(
                    f"Net spin mismatch in build_diatomic: calculated n_up ({n_up}) - n_down ({n_down}) = {calc_net} "
                    f"from spins={spins}, but net_spin={net_spin} was requested."
                )
            resolved_net_spin = net_spin
        do_flip = (s1 != s2)
        geom_spins = [s1, s2]

    to_bohr = BOHR_PER_ANGSTROM if units.lower() in ("angstrom", "angstroms", "aa", "a") else 1.0
    r_bohr = bond_length * to_bohr

    if title is None:
        title = f"{sym1}{sym2} Diatomic (R={r_bohr:.3f} Bohr)"

    c1, c2 = 0.0, 0.0
    if charges is not None:
        if isinstance(charges, (list, tuple)):
            if len(charges) != 2:
                raise ValueError(f"Diatomic charges must contain 2 values, got {charges}")
            c1, c2 = float(charges[0]), float(charges[1])
        elif isinstance(charges, dict):
            c1 = float(charges.get(f"{sym1}1", charges.get(0, charges.get("0", charges.get(sym1, 0.0)))))
            c2 = float(charges.get(f"{sym2}2", charges.get(1, charges.get("1", charges.get(sym2, 0.0)))))

    if is_homo and use_symmetry and hybridization is None:
        # Homonuclear diatomic with symmetry along Z axis
        z_half = r_bohr / 2.0
        geometry = [
            AtomConfig(id=f"{sym1}1", element=sym1, xyz=[0.0, 0.0, z_half], spin=s1, charge=c1),
            AtomConfig(
                id=f"{sym1}2",
                element=sym1,
                xyz=[0.0, 0.0, 0.0],
                equivalent_to=f"{sym1}1",
                symmetry_op=-1,
                symmetry_axis=1,
                symmetry=SymmetrySpec(ixyz=1, isym=-1, qflip=do_flip),
                spin_flip=do_flip,
                spin=s2,
                charge=c2,
            ),
        ]
    else:
        # Heteronuclear or explicit coordinates
        geometry = [
            AtomConfig(id=f"{sym1}1", element=sym1, xyz=[0.0, 0.0, 0.0], spin=s1, charge=c1),
            AtomConfig(id=f"{sym2}2", element=sym2, xyz=[0.0, 0.0, r_bohr], spin=s2, charge=c2, spin_flip=do_flip if is_homo else False),
        ]

    return build_molecule(
        geometry=geometry,
        basis=basis,
        title=title,
        control=control,
        units="bohr",
        spin_unrestricted=eff_spin_unrestricted,
        spins=geom_spins,
        net_spin=resolved_net_spin,
        physical_net_spin=physical_net_spin,
        hybridization=hybridization,
        valence_configs=valence_configs,
        seed_hybrids=seed_hybrids,
        extra_namelist=extra_namelist,
    )


def _infer_bond_orders(
    atoms: List[AtomConfig],
    adj: Sequence[Sequence[int]],
) -> Dict[Tuple[int, int], int]:
    """
    Infers integer bond orders (1, 2, or 3) across edges in ``adj`` when explicit
    ``bonds`` are not provided, using main-group covalent valency satisfaction
    and any explicit hybridization or valence_config hints on ``atoms``.
    """
    n = len(atoms)
    orders: Dict[Tuple[int, int], int] = {}
    for i in range(n):
        for j in adj[i]:
            if i < j:
                orders[(i, j)] = 1

    # 1. Honor any explicit pi bonds already declared in atom.valence_config
    explicit_pi_on_edge: Dict[Tuple[int, int], int] = {}
    for i, a in enumerate(atoms):
        if a.valence_config:
            for j in adj[i]:
                nbr_id = atoms[j].id
                n_pi_ij = sum(
                    1 for e in a.valence_config
                    if e.orbital_type == "pi" and e.connect_to == nbr_id and e.occupation > 0
                )
                if n_pi_ij > 0:
                    edge = (min(i, j), max(i, j))
                    explicit_pi_on_edge[edge] = max(explicit_pi_on_edge.get(edge, 0), n_pi_ij)

    for edge, n_pi_ij in explicit_pi_on_edge.items():
        orders[edge] = max(orders.get(edge, 1), 1 + n_pi_ij)

    # 2. Compute remaining pi-bond capacity for each main-group atom
    rem_pi_cap: Dict[int, int] = {}
    for i, a in enumerate(atoms):
        sym = a.element.strip().capitalize()
        Z = ATOMIC_NUMBERS.get(sym, 0)
        n_orb = n_valence_orbitals(Z)
        occ_val = occupied_valency(Z, a.charge)
        cn = len(adj[i])
        if Z <= 2 or n_orb != 4 or cn == 0:
            rem_pi_cap[i] = 0
            continue
        if a.valence_config is not None and len(a.valence_config) >= n_orb:
            rem_pi_cap[i] = 0
            continue

        used_pi = sum(
            orders[(min(i, j), max(i, j))] - 1
            for j in adj[i]
            if (min(i, j), max(i, j)) in orders
        )
        hyb_hint = str(a.hybridization).strip().lower() if a.hybridization else None
        if hyb_hint == "sp3":
            max_pi = 0
        elif hyb_hint in ("sp2", "sp2_bent"):
            max_pi = 1 if occ_val > cn else 0
        elif hyb_hint == "sp":
            max_pi = 2 if occ_val >= cn + 2 else max(0, occ_val - cn)
        else:
            # Standard main-group covalent target valency: min(v, 8 - v)
            target_bonds = min(occ_val, 8 - occ_val)
            max_pi = max(0, min(target_bonds - cn, n_orb - cn, 2))
        rem_pi_cap[i] = max(0, max_pi - used_pi)

    # 3. Pair unsaturated neighbors (prioritizing terminal/low-degree unsaturated centers)
    candidate_edges = [
        (i, j) for (i, j) in sorted(orders.keys())
        if rem_pi_cap.get(i, 0) > 0 and rem_pi_cap.get(j, 0) > 0
    ]
    candidate_edges.sort(
        key=lambda e: (
            min(len(adj[e[0]]), len(adj[e[1]])),
            -(rem_pi_cap.get(e[0], 0) + rem_pi_cap.get(e[1], 0)),
        )
    )
    for i, j in candidate_edges:
        delta = min(rem_pi_cap[i], rem_pi_cap[j], 3 - orders[(i, j)])
        if delta > 0:
            orders[(i, j)] += delta
            rem_pi_cap[i] -= delta
            rem_pi_cap[j] -= delta

    return orders


def _infer_atom_hybridization_from_geometry(
    idx: int,
    atoms: List[AtomConfig],
    neighbours: List[Tuple[int, int]],
    Z: int,
    occ_val: int,
) -> Optional[str]:
    """
    Infers the geometry-driven hybridization label ('s', 'sp', 'sp2', 'sp3') for an atom
    when atom.hybridization is not explicitly set.
    """
    if atoms[idx].hybridization is not None:
        return str(atoms[idx].hybridization).strip().lower()
    if Z <= 2:
        return "s"
    n_orb = n_valence_orbitals(Z)
    if n_orb != 4:
        # Transition metals or heavier shells default to None unless explicitly labeled
        return None

    cn = len(neighbours)
    n_pi = sum(max(order - 1, 0) for _, order in neighbours)
    if n_pi >= 2:
        return "sp"
    if n_pi == 1:
        return "sp2"

    # Use local geometry angles when all bonds are single bonds
    xyz_i = np.asarray(atoms[idx].xyz, dtype=float)
    vecs = []
    for j, _ in neighbours:
        v = np.asarray(atoms[j].xyz, dtype=float) - xyz_i
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            vecs.append(v / norm)

    n_bond_e = sum(order for _, order in neighbours)
    leftover = max(occ_val - n_bond_e, 0)
    n_lp = leftover // 2

    if cn == 2 and len(vecs) == 2 and n_lp == 0:
        cos_ang = float(np.clip(np.dot(vecs[0], vecs[1]), -1.0, 1.0))
        ang_deg = float(np.degrees(np.arccos(cos_ang)))
        if ang_deg >= 165.0:
            return "sp"
    if cn == 3 and len(vecs) == 3 and n_lp == 0:
        # Check coplanarity (sum of 3 bond angles ~ 360 deg)
        angles = []
        for a_i in range(3):
            for b_i in range(a_i + 1, 3):
                c_ab = float(np.clip(np.dot(vecs[a_i], vecs[b_i]), -1.0, 1.0))
                angles.append(float(np.degrees(np.arccos(c_ab))))
        if sum(angles) >= 355.0:
            return "sp2"

    return "sp3"


def propose_valence_config(
    target: Union[CalculationDeck, List[Any], str, Path],
    bonds: Optional[Dict[Tuple[int, int], int]] = None,
    units: str = "bohr",
    tolerance: float = 1.25,
) -> Dict[str, List[ValenceOrbital]]:
    """
    Materializes the automated spin and hybridization assignment as an explicit
    mapping of {atom_id: List[ValenceOrbital]} for user review and editing.

    Rules (Section 8):
    - Automation proposes; the record disposes.
    - Precedence: an explicit valence_config on an atom wins over automation for the
      entries it specifies; automation fills only unspecified orbitals (default empty)
      and atoms with no config at all.
    - Automation never invents a dative bond (lone_pair with connect_to is never
      created unprompted).
    - Rehybridization is geometry-driven (planar BF3 -> sp2; pyramidal adduct -> sp3).
    """
    from phatpsy.spin import build_connectivity_graph, solve_alternating_spin

    if isinstance(target, CalculationDeck):
        atoms = [
            AtomConfig.from_dict(a.to_dict())
            for a in target.geometry
        ]
    else:
        atoms = [
            AtomConfig.from_dict(a.to_dict()) if isinstance(a, AtomConfig) else a
            for a in parse_geometry(target, units=units)
        ]

    if not atoms:
        return {}

    # Ensure unique atom IDs
    elem_counts: Dict[str, int] = {}
    existing_ids = {a.id for a in atoms if a.id}
    for a in atoms:
        sym = a.element.strip().capitalize()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        if not a.id:
            cand = f"{sym}{elem_counts[sym]}"
            while cand in existing_ids:
                elem_counts[sym] += 1
                cand = f"{sym}{elem_counts[sym]}"
            a.id = cand
            existing_ids.add(cand)

    n = len(atoms)
    adj = build_connectivity_graph(atoms, tolerance=tolerance)
    neighbours: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(n)}
    if bonds is not None:
        for (i, j), order in bonds.items():
            neighbours[i].append((j, int(order)))
            neighbours[j].append((i, int(order)))
            if j not in adj[i]:
                adj[i].append(j)
            if i not in adj[j]:
                adj[j].append(i)
    else:
        inferred_orders = _infer_bond_orders(atoms, adj)
        for i in range(n):
            for j in adj[i]:
                edge = (min(i, j), max(i, j))
                neighbours[i].append((j, inferred_orders.get(edge, 1)))

    # Determine locked spins from explicit valence_config or explicit atom.spin
    locked_spins: Dict[int, str] = {}
    for idx, a in enumerate(atoms):
        if a.valence_config is not None:
            net_s = valence_net_spin(a.valence_config)
            if net_s > 0:
                locked_spins[idx] = "up"
            elif net_s < 0:
                locked_spins[idx] = "down"
            elif a.spin in ("up", "down"):
                locked_spins[idx] = a.spin
        elif a.spin in ("up", "down"):
            locked_spins[idx] = a.spin

    solved_spins = solve_alternating_spin(
        adj,
        start_spin="up",
        locked_spins=locked_spins,
        require_bipartite=False,
    )
    for idx, a in enumerate(atoms):
        if a.spin not in ("up", "down"):
            a.spin = solved_spins[idx]
            a.spin_flip = (a.spin == "down")

    # Determine facing bond spins for any already-specified valence_config entries
    id_to_idx = {a.id: idx for idx, a in enumerate(atoms)}
    explicit_facing_spin: Dict[Tuple[int, int, str], List[str]] = {}
    for i, a in enumerate(atoms):
        if a.valence_config:
            for orb in a.valence_config:
                if orb.occupation == 1 and orb.connect_to in id_to_idx:
                    j = id_to_idx[orb.connect_to]
                    explicit_facing_spin.setdefault((i, j, orb.orbital_type), []).append(orb.spin)

    proposals: Dict[str, List[ValenceOrbital]] = {}

    # Process higher-coordination atoms before lower-coordination / divalent atoms so that
    # in odd rings (e.g. oxirane C1-C2-O1), 4-coordinate carbons assign uniform spins first
    # and divalent oxygen adapts with a mixed-spin configuration (zero ferromagnetic links).
    atom_order = sorted(range(n), key=lambda idx: (-len(neighbours[idx]), idx))
    computed_proposals: Dict[int, List[ValenceOrbital]] = {}

    for i in atom_order:
        a = atoms[i]
        sym = a.element.strip().capitalize()
        Z = ATOMIC_NUMBERS[sym]
        n_orb = n_valence_orbitals(Z)
        occ_val = occupied_valency(Z, a.charge)
        atom_spin = a.spin or "up"

        if n_orb == 0:
            computed_proposals[i] = []
            continue

        # If atom already has a valence_config, preserve its explicit entries and pad/complete if partial
        hyb = _infer_atom_hybridization_from_geometry(i, atoms, neighbours[i], Z, occ_val)
        if a.valence_config is not None:
            entries = [ValenceOrbital.from_dict(o.to_dict()) for o in a.valence_config]
            if len(entries) >= n_orb:
                computed_proposals[i] = entries
                continue
        else:
            entries = []

        rem_e = occ_val - sum(e.occupation for e in entries)

        # 1. Create bonding orbitals for each neighbor
        for j, order in neighbours[i]:
            if rem_e <= 0 or len(entries) >= n_orb:
                break
            nbr_id = atoms[j].id
            existing_sigma = sum(
                1 for e in entries if e.connect_to == nbr_id and e.orbital_type == "sigma"
            )
            existing_pi = sum(
                1 for e in entries if e.connect_to == nbr_id and e.orbital_type == "pi"
            )
            if existing_sigma == 0:
                # Check if neighbor j has an explicit or already-assigned facing orbital toward i
                nbr_facing = explicit_facing_spin.get((j, i, "sigma"), [])
                if nbr_facing:
                    b_spin = "down" if nbr_facing[0] == "up" else "up"
                else:
                    b_spin = atom_spin
                entries.append(
                    ValenceOrbital(
                        spin=b_spin,
                        orbital_type="sigma",
                        occupation=1,
                        connect_to=nbr_id,
                    )
                )
                explicit_facing_spin.setdefault((i, j, "sigma"), []).append(b_spin)
                rem_e -= 1

            # Additional pi bonds if order > 1
            for pi_idx in range(existing_pi, order - 1):
                if rem_e <= 0 or len(entries) >= n_orb:
                    break
                nbr_pi = explicit_facing_spin.get((j, i, "pi"), [])
                if pi_idx < len(nbr_pi):
                    p_spin = "down" if nbr_pi[pi_idx] == "up" else "up"
                else:
                    p_spin = atom_spin
                # Determine plane if neighbor or atom has a non-collinear second neighbor
                plane_ids: Optional[List[str]] = None
                ori = "in_plane"
                xyz_i_arr = np.asarray(atoms[i].xyz, dtype=float)
                u_ij = np.asarray(atoms[j].xyz, dtype=float) - xyz_i_arr
                norm_ij = float(np.linalg.norm(u_ij))
                cand_nbr_indices = [k for k, _ in neighbours[i] if k != j]
                if not cand_nbr_indices:
                    cand_nbr_indices = [k for k, _ in neighbours[j] if k != i]
                non_collinear_id: Optional[str] = None
                if norm_ij > 1e-8:
                    u_ij_unit = u_ij / norm_ij
                    for k_idx in cand_nbr_indices:
                        u_ik = np.asarray(atoms[k_idx].xyz, dtype=float) - xyz_i_arr
                        norm_ik = float(np.linalg.norm(u_ik))
                        if norm_ik > 1e-8 and float(np.linalg.norm(np.cross(u_ij_unit, u_ik / norm_ik))) > 1e-3:
                            non_collinear_id = atoms[k_idx].id
                            break
                if non_collinear_id and pi_idx == 0:
                    plane_ids = [nbr_id, non_collinear_id]
                    ori = "out_of_plane"
                entries.append(
                    ValenceOrbital(
                        spin=p_spin,
                        orbital_type="pi",
                        occupation=1,
                        connect_to=nbr_id,
                        plane=plane_ids,
                        orientation=ori,
                    )
                )
                explicit_facing_spin.setdefault((i, j, "pi"), []).append(p_spin)
                rem_e -= 1

        # 2. Allocate remaining electrons (lone pairs first, then unpaired radical electrons)
        ring_lp_plane: Optional[List[str]] = None
        if len(neighbours[i]) == 2 and rem_e >= 4 and hyb == "sp3":
            j1, j2 = neighbours[i][0][0], neighbours[i][1][0]
            if j2 in adj[j1]:
                ring_lp_plane = [atoms[j1].id, atoms[j2].id]

        lp_idx = 0
        while rem_e >= 2 and len(entries) < n_orb:
            if ring_lp_plane is not None and lp_idx < 2:
                entries.append(
                    ValenceOrbital(
                        spin="none",
                        orbital_type="lone_pair",
                        occupation=2,
                        plane=list(ring_lp_plane),
                        orientation="in_plane" if lp_idx == 0 else "out_of_plane",
                    )
                )
            else:
                entries.append(
                    ValenceOrbital(
                        spin="none",
                        orbital_type="lone_pair",
                        occupation=2,
                    )
                )
            lp_idx += 1
            rem_e -= 2

        while rem_e == 1 and len(entries) < n_orb:
            entries.append(
                ValenceOrbital(
                    spin=atom_spin,
                    orbital_type="pi" if hyb in ("sp", "sp2") else "sigma",
                    occupation=1,
                )
            )
            rem_e -= 1

        # 3. Fill any remaining empty valence orbitals with role matching hybridization
        n_pi_target = 2 if hyb == "sp" else (1 if hyb == "sp2" else 0)
        cur_pi = sum(1 for e in entries if e.orbital_type == "pi")
        while len(entries) < n_orb:
            if cur_pi < n_pi_target:
                plane_ids = None
                ori = "in_plane"
                nbr_labels = [atoms[j].id for j, _ in neighbours[i]]
                if len(nbr_labels) >= 3:
                    plane_ids = nbr_labels[:3]
                    ori = "out_of_plane"
                elif len(nbr_labels) == 2:
                    plane_ids = nbr_labels[:2]
                    ori = "out_of_plane"
                entries.append(
                    ValenceOrbital(
                        spin="none",
                        orbital_type="pi",
                        occupation=0,
                        plane=plane_ids,
                        orientation=ori,
                    )
                )
                cur_pi += 1
            else:
                entries.append(
                    ValenceOrbital(
                        spin="none",
                        orbital_type="sigma",
                        occupation=0,
                    )
                )

        computed_proposals[i] = entries

    for i, a in enumerate(atoms):
        proposals[a.id] = computed_proposals[i]

    return proposals


