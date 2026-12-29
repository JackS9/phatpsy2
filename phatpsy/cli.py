# phatpsy/cli.py
"""
Command line interface for the PHATPSY Python driver and format converter.
Allows executing calculations from YAML, JSON, or legacy .stdin files,
and converting between deck formats.
"""
import argparse
import sys
from pathlib import Path
from typing import Union, List, Optional
from phatpsy.driver import PhatpsyDriver
from phatpsy.io import save_results_to_json, parse_stdin_to_deck
from phatpsy.schema import CalculationDeck


def load_deck_from_arg(input_file: Union[str, Path], auto_spin: bool = False) -> CalculationDeck:
    in_path = Path(input_file)
    suffix = in_path.suffix.lower()

    from phatpsy.formats import detect_format
    fmt = detect_format(in_path)

    if fmt in ("xyz", "pdb", "gaussian", "poscar", "cif", "gro", "mol", "sdf", "gen", "car", "arc", "res", "cell", "extxyz", "lammps-data", "ase"):
        from phatpsy.builder import build_molecule
        deck = build_molecule(in_path, auto_spin_flip=auto_spin)
    elif fmt == "yaml":
        deck = CalculationDeck.from_yaml(in_path)
        if auto_spin:
            deck.assign_alternating_spin()
    elif fmt == "json":
        deck = CalculationDeck.from_json(in_path)
        if auto_spin:
            deck.assign_alternating_spin()
    elif fmt == "stdin" or suffix in (".stdin", ".dat", ".txt") or (not suffix and in_path.exists()):
        deck = parse_stdin_to_deck(in_path)
        if auto_spin:
            deck.assign_alternating_spin()
    else:
        deck = parse_stdin_to_deck(in_path)
        if auto_spin:
            deck.assign_alternating_spin()
    return deck


def handle_convert(args):
    in_path = Path(args.input_file)
    deck = load_deck_from_arg(in_path)

    out_path = Path(args.output) if args.output else None
    out_suffix = out_path.suffix.lower() if out_path else ".yaml"

    if out_suffix in (".yaml", ".yml"):
        text = deck.to_yaml(out_path)
    elif out_suffix == ".json":
        text = deck.to_json(out_path)
    elif out_suffix == ".stdin":
        text = deck.to_stdin_text()
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
    elif out_suffix == ".mol2":
        from phatpsy.formats import to_mol2
        text = to_mol2(deck)
        if out_path:
            out_path.write_text(text, encoding="utf-8")
    elif out_suffix == ".cml":
        from phatpsy.formats import to_cml
        text = to_cml(deck)
        if out_path:
            out_path.write_text(text, encoding="utf-8")
    elif out_suffix in (".cif", ".gro", ".mol", ".xyz", ".poscar", ".vasp"):
        from phatpsy.formats import to_ase, HAS_ASE
        if not HAS_ASE:
            raise ImportError(f"Exporting to {out_suffix} requires 'ase'. Please install via 'pip install ase'.")
        ase_atoms = deck.to_ase()
        import ase.io
        if out_path:
            ase.io.write(str(out_path), ase_atoms)
            text = f"Written {out_path}\n"
        else:
            import io
            buf = io.StringIO()
            fmt_name = out_suffix[1:]
            if fmt_name in ("poscar", "vasp"):
                fmt_name = "vasp"
            ase.io.write(buf, ase_atoms, format=fmt_name)
            text = buf.getvalue()
    else:
        text = deck.to_yaml(out_path)

    if not out_path:
        sys.stdout.write(text)
    else:
        sys.stderr.write(f"PHATPSY: Converted '{in_path}' -> '{out_path}'\n")
    return 0


def handle_elements(args):
    from phatpsy.basis import list_available_elements, get_element_basis

    if args.symbol:
        sym = args.symbol.strip().capitalize()
        try:
            ed = get_element_basis(sym, basis_name=args.basis)
        except KeyError as e:
            sys.stderr.write(f"Error: {e}\n")
            return 1
        print(f"Element: {ed.symbol} (Z={ed.atomic_number})")
        print(f"Basis Set: {ed.basis_name} - {ed.description}")
        print(f"Functions (NSTO): {ed.nsto} (MSTO={ed.msto})")
        print("  n   l       zeta")
        for f in ed.functions:
            print(f"{f.n:3d} {f.l:3d} {f.zeta:10.5f}")
        if ed.default_orbitals:
            print(f"Default Orbitals (NORB={len(ed.default_orbitals)}):")
            for i, orb in enumerate(ed.default_orbitals, 1):
                eig_str = f"{orb.eigval[0]:.4f}" if orb.eigval else "N/A"
                occ_str = f"up={orb.occno[0]:.2f}, down={orb.occno[1]:.2f}" if orb.occno else "N/A"
                print(f"  Orbital {i:2d}: EIGVAL={eig_str} au, OCCNO={occ_str}")
        return 0

    elems = list_available_elements()
    print(f"PHATPSY Element Library ({len(elems)} elements available):")
    print(f"{'Symbol':<6} {'Available Basis Sets'}")
    print("-" * 35)
    for sym, bases in elems.items():
        print(f"{sym:<6} {', '.join(bases)}")
    return 0


def handle_build(args):
    from phatpsy.builder import build_molecule
    from phatpsy.schema import ControlConfig
    spins_val = None
    if getattr(args, "spins", None):
        spins_val = [s.strip() for s in args.spins.split(",")] if "," in args.spins else args.spins.strip()
    net_spin_val = getattr(args, "net_spin", None)
    use_vb = bool(getattr(args, "localized_vb", False))
    ctrl = ControlConfig.localized_vb(basis=args.basis) if use_vb else None
    deck = build_molecule(
        args.xyz_file,
        basis=args.basis,
        title=args.title,
        control=ctrl,
        units=args.units,
        spin_unrestricted=not use_vb,
        spins=spins_val,
        net_spin=(0 if (use_vb and net_spin_val is None) else net_spin_val),
        auto_spin_flip=args.auto_spin if args.auto_spin else None,
    )
    out_path = Path(args.output) if args.output else None
    out_suffix = out_path.suffix.lower() if out_path else ".yaml"

    if out_suffix in (".yaml", ".yml"):
        text = deck.to_yaml(out_path)
    elif out_suffix == ".json":
        text = deck.to_json(out_path)
    elif out_suffix == ".stdin":
        text = deck.to_stdin_text()
        if out_path:
            out_path.write_text(text, encoding="utf-8")
    else:
        text = deck.to_yaml(out_path)

    if not out_path:
        sys.stdout.write(text)
    else:
        sys.stderr.write(f"PHATPSY: Built deck '{out_path}' from '{args.xyz_file}' (basis={args.basis})\n")
    return 0


def handle_view(args):
    from phatpsy.visualizer import visualize_deck
    deck = load_deck_from_arg(args.input_file, auto_spin=args.auto_spin)
    out_path = Path(args.output) if args.output else None
    auto_open = not args.no_browser
    edit_mode = getattr(args, "edit", False)
    visualize_deck(deck, output_path=out_path, auto_open=auto_open, edit_mode=edit_mode)
    if out_path:
        sys.stderr.write(f"PHATPSY: Wrote 3D HTML visualization to '{out_path}'\n")
    return 0


def handle_scan(args):
    from phatpsy.pes import scan_1d, scan_2d
    deck = load_deck_from_arg(args.input_file)

    def parse_range(range_str: str) -> List[float]:
        parts = [float(x.strip()) for x in range_str.split(":")]
        if len(parts) == 2:
            start, stop = parts
            step = 0.1 if stop >= start else -0.1
        elif len(parts) == 3:
            start, stop, step = parts
        else:
            raise ValueError(f"Invalid range format: '{range_str}'. Expected 'start:stop:step'.")
        n = int(round(abs(stop - start) / abs(step))) + 1
        return [round(start + i * step, 6) for i in range(n)]

    coord1 = None
    if args.bond:
        parts = [int(x.strip()) for x in args.bond.replace("-", ",").split(",")]
        coord1 = ("bond", parts[0], parts[1])
    elif args.angle:
        parts = [int(x.strip()) for x in args.angle.replace("-", ",").split(",")]
        coord1 = ("angle", parts[0], parts[1], parts[2])
    elif args.coord:
        coord1 = args.coord

    if not coord1:
        sys.stderr.write("Error: Must specify coordinate to scan via --bond, --angle, or --coord.\n")
        return 1

    values1 = parse_range(args.range)

    if args.coord2 or args.bond2:
        coord2 = None
        if args.bond2:
            parts = [int(x.strip()) for x in args.bond2.replace("-", ",").split(",")]
            coord2 = ("bond", parts[0], parts[1])
        else:
            coord2 = args.coord2
        if not args.range2:
            sys.stderr.write("Error: Must specify --range2 for 2D scan.\n")
            return 1
        values2 = parse_range(args.range2)
        res = scan_2d(deck, coord1, values1, coord2, values2, warm_restart=not args.no_warm_restart)
        print(f"2D PES Scan Complete: {res.coord1_name} x {res.coord2_name}")
        print(f"  Grid Size:    {len(values1)} x {len(values2)} = {len(values1)*len(values2)} points")
        print(f"  Minimum:      {res.min_values} -> Energy = {res.min_energy:16.8f} Hartree")
        if args.output:
            res.save_json(args.output)
            print(f"  Saved JSON:   {args.output}")
        if args.plot:
            res.plot(output_path=args.plot)
            print(f"  Saved Plot:   {args.plot}")
        return 0

    res = scan_1d(deck, coord1, values1, warm_restart=not args.no_warm_restart)
    print(f"1D PES Scan Complete: {res.coordinate_name}")
    print(f"  Points:       {len(values1)}")
    print(f"  Min Value:    {res.min_value:.4f} Bohr/Rad (Energy = {res.min_energy:16.8f} Hartree)")
    if abs(res.equilibrium_value - res.min_value) > 1e-4:
        print(f"  Equilibrium:  {res.equilibrium_value:.4f} Bohr/Rad (parabolic fit)")
    print(f"{'Value':<10} {'Energy (au)':<18} {'-V/T Ratio':<12} {'Converged'}")
    print("-" * 52)
    for v, e, vr, c in zip(res.values, res.energies, res.virial_ratios, res.converged):
        print(f"{v:<10.4f} {e:<18.8f} {vr:<12.5f} {c}")

    if args.output:
        res.save_json(args.output)
        print(f"Saved JSON to {args.output}")
    if args.plot:
        res.plot(output_path=args.plot)
        print(f"Saved plot to {args.plot}")
    return 0


def handle_opt(args):
    from phatpsy.optimize import optimize_geometry
    deck = load_deck_from_arg(args.input_file)

    opt = optimize_geometry(
        deck,
        max_steps=args.max_steps,
        grad_tol=args.grad_tol,
        energy_tol=args.energy_tol,
        warm_restart=not args.no_warm_restart,
    )

    print(f"Geometry Optimization {'Converged' if opt.converged else 'Incomplete'}:")
    print(f"  Steps:          {opt.num_steps}")
    print(f"  Initial Energy: {opt.initial_energy:18.8f} Hartree")
    print(f"  Final Energy:   {opt.final_energy:18.8f} Hartree")
    print(f"  Energy Delta:   {opt.energy_change:18.8f} Hartree")

    if args.trajectory:
        opt.save_json(args.trajectory)
        print(f"  Saved Trajectory: {args.trajectory}")
    if args.plot:
        opt.plot_convergence(output_path=args.plot)
        print(f"  Saved Plot:       {args.plot}")

    out_path = Path(args.output) if args.output else None
    if out_path:
        out_suffix = out_path.suffix.lower()
        if out_suffix in (".yaml", ".yml"):
            opt.optimized_deck.to_yaml(out_path)
        elif out_suffix == ".json":
            opt.optimized_deck.to_json(out_path)
        elif out_suffix == ".stdin":
            out_path.write_text(opt.optimized_deck.to_stdin_text(), encoding="utf-8")
        else:
            opt.optimized_deck.to_yaml(out_path)
        print(f"  Optimized Deck: {out_path}")
    elif not args.trajectory and not args.plot:
        sys.stdout.write(opt.optimized_deck.to_yaml())

    return 0


def handle_neb(args):
    from phatpsy.neb import neb_search

    initial_deck = load_deck_from_arg(args.initial)
    final_deck = load_deck_from_arg(args.final)

    res = neb_search(
        initial_deck=initial_deck,
        final_deck=final_deck,
        num_images=args.images,
        k_spring=args.spring,
        max_iterations=args.max_iter,
        force_tol=args.force_tol,
        climb=not args.no_climb,
        warm_restart=not args.no_warm_restart,
    )

    print(f"Nudged Elastic Band {'Converged' if res.converged else 'Incomplete'}:")
    print(f"  Iterations:       {res.num_iterations}")
    print(f"  Images:           {len(res.images)}")
    print(f"  Climbing Image:   {'Enabled' if res.climbing_image_enabled else 'Disabled'}")
    print(f"  Transition State: Image {res.transition_state_index}")
    print(f"  TS Energy:        {res.transition_state_energy:18.8f} Hartree")
    print(f"  Forward Barrier:  {res.barrier_forward:18.8f} Hartree ({res.barrier_forward_kcal:8.2f} kcal/mol)")
    print(f"  Reverse Barrier:  {res.barrier_reverse:18.8f} Hartree ({res.barrier_reverse_kcal:8.2f} kcal/mol)")
    print(f"  Reaction Energy:  {res.reaction_energy:18.8f} Hartree ({res.reaction_energy_kcal:8.2f} kcal/mol)")

    if args.output:
        res.save_json(args.output)
        print(f"  Saved JSON:       {args.output}")

    if args.xyz:
        res.save_xyz(args.xyz)
        print(f"  Saved XYZ Path:   {args.xyz}")

    if args.plot:
        res.plot_pathway(output_path=args.plot)
        print(f"  Saved Plot:       {args.plot}")

    if args.view:
        res.visualize(open_browser=True)

    return 0


def handle_md(args):
    from phatpsy.md import run_md

    deck = load_deck_from_arg(args.input)

    res = run_md(
        deck=deck,
        time_step_fs=args.dt,
        num_steps=args.steps,
        temperature_k=args.temp,
        ensemble=args.thermostat,
        tau_fs=args.tau,
        remove_com_drift=not args.no_com_removal,
        warm_restart=not args.no_warm_restart,
    )

    print(f"Born-Oppenheimer Molecular Dynamics ({res.ensemble.upper()}):")
    print(f"  Total Steps:      {res.num_steps} ({res.total_time_fs:.2f} fs)")
    print(f"  Time Step (dt):   {res.time_step_fs:.3f} fs")
    print(f"  Initial Energy:   {res.initial_energy:18.8f} Hartree ({res.initial_energy * 627.509474:.2f} kcal/mol)")
    print(f"  Final Energy:     {res.final_energy:18.8f} Hartree ({res.final_energy * 627.509474:.2f} kcal/mol)")
    print(f"  Energy Drift:     {res.energy_drift:18.8f} Hartree ({res.energy_drift * 627.509474:+.4f} kcal/mol)")
    print(f"  Average Temp:     {res.average_temperature:8.2f} K (± {res.temperature_std:.2f} K)")
    print(f"  Conserved E Std:  {res.conserved_energy_std:18.8f} Hartree ({res.conserved_energy_std * 627.509474:.4f} kcal/mol)")

    if args.output:
        res.save_json(args.output)
        print(f"  Saved JSON:       {args.output}")

    if args.xyz:
        res.save_xyz(args.xyz)
        print(f"  Saved Trajectory: {args.xyz}")

    if args.plot:
        res.plot_dynamics(output_path=args.plot)
        print(f"  Saved Plot:       {args.plot}")

    if args.view:
        res.visualize(open_browser=True)

    return 0


def handle_vibrations(args):
    in_path = Path(args.input)
    deck = load_deck_from_arg(in_path)

    from phatpsy.driver import PhatpsyDriver
    from phatpsy.vibrations import compute_vibrations

    driver = PhatpsyDriver(quiet=True)
    vib_res = compute_vibrations(
        deck=deck,
        driver=driver,
        step_size=args.step,
        method=args.method,
        project_tr=not args.no_project,
        temperature_k=args.temp,
        pressure_atm=args.pressure,
        quiet=True,
    )

    print(vib_res.summary())

    if args.output:
        vib_res.save_json(args.output)
        print(f"\n  Saved Vibrations JSON: {args.output}")

    if args.view:
        vib_res.visualize(open_browser=True)

    return 0


def handle_irc(args):
    in_path = Path(args.input)
    deck = load_deck_from_arg(in_path)

    from phatpsy.driver import PhatpsyDriver
    from phatpsy.irc import compute_irc

    driver = PhatpsyDriver(quiet=True)
    irc_res = compute_irc(
        deck=deck,
        driver=driver,
        step_size=args.step,
        max_steps=args.max_steps,
        direction=args.direction,
        grad_tol=args.grad_tol,
        finite_diff_step=args.diff_step,
        quiet=True,
    )

    print(irc_res.summary())

    if args.output:
        irc_res.save_json(args.output)
        print(f"\n  Saved IRC JSON:       {args.output}")

    if args.xyz:
        irc_res.save_xyz(args.xyz)
        print(f"  Saved IRC Trajectory: {args.xyz}")

    if args.plot:
        irc_res.plot_pathway(output_path=args.plot)
        print(f"  Saved Pathway Plot:   {args.plot}")

    if args.view:
        irc_res.visualize(open_browser=True)

    return 0


def handle_dimer(args):
    in_path = Path(args.input)

    is_neb_json = False
    if in_path.suffix.lower() == ".json":
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "transition_state_index" in data and "images" in data:
                is_neb_json = True
        except Exception:
            pass

    from phatpsy.driver import PhatpsyDriver
    from phatpsy.dimer import dimer_search, refine_neb_saddle

    driver = PhatpsyDriver(quiet=True)

    if is_neb_json:
        dimer_res = refine_neb_saddle(
            neb_result=in_path,
            driver=driver,
            dimer_dist=args.dimer_dist,
            max_cycles=args.max_cycles,
            force_tol=args.force_tol,
            rot_tol=args.rot_tol,
            quiet=True,
        )
    else:
        deck = load_deck_from_arg(in_path)
        dimer_res = dimer_search(
            deck=deck,
            driver=driver,
            dimer_dist=args.dimer_dist,
            max_cycles=args.max_cycles,
            force_tol=args.force_tol,
            rot_tol=args.rot_tol,
            quiet=True,
        )

    print(dimer_res.summary())

    if args.output:
        dimer_res.save_json(args.output)
        print(f"\n  Saved Dimer JSON:       {args.output}")

    if args.xyz:
        dimer_res.save_xyz(args.xyz)
        print(f"  Saved Trajectory XYZ:   {args.xyz}")

    if args.view:
        dimer_res.visualize(open_browser=True)

    return 0


def handle_eom(args):
    in_path = Path(args.input)
    deck = load_deck_from_arg(in_path)

    from phatpsy.driver import PhatpsyDriver
    from phatpsy.eom import compute_eom
    from phatpsy.visualizer import visualize_eom

    probe_wls = None
    if args.probe_wavelengths:
        probe_wls = [float(w.strip()) for w in args.probe_wavelengths.split(",") if w.strip()]

    driver = PhatpsyDriver(quiet=True)
    eom_res = compute_eom(
        deck=deck,
        driver=driver,
        grid_spacing=args.spacing,
        temperature_k=args.temp,
        dynamic_wavelengths=probe_wls,
    )

    print(eom_res.summary())

    if args.output:
        eom_res.save_json(args.output)
        print(f"\n  Saved EOM JSON:       {args.output}")

    if args.plot:
        eom_res.plot_uvvis(output_path=args.plot)
        print(f"  Saved UV-Vis Plot:    {args.plot}")

    if args.html:
        visualize_eom(eom_res, output_path=args.html, open_browser=args.view)
        print(f"  Saved EOM Visualizer: {args.html}")
    elif args.view:
        visualize_eom(eom_res, open_browser=True)

    return 0


def handle_library(args) -> int:
    """Handle ``phatpsy library {list,show,export,match,verify,prune}``."""
    import json as _json
    from phatpsy.api.storage import DEFAULT_OWNER_SUBJECT
    from phatpsy.schema import CalculationDeck
    from phatpsy.spectator_library import AdmissionConfig
    from phatpsy.spectator_library_match import MatchQuery, match_spectator_library
    from phatpsy.spectator_library_store import SpectatorLibrary
    from phatpsy.state import CalculationState

    lib = (
        SpectatorLibrary.local(args.library_dir)
        if args.library_dir
        else SpectatorLibrary.from_env()
    )
    owner = args.owner if args.owner else DEFAULT_OWNER_SUBJECT
    action = str(args.action)

    try:
        if action == "list":
            rows = lib.list_records(
                element=args.element,
                site_class=args.site_class,
                basis_name=args.basis,
                tier=args.tier,
                owner_subject=owner,
                include_bundled=True,
            )
            payload = [r.to_dict() for r in rows]
            if args.json:
                sys.stdout.write(_json.dumps(payload, indent=2) + "\n")
            else:
                if not rows:
                    sys.stdout.write("No spectator library entries found.\n")
                else:
                    for r in rows:
                        sys.stdout.write(
                            f"{r.entry_id:36s}  {r.element:2s}  {r.site_class:12s}  "
                            f"{r.basis_name:8s}  {r.tier:12s}  {r.storage_tier}\n"
                        )
            return 0

        if action == "show":
            if not args.target:
                sys.stderr.write("ERROR: 'phatpsy library show' requires an entry ID.\n")
                return 2
            rec = lib.get_record(args.target, owner_subject=owner, include_bundled=True)
            if rec is None:
                sys.stderr.write(f"ERROR: Entry '{args.target}' not found.\n")
                return 1
            entry, rep = lib.load_entry(
                args.target,
                owner_subject=(rec.owner_subject if rec.storage_tier != "bundled" else owner),
                include_bundled=True,
                raise_on_invalid=False,
            )
            out_obj = {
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
            }
            if args.json:
                sys.stdout.write(_json.dumps(out_obj, indent=2) + "\n")
            else:
                sys.stdout.write(
                    f"Entry:        {rec.entry_id}\n"
                    f"Content Hash: {rec.content_hash}\n"
                    f"Element/Site: {rec.element} / {rec.site_class}\n"
                    f"Basis:        {rec.basis_name} ({rec.basis_hash})\n"
                    f"Spin:         alpha={entry.alpha_spin:.6f}, beta={entry.beta_spin:.6f}, net={entry.net_spin:+.6f}\n"
                    f"Tier/Store:   {rec.tier} / {rec.storage_tier}\n"
                    f"Valid:        {rep.valid}\n"
                )
            return 0

        if action == "export":
            if not args.target or not args.atom or not args.site_class:
                sys.stderr.write(
                    "ERROR: 'phatpsy library export' requires <state_file>, --atom, and --site-class.\n"
                )
                return 2
            state = CalculationState.load(args.target)
            deck = None
            if args.deck:
                deck_p = str(args.deck)
                if deck_p.lower().endswith(".json"):
                    deck = CalculationDeck.from_json(deck_p)
                else:
                    deck = CalculationDeck.from_yaml(deck_p)
            adm_cfg = AdmissionConfig(allow_perturbed=bool(args.allow_perturbed))
            _, rec = state.export_spectator_state(
                args.atom,
                site_class=args.site_class,
                library=lib,
                output_path=args.output,
                deck=deck,
                owner_subject=owner,
                tags=tuple(args.tag or ()),
                entry_id=args.entry_id,
                basis_name=args.basis,
                crystal_structure=args.crystal_structure,
                facet=args.facet,
                admission_config=adm_cfg,
            )
            if args.json:
                sys.stdout.write(_json.dumps(rec.to_dict(), indent=2) + "\n")
            else:
                sys.stdout.write(
                    f"Exported {rec.entry_id} ({rec.content_hash}) tier={rec.tier} -> {rec.blob_uri}\n"
                )
            return 0

        if action == "match":
            if not args.element:
                sys.stderr.write("ERROR: 'phatpsy library match' requires --element.\n")
                return 2
            q = MatchQuery(
                element=args.element,
                site_class=args.site_class,
                crystal_structure=args.crystal_structure,
                facet=args.facet,
                r_nn_bohr=args.r_nn,
                basis_name=args.basis,
                role=args.role,
                match_policy=args.match_policy,
                basis_mismatch=args.basis_mismatch,
                owner_subject=owner,
                include_bundled=True,
            )
            hits = match_spectator_library(lib, q, top_k=10)
            if args.json:
                sys.stdout.write(_json.dumps([h.to_dict() for h in hits], indent=2) + "\n")
            else:
                if not hits:
                    sys.stdout.write("No matching entries found.\n")
                else:
                    for h in hits:
                        sys.stdout.write(
                            f"{h.record.entry_id:36s}  score={h.score:+.4f}  exact={h.exact}  "
                            f"proj={h.basis_projection_needed}  flip={h.spin_flip_needed}\n"
                        )
            return 0

        if action == "verify":
            report = lib.verify_all(owner_subject=owner, include_bundled=True)
            if args.json:
                sys.stdout.write(_json.dumps(report, indent=2) + "\n")
            else:
                sys.stdout.write(
                    f"Verified {report['total']} entries: valid={report['valid']}, "
                    f"invalid={report['invalid']}, stale={report['stale']}\n"
                )
            return 0 if report["ok"] else 1

        if action == "prune":
            pruned: List[str] = []
            if args.invalid:
                report = lib.verify_all(owner_subject=owner, include_bundled=False)
                for item in report["entries"]:
                    if not item["valid"] and item["storage_tier"] != "bundled":
                        if lib.delete(item["entry_id"], owner_subject=owner):
                            pruned.append(item["entry_id"])
            elif args.target:
                if lib.delete(args.target, owner_subject=owner):
                    pruned.append(args.target)
            else:
                sys.stderr.write("ERROR: 'phatpsy library prune' requires an entry ID or --invalid.\n")
                return 2
            if args.json:
                sys.stdout.write(_json.dumps({"pruned": pruned}, indent=2) + "\n")
            else:
                sys.stdout.write(f"Pruned {len(pruned)} entry(s): {', '.join(pruned) or 'none'}\n")
            return 0

        sys.stderr.write(f"ERROR: Unknown library action {action!r}.\n")
        return 2
    finally:
        lib.close()


def handle_chemisorption(args):
    in_path = Path(args.input)
    deck = load_deck_from_arg(in_path)

    from phatpsy.driver import PhatpsyDriver
    from phatpsy.chemisorption import (
        project_c4v_dband,
        evaluate_chemisorption_energy,
        scan_lateral_chemisorption_pes,
        compute_chemisorption_vibrational_shift,
        compute_surface_core_level_shifts,
    )

    driver = PhatpsyDriver(quiet=True)
    res_dict = {}

    print(f"\n=======================================================")
    print(f" PHATPSY 2.0: Transition-Metal Chemisorption (Phase 9)")
    print(f" System: {deck.title}")
    print(f"=======================================================")

    # 1. Adsorption energy
    ads_e = evaluate_chemisorption_energy(deck, driver=driver, site_name=args.site)
    res_dict["chemisorption_energy"] = ads_e.to_dict()
    print(f"\n[Chemisorption Adsorption Energy: Site '{args.site.upper()}']")
    print(f"  E_ads:               {ads_e.energy_ads_kcal_mol:8.2f} kcal/mol ({ads_e.energy_ads_ev:6.3f} eV, {ads_e.energy_ads_hartree:10.6f} Ha)")
    print(f"  Total (Slab + Ads):  {ads_e.energy_slab_ads:12.6f} Ha")
    print(f"  Clean Substrate:     {ads_e.energy_clean_slab:12.6f} Ha")
    print(f"  Isolated Adsorbate:  {ads_e.energy_gas_ads:12.6f} Ha")
    print(f"  Adsorbate Charge:    {ads_e.adsorbate_net_charge:+8.4f} e")

    # 2. C4v d-band manifold projection
    if args.c4v or args.all:
        target_atom = args.atom or "Ni1"
        c4v_proj = project_c4v_dband(deck, atom_id=target_atom, driver=driver)
        res_dict["c4v_dband_projection"] = c4v_proj.to_dict()
        print(f"\n[C4v Crystal Field d-Band Projection: Center '{target_atom}']")
        print(f"  a_1 (d_z^2, sigma-acceptor):       {c4v_proj.a1_population:6.4f} e")
        print(f"  e   (d_xz, d_yz, pi-donor):       {c4v_proj.e_population:6.4f} e (avg {c4v_proj.e_population/2:6.4f} e)")
        print(f"  b_1 (d_x^2-y^2, in-plane bond):   {c4v_proj.b1_population:6.4f} e")
        print(f"  b_2 (d_xy, in-plane diagonal):    {c4v_proj.b2_population:6.4f} e")
        print(f"  Total d-population:               {c4v_proj.total_d_population:6.4f} e")
        print(f"  Crystal field splitting (e_g-t_2g): {c4v_proj.crystal_field_splitting_ev:6.3f} eV")
        print(f"  Blyholder sigma-donation index:   {c4v_proj.sigma_donation_index:6.4f}")
        print(f"  Blyholder pi-backdonation index:  {c4v_proj.pi_backdonation_index:6.4f}")
        print(f"  Blyholder ratio (pi / sigma):     {c4v_proj.blyholder_ratio:6.4f}")

    # 3. Lateral PES Scan
    if args.sites or args.all:
        pes_res = scan_lateral_chemisorption_pes(deck, lattice_constant=args.lattice, driver=driver)
        res_dict["lateral_site_scan"] = pes_res.to_dict()
        print(f"\n[2D Lateral Site PES Preference (a = {args.lattice:.2f} Bohr)]")
        for s_k, s_v in pes_res.sites.items():
            print(f"  Site {s_k.upper():8s}: E_ads = {s_v['e_ads_kcal_mol']:7.2f} kcal/mol  Delta_E = {s_v['delta_e_kcal_mol']:6.2f} kcal/mol ({s_v['delta_e_ev']:5.2f} eV)")
        print(f"  Site preference: Top site preferred over bridge and hollow: {pes_res.is_top_preferred}")

    # 4. Vibrational red-shift
    if args.vib or args.all:
        vib_res = compute_chemisorption_vibrational_shift(deck, driver=driver)
        res_dict["vibrational_shift"] = vib_res.to_dict()
        print(f"\n[Adsorbate Vibrational Red-Shift]")
        print(f"  Gas-phase frequency:  {vib_res.nu_gas_cm:8.1f} cm^-1")
        print(f"  Chemisorbed frequency:{vib_res.nu_ads_cm:8.1f} cm^-1")
        print(f"  Vibrational red-shift:{vib_res.delta_nu_cm:8.1f} cm^-1 (red-shifted: {vib_res.is_red_shifted})")

    # 5. Surface core-level shifts
    if args.scls or args.all:
        scls_res = compute_surface_core_level_shifts(deck, driver=driver)
        res_dict["surface_core_level_shifts"] = scls_res.to_dict()
        print(f"\n[Surface Core-Level Shifts ({scls_res.method_label})]")
        print(f"  Metal surface core-level shift: {scls_res.metal_scls_ev:6.3f} eV")
        print(
            f"  Note: Koopmans -eps_1s values typically exceed relaxed XPS by "
            f"~{scls_res.expected_relaxation_offset_ev:.0f} eV."
        )
        if scls_res.adsorbate_n1s_be_ev is not None:
            print(f"  Adsorbate N 1s Koopmans BE:     {scls_res.adsorbate_n1s_be_ev:6.2f} eV")
        if scls_res.adsorbate_o1s_be_ev is not None:
            print(f"  Adsorbate O 1s Koopmans BE:     {scls_res.adsorbate_o1s_be_ev:6.2f} eV")

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res_dict, f, indent=2)
        print(f"\nSaved Chemisorption JSON output: {args.output}")

    if args.json_stdout:
        print(json.dumps(res_dict, indent=2))

    return 0


def handle_supercell(args):

    from phatpsy.supercell import PeriodicCell, build_slab, attach_adsorbate
    from phatpsy.spin import BOHR_PER_ANGSTROM

    repeat_str = args.repeat or ("2,2,2" if args.bulk else "2,2")
    rep_parts = [int(p) for p in repeat_str.lower().replace("x", " ").replace(",", " ").split() if p]
    if args.bulk:
        if len(rep_parts) == 1:
            repeat_3d = (rep_parts[0], rep_parts[0], rep_parts[0])
        elif len(rep_parts) == 3:
            repeat_3d = (rep_parts[0], rep_parts[1], rep_parts[2])
        else:
            repeat_3d = (2, 2, 2)
    else:
        if len(rep_parts) == 1:
            repeat_2d = (rep_parts[0], rep_parts[0])
        elif len(rep_parts) >= 2:
            repeat_2d = (rep_parts[0], rep_parts[1])
        else:
            repeat_2d = (2, 2)

    if args.bulk:
        cell = PeriodicCell.bulk(
            element=args.element,
            crystal_structure=args.crystal,
            a=args.lattice_constant,
        )
        cell = cell.build_supercell(repeat=repeat_3d, auto_spin=args.auto_spin)
    else:
        m_str = args.miller.replace(",", " ").replace("-", " -").strip()
        m_parts = [int(p) for p in m_str.split() if p]
        if len(m_parts) == 1 and len(m_str) == 3:
            m_parts = [int(c) for c in m_str]
        if len(m_parts) != 3:
            sys.stderr.write(f"Error: Invalid Miller index '{args.miller}'. Expected 3 integers (e.g. '1,0,0' or '111').\n")
            return 1
        miller = (m_parts[0], m_parts[1], m_parts[2])

        cell = build_slab(
            element=args.element,
            crystal_structure=args.crystal,
            a=args.lattice_constant,
            miller_index=miller,
            layers=args.layers,
            vacuum=args.vacuum,
            repeat=repeat_2d,
            fixed_layers=args.fixed_layers,
            add_virtual_perimeter=args.virtual_perimeter,
        )

    if args.adsorbate:
        cell = attach_adsorbate(
            cell,
            adsorbate=args.adsorbate,
            site_type=args.site,
            height=args.height,
            tilt_deg=args.tilt,
        )

    out_path = Path(args.output) if args.output else None
    out_suffix = out_path.suffix.lower() if out_path else None

    fmt = (args.format or (out_suffix[1:] if out_suffix else "yaml")).lower()

    if fmt == "poscar" or out_suffix == ".poscar":
        content = cell.to_poscar()
        if out_path:
            out_path.write_text(content, encoding="utf-8")
        else:
            sys.stdout.write(content)
    elif fmt == "cif" or out_suffix == ".cif":
        content = cell.to_cif()
        if out_path:
            out_path.write_text(content, encoding="utf-8")
        else:
            sys.stdout.write(content)
    elif fmt == "xyz" or out_suffix == ".xyz":
        content = cell.to_xyz()
        if out_path:
            out_path.write_text(content, encoding="utf-8")
        else:
            sys.stdout.write(content)
    else:
        deck = cell.to_deck(basis=args.basis)
        if fmt in ("stdin",) or out_suffix == ".stdin":
            content = deck.to_stdin_text()
            if out_path:
                out_path.write_text(content, encoding="utf-8")
            else:
                sys.stdout.write(content)
        elif fmt in ("json",) or out_suffix == ".json":
            content = deck.to_json(out_path)
            if not out_path:
                sys.stdout.write(content)
        else:
            content = deck.to_yaml(out_path)
            if not out_path:
                sys.stdout.write(content)

    if out_path:
        a_aa = cell.lattice.a / BOHR_PER_ANGSTROM
        b_aa = cell.lattice.b / BOHR_PER_ANGSTROM
        c_aa = cell.lattice.c / BOHR_PER_ANGSTROM
        sys.stderr.write(
            f"PHATPSY: Generated {len(cell.atoms)} atoms ({a_aa:.3f} x {b_aa:.3f} x {c_aa:.3f} A) -> '{out_path}'\n"
        )

    if args.view:
        from phatpsy.visualizer import visualize_deck
        deck = cell.to_deck(basis=args.basis)
        visualize_deck(deck, auto_open=not args.no_browser)

    return 0


def handle_cube(args):
    in_path = Path(args.input_file)
    deck = load_deck_from_arg(in_path)

    driver = PhatpsyDriver()
    res = driver.run_deck(deck)
    if res is None:
        sys.stderr.write("PHATPSY: Calculation failed or returned no results.\n")
        return 1

    from phatpsy.volumetric import compute_grid
    from phatpsy.visualizer import visualize_grid

    # Check property-colored density
    property_grid = None
    if args.esp and (args.density or not (args.mo or args.ao or args.vb_orbital or args.spin_density or args.deformation)):
        grid = compute_grid(res, grid_type="density", spacing=args.spacing, padding=args.padding)
        property_grid = compute_grid(res, grid_type="esp", spacing=args.spacing, padding=args.padding)
    elif args.vb_orbital:
        grid = compute_grid(res, grid_type="vb_orbital", vb_orbital_index=args.vb_orbital, spacing=args.spacing, padding=args.padding)
    elif args.ao:
        grid = compute_grid(res, grid_type="ao", ao_index=args.ao, spacing=args.spacing, padding=args.padding)
    elif args.mo:
        grid = compute_grid(res, grid_type="mo", mo_index=args.mo, spacing=args.spacing, padding=args.padding)
    elif args.spin_density:
        grid = compute_grid(res, grid_type="spin_density", spacing=args.spacing, padding=args.padding)
    elif args.deformation:
        grid = compute_grid(res, grid_type="deformation", spacing=args.spacing, padding=args.padding)
    elif args.esp:
        grid = compute_grid(res, grid_type="esp", spacing=args.spacing, padding=args.padding)
    else:
        grid = compute_grid(res, grid_type="density", spacing=args.spacing, padding=args.padding)

    out_path = Path(args.output) if args.output else None
    if out_path and out_path.suffix.lower() == ".html":
        visualize_grid(grid, isovalue=args.isovalue, property_grid=property_grid, output_path=out_path, auto_open=not args.no_browser)
        sys.stderr.write(f"PHATPSY: Interactive 3D visualization saved to '{out_path}'\n")
    elif out_path:
        grid.to_cube(out_path)
        sys.stderr.write(f"PHATPSY: Gaussian Cube exported to '{out_path}'\n")
        sys.stderr.write(f"  Field:       {grid.title}\n")
        sys.stderr.write(f"  Dimensions:  {grid.dimensions[0]} x {grid.dimensions[1]} x {grid.dimensions[2]}\n")
        sys.stderr.write(f"  Integral:    {grid.integrate():12.6f}\n")
    else:
        tag = "esp_density" if property_grid else ("vb" + str(args.vb_orbital) if args.vb_orbital else ("mo" + str(args.mo) if args.mo else ("ao" + str(args.ao) if args.ao else ("spin" if args.spin_density else ("deformation" if args.deformation else ("esp" if args.esp else "density"))))))
        cube_file = in_path.with_suffix(f".{tag}.cube")
        grid.to_cube(cube_file)
        sys.stderr.write(f"PHATPSY: Gaussian Cube exported to '{cube_file}'\n")
        sys.stderr.write(f"  Field:       {grid.title}\n")
        sys.stderr.write(f"  Dimensions:  {grid.dimensions[0]} x {grid.dimensions[1]} x {grid.dimensions[2]}\n")
        sys.stderr.write(f"  Integral:    {grid.integrate():12.6f}\n")

    if args.view:
        visualize_grid(grid, isovalue=args.isovalue, property_grid=property_grid, auto_open=not args.no_browser)

    return 0


def handle_assemble(args):
    from phatpsy.assembler import HybridAssembler

    asm = HybridAssembler(root=args.root, hybridization=args.hybridization)
    if not args.interactive and args.cap:
        asm.cap_all(args.cap)

    out_path = Path(args.output) if args.output else None

    if args.interactive or (out_path and out_path.suffix.lower() == ".html"):
        html_out = out_path if out_path else Path("phatpsy_assemble.html")
        asm.visualize(output_path=html_out, auto_open=(not args.no_browser))
        sys.stderr.write(f"PHATPSY: Interactive molecular assembler saved to '{html_out}'\n")
        return 0

    deck = asm.to_localized_vb_deck() if getattr(args, "localized_vb", False) else asm.to_deck()
    if out_path:
        out_suffix = out_path.suffix.lower()
        if out_suffix == ".json":
            deck.to_json(out_path)
        else:
            deck.to_yaml(out_path)
        sys.stderr.write(f"PHATPSY: Assembled deck saved to '{out_path}'\n")
    else:
        sys.stdout.write(deck.to_yaml())

    return 0


def handle_vb(args):
    from phatpsy.builder import build_molecule
    from phatpsy.formats import detect_format
    from phatpsy.schema import ControlConfig
    from phatpsy.vb_driver import run_localized_vb

    in_path = Path(args.input_file)
    fmt = detect_format(in_path)
    if fmt in ("xyz", "pdb", "gaussian", "poscar", "cif", "gro", "mol", "sdf", "gen", "car", "arc", "res", "cell", "extxyz", "lammps-data", "ase"):
        ctrl = ControlConfig.localized_vb(basis=args.basis or "DZP")
        deck = build_molecule(
            in_path,
            basis=ctrl.default_basis,
            control=ctrl,
            spin_unrestricted=False,
            spins=None,
            net_spin=0,
        )
    else:
        deck = load_deck_from_arg(in_path)

    if deck.control.method not in ("localized_vb", "masked_vb"):
        deck.control.method = args.method or "localized_vb"
    elif args.method:
        deck.control.method = args.method
    deck.control.spin_unrestricted = False

    if args.basis:
        deck.control.default_basis = args.basis
        deck.basis = args.basis
        for a in deck.geometry:
            a.basis = args.basis
        if hasattr(deck, "elements"):
            deck.elements.clear()
    if args.wavefunction:
        deck.control.vb_wavefunction = args.wavefunction
    if args.domain:
        deck.control.domain_mode = args.domain
    if args.core_embedding:
        deck.control.core_embedding = args.core_embedding
    if args.environment_embedding:
        deck.control.environment_embedding = args.environment_embedding
    if getattr(args, "frozen_spectators", False):
        deck.control.spectator_update = "frozen"
    elif getattr(args, "spectator_update", None):
        deck.control.spectator_update = args.spectator_update
    if getattr(args, "super_cycle_basis_mismatch", None):
        deck.control.super_cycle_basis_mismatch = args.super_cycle_basis_mismatch
    if getattr(args, "max_super_cycles", None) is not None:
        deck.control.max_super_cycles = int(args.max_super_cycles)
    if getattr(args, "super_cycle_etol", None) is not None:
        deck.control.super_cycle_etol = float(args.super_cycle_etol)
    if getattr(args, "super_cycle_dtol", None) is not None:
        deck.control.super_cycle_dtol = float(args.super_cycle_dtol)
    if getattr(args, "super_cycle_damping", None) is not None:
        deck.control.super_cycle_damping = float(args.super_cycle_damping)
    if getattr(args, "no_super_cycle_diis", False):
        deck.control.super_cycle_diis = False
    if getattr(args, "allow_large_auto_cas", False):
        deck.control.allow_large_auto_cas = True
    if getattr(args, "max_auto_cas_determinants", None) is not None:
        deck.control.max_auto_cas_determinants = int(args.max_auto_cas_determinants)
    if getattr(args, "mask_hops", None) is not None:
        deck.control.mask_hops = int(args.mask_hops)
    if getattr(args, "mc_pdft_functional", None):
        deck.control.mc_pdft_functional = args.mc_pdft_functional
    if getattr(args, "mc_pdft_grid_level", None) is not None:
        deck.control.mc_pdft_grid_level = int(args.mc_pdft_grid_level)
    if getattr(args, "mc_pdft_grid_prune", None):
        deck.control.mc_pdft_grid_prune = args.mc_pdft_grid_prune
    if getattr(args, "mc_pdft_radii_adjust", None):
        deck.control.mc_pdft_radii_adjust = args.mc_pdft_radii_adjust
    if getattr(args, "mc_pdft_slab_mode", None):
        deck.control.mc_pdft_slab_mode = args.mc_pdft_slab_mode
    if getattr(args, "mc_pdft_optimize_orbitals", False):
        deck.control.mc_pdft_optimize_orbitals = True
    if getattr(args, "mc_pdft_opt_max_iter", None) is not None:
        deck.control.mc_pdft_opt_max_iter = int(args.mc_pdft_opt_max_iter)
    if getattr(args, "mc_pdft_trust_radius", None) is not None:
        deck.control.mc_pdft_trust_radius = float(args.mc_pdft_trust_radius)
    if getattr(args, "mc_pdft_max_ref_rise_ha", None) is not None:
        deck.control.mc_pdft_max_ref_rise_ha = float(args.mc_pdft_max_ref_rise_ha)
    if getattr(args, "mc_pdft_max_orb_rotation_rad", None) is not None:
        deck.control.mc_pdft_max_orb_rotation_rad = float(args.mc_pdft_max_orb_rotation_rad)
    if getattr(args, "mc_pdft_min_ci_overlap", None) is not None:
        deck.control.mc_pdft_min_ci_overlap = float(args.mc_pdft_min_ci_overlap)
    if getattr(args, "no_mc_pdft_cache_ao_grid", False):
        deck.control.mc_pdft_cache_ao_grid = False
    if getattr(args, "no_mc_pdft_skip_trial_grid_on_guard", False):
        deck.control.mc_pdft_skip_trial_grid_on_guard = False
    if getattr(args, "fci_n_threads", None) is not None:
        deck.control.fci_n_threads = int(args.fci_n_threads)
    if getattr(args, "eri_storage", None) is not None:
        deck.control.eri_storage = str(args.eri_storage)
    if getattr(args, "eri_memory_limit_mb", None) is not None:
        deck.control.eri_memory_limit_mb = float(args.eri_memory_limit_mb)
    if getattr(args, "scratch_dir", None) is not None:
        deck.control.scratch_dir = str(args.scratch_dir)
    if getattr(args, "pt2_method", None):
        deck.control.pt2_method = args.pt2_method
    if getattr(args, "pt2_domain_tier", None):
        deck.control.pt2_domain_tier = args.pt2_domain_tier
    if getattr(args, "pt2_domain_mode", None):
        deck.control.pt2_domain_mode = args.pt2_domain_mode
    if getattr(args, "pt2_integral_mode", None):
        deck.control.pt2_integral_mode = args.pt2_integral_mode
    if getattr(args, "pt2_level_shift", None) is not None:
        deck.control.pt2_level_shift = float(args.pt2_level_shift)
    if getattr(args, "pt2_orbital_feedback", False):
        deck.control.pt2_orbital_feedback = True
    if getattr(args, "pt2_opt_max_iter", None) is not None:
        deck.control.pt2_opt_max_iter = int(args.pt2_opt_max_iter)
    if getattr(args, "pt2_trust_radius", None) is not None:
        deck.control.pt2_trust_radius = float(args.pt2_trust_radius)
    if getattr(args, "pt2_denom_min", None) is not None:
        deck.control.pt2_denom_min = float(args.pt2_denom_min)
    if getattr(args, "pt2_max_ref_rise_ha", None) is not None:
        deck.control.pt2_max_ref_rise_ha = float(args.pt2_max_ref_rise_ha)
    if getattr(args, "pt2_max_orb_rotation_rad", None) is not None:
        deck.control.pt2_max_orb_rotation_rad = float(args.pt2_max_orb_rotation_rad)
    if getattr(args, "pt2_large_cas_fast_koopmans", False):
        deck.control.pt2_large_cas_fast_koopmans = True

    state = run_localized_vb(deck, quiet=True, compare_regimes=args.compare_regimes)
    res = state
    n_act = sum(1 for a in deck.geometry if getattr(a, "is_active", True) and not a.virtual)
    n_spec = sum(1 for a in deck.geometry if not getattr(a, "is_active", True) and not a.virtual)

    if not args.json_stdout:
        print(f"Localized VB ({res.get('method')}, wf={res.get('vb_wavefunction')}, domain={res.get('domain_mode')}):")
        print(f"  Atoms:            {n_act} active, {n_spec} frozen spectators")
        print(f"  Core Embedding:   {res.get('core_embedding')}  |  Env: {res.get('environment_embedding')}")
        vas = res.get("vb_active_space")
        if vas:
            print(
                f"  Active Space:     CAS({vas['n_electrons']}e,{vas['n_orbitals']}o) "
                f"({vas['n_determinants']:,} determinants, source={vas['source']})"
            )
        print(f"  Total Energy:     {res['total_energy']:18.8f} Hartree")
        print(f"  Separated Atoms:  {res.get('separated_atoms_energy', 0.0):18.8f} Hartree")
        print(f"  Binding Energy:   {res.get('binding_energy_ev', 0.0):18.6f} eV")
        print(f"  Virial (-V/T):    {res.get('virial_ratio', 0.0):18.6f}")
        fc_vr = res.get("full_cluster_virial_ratio")
        if fc_vr is not None and abs(float(fc_vr) - float(res.get("virial_ratio", 0.0))) > 1.0e-6:
            print(f"  Full-Cluster -V/T:{float(fc_vr):18.6f}")
        print(f"  Dipole Moment:    {res.get('dipole_moment_debye', 0.0):18.6f} Debye")
        oac = res.get("own_atom_character") or {}
        if oac:
            print("  Own-Atom Locality:")
            for aid, vals in oac.items():
                vals_str = ", ".join(f"{v:.4f}" for v in vals)
                print(f"    {aid:<6s}: [{vals_str}]")
        ed = res.get("embedding_diagnostics") or {}
        if "lmin_S_eff_exact" in ed:
            print(f"  Pseudometric lmin(S_eff): exact={ed['lmin_S_eff_exact']:+.5f}, naive={ed.get('lmin_S_eff_naive', 0.0):+.5f}")
        bd = res.get("blyholder_decomposition")
        if bd:
            print(f"  Blyholder CT:     dE_sigma={bd['delta_e_sigma_ev']:+.4f} eV, dE_pi={bd['delta_e_pi_ev']:+.4f} eV, pi_share={100.0*bd['pi_share']:.1f}%")
        rc = res.get("regime_comparison")
        if rc:
            print("  Regime Comparison (Hartree):")
            for r_name, r_e in rc.items():
                print(f"    {r_name:<16s}: {r_e:18.8f}")
        tw = res.get("tail_weights")
        if tw:
            print(
                f"  1-Hop Tail Weights: val_mean={tw['mean_tail_weight_valence']:.4f} "
                f"(max={tw['max_tail_weight_valence']:.4f}), "
                f"act_mean={tw['mean_tail_weight_active']:.4f} "
                f"(max={tw['max_tail_weight_active']:.4f})"
            )
            if tw.get("conjugated_pi_delocalization_warning"):
                print(f"  [WARNING] {tw.get('warning_message')}")
        mp = res.get("mc_pdft")
        if mp:
            if "energy_ha" in mp:
                print(f"  MC-PDFT ({mp['functional']}):  {mp['energy_ha']:18.8f} Hartree  (E_ot={mp['e_ot_ha']:+.8f}, N_e={mp['n_elec_integrated']:.6f}, grid={mp['n_grid_points']} pts)")
                oo_mp = mp.get("orbital_optimization")
                if oo_mp:
                    print(
                        f"  OO-MC-PDFT ({oo_mp['stop_reason']}, {oo_mp['n_iter']} it): "
                        f"dE_OO={oo_mp['delta_e_oo_mha']:+.4f} mHa, "
                        f"dE_VB={oo_mp['delta_e_vb_relax_mha']:+.4f} mHa, "
                        f"||g||_inf={oo_mp['grad_final_norm_inf']:.3e}, "
                        f"max_rot={oo_mp['drift_metrics']['max_orb_rotation_rad']:.4f} rad"
                    )
            else:
                for sm_k, sm_v in mp.items():
                    print(f"  MC-PDFT ({sm_v['functional']}, {sm_k}): {sm_v['energy_ha']:18.8f} Hartree  (E_ot={sm_v['e_ot_ha']:+.8f})")
        pt2_res = res.get("pair_domain_pt2")
        if pt2_res:
            print(
                f"  Pair-Domain PT2 ({pt2_res['domain_tier']}, {pt2_res['domain_mode']}): "
                f"{pt2_res['e_tot_ha']:18.8f} Hartree  "
                f"(dE_PT2={pt2_res['e_pt2_corr_mha']:+.4f} mHa, "
                f"singles={pt2_res['e_singles_ha']*1e3:+.4f}, doubles={pt2_res['e_doubles_ha']*1e3:+.4f} mHa)"
            )
        eda = res.get("energy_decomposition")
        if eda:
            sr = eda.get("sum_rule", {})
            print(
                f"  Energy Decomposition ({eda.get('method')}): "
                f"E_tot={sr.get('total_ha', 0.0):18.8f} Ha  "
                f"(sum_rule_res={sr.get('residual_ha', 0.0):.2e} Ha, passed={sr.get('passed')})"
            )

    cube_prefix = getattr(args, "mc_pdft_cube_prefix", None)
    wf = getattr(state, "_mc_pdft_wf", None)
    if cube_prefix and wf is not None and deck.control.mc_pdft_functional:
        from phatpsy.mc_pdft import compute_mc_pdft_spatial_grids
        from phatpsy.schema import ATOMIC_NUMBERS
        atoms_meta = [
            {
                "element": a.element,
                "z": float(ATOMIC_NUMBERS.get(a.element, 1)),
                "charge": float(ATOMIC_NUMBERS.get(a.element, 1)),
                "xyz": [float(c) for c in a.xyz],
            }
            for a in deck.geometry
            if getattr(a, "is_active", True) and not a.virtual
        ]
        grids = compute_mc_pdft_spatial_grids(
            wf["basis"],
            atoms_meta,
            wf["Ci"],
            wf["Ca"],
            wf["dm1_act"],
            wf["dm2_act"],
            functional=deck.control.mc_pdft_functional,
            rho_floor=deck.control.mc_pdft_rho_floor,
            n_prim=wf["n_prim"],
        )
        r_path = f"{cube_prefix}_ontop_ratio.cube"
        e_path = f"{cube_prefix}_ontop_energy_density.cube"
        grids["ontop_ratio"].to_cube(r_path)
        grids["ontop_energy_density"].to_cube(e_path)
        if not args.json_stdout:
            print(f"Saved MC-PDFT spatial cubes: '{r_path}', '{e_path}'")

    if args.output:
        save_results_to_json(state, args.output)
        if not args.json_stdout:
            print(f"Saved JSON results to '{args.output}'")

    if args.json_stdout:
        import tempfile
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as tf:
            save_results_to_json(state, tf.name)
            tf.seek(0)
            sys.stdout.write(tf.read())

    if args.cube:
        from phatpsy.volumetric import compute_grid
        grid = compute_grid(state, grid_type="density")
        grid.to_cube(args.cube)
        if not args.json_stdout:
            print(f"Saved density Gaussian Cube to '{args.cube}'")

    if args.view:
        from phatpsy.visualizer import visualize_vb_orbitals
        visualize_vb_orbitals(state, auto_open=not args.no_browser)

    return 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    # Handle 'serve' command (REST API server via uvicorn)
    if argv and argv[0] == "serve":
        parser = argparse.ArgumentParser(
            prog="phatpsy serve",
            description="Launch the PHATPSY 2.0 REST API server (FastAPI + uvicorn).",
        )
        parser.add_argument(
            "--host",
            default=None,
            help="Bind host (default: PHATPSY_HOST, or 0.0.0.0 when PORT is set, else 127.0.0.1)",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=None,
            help="Bind port (default: PHATPSY_PORT / PORT / 8000)",
        )
        parser.add_argument(
            "--data-dir",
            default=None,
            help="Directory for jobs.db and result files (default: PHATPSY_DATA_DIR or ~/.phatpsy)",
        )
        args = parser.parse_args(argv[1:])
        from phatpsy.api.app import run_server

        return run_server(host=args.host, port=args.port, data_dir=args.data_dir)

    # Handle 'worker' command (headless single-job executor for Cloud Run Jobs / subprocesses)
    if argv and argv[0] == "worker":
        parser = argparse.ArgumentParser(
            prog="phatpsy worker",
            description="Execute a single persisted PHATPSY 2.0 job by ID (Cloud Run Job / local worker).",
        )
        parser.add_argument(
            "--job-id",
            default=None,
            help="Job ID to execute (default: PHATPSY_JOB_ID environment variable)",
        )
        parser.add_argument(
            "--data-dir",
            default=None,
            help="Directory for jobs.db and local artifacts (default: PHATPSY_DATA_DIR or ~/.phatpsy)",
        )
        args = parser.parse_args(argv[1:])
        from phatpsy.api.worker import run_worker_from_env

        return run_worker_from_env(job_id=args.job_id, data_dir=args.data_dir)

    # Handle 'vb' / 'localized-vb' / 'masked-vb' command
    if argv and argv[0] in ("vb", "localized-vb", "masked-vb"):
        parser = argparse.ArgumentParser(
            prog="phatpsy vb",
            description="Run exact-integral Localized VB / MaskedVB with optional active-site frozen-environment embedding."
        )
        parser.add_argument("input_file", help="Input deck (.yaml, .json) or geometry file (.xyz)")
        parser.add_argument("-b", "--basis", default=None, help="Override STO basis set (e.g. ADF-TZP, DZP, DZ, SZ)")
        parser.add_argument("--method", choices=["localized_vb", "masked_vb"], default=None, help="Localized VB engine variant")
        parser.add_argument("--wavefunction", choices=["cas", "covalent", "pp", "hl"], default=None, help="Active-space VB wavefunction model")
        parser.add_argument("--domain", choices=["strict_1c", "bond_local", "bond_local_h", "blyholder", "blyholder_r0", "blyholder_r1", "blyholder_r2", "delocalized", "custom"], default=None, help="Per-orbital AO domain restriction policy")
        parser.add_argument("--core-embedding", choices=["all_electron", "exact_backprojected", "unprojected_eri", "eri_free_2c"], default=None, help="Noble-gas core embedding treatment")
        parser.add_argument("--environment-embedding", choices=["exact_joint_pk", "model_potential", "none"], default=None, help="Frozen spectator environment embedding treatment")
        parser.add_argument("--spectator-update", choices=["auto", "super_cycle", "frozen"], default=None, help="Spectator equivalence update policy ('auto', 'super_cycle', or 'frozen' explicit opt-out)")
        parser.add_argument("--frozen-spectators", action="store_true", help="Explicit frozen opt-out holding all spectators fixed (alias for --spectator-update frozen)")
        parser.add_argument("--super-cycle-basis-mismatch", choices=["error", "project"], default=None, help="Policy when a super-cycle spectator basis differs from its parent ('error' default, or opt-in 'project' SVD S-projection)")
        parser.add_argument("--max-super-cycles", type=int, default=None, help="Maximum outer spectator-equivalence super-cycle iterations (default: 20)")
        parser.add_argument("--super-cycle-etol", type=float, default=None, help="Outer super-cycle energy tolerance in Hartree (default: 1e-6)")
        parser.add_argument("--super-cycle-dtol", type=float, default=None, help="Outer super-cycle pre-mixed 1-RDM residual tolerance (default: 1e-5)")
        parser.add_argument("--super-cycle-damping", type=float, default=None, help="Outer super-cycle linear mixing weight alpha in (0, 1] (default: 0.5)")
        parser.add_argument("--no-super-cycle-diis", action="store_true", help="Disable SVD-regularized DIIS acceleration in the outer super-cycle")
        parser.add_argument("--allow-large-auto-cas", action="store_true", help="Explicitly allow auto-generated CAS active spaces exceeding the determinant-count guardrail when vb_orbital_specs is omitted")
        parser.add_argument("--max-auto-cas-determinants", type=int, default=None, help="Determinant-count ceiling for auto-generated CAS active spaces when vb_orbital_specs is omitted (default 1000000)")
        parser.add_argument("--mc-pdft", dest="mc_pdft_functional", choices=["tpbe", "ftpbe"], default=None, help="Enable post-VB MC-PDFT evaluation (tpbe or ftpbe)")
        parser.add_argument("--mc-pdft-grid-level", type=int, choices=[1, 2, 3, 4, 5], default=None, help="MC-PDFT Becke-Lebedev molecular grid level (1..5, default 3)")
        parser.add_argument("--mc-pdft-grid-prune", choices=["nwchem_prune", "none"], default=None, help="MC-PDFT angular grid pruning policy")
        parser.add_argument("--mc-pdft-radii-adjust", choices=["treutler", "becke", "none"], default=None, help="MC-PDFT Becke atomic radii adjustment")
        parser.add_argument("--mc-pdft-slab-mode", choices=["s1", "s2"], default=None, help="Embedded-slab MC-PDFT mode (s1 or s2; omit to report both)")
        parser.add_argument("--mask-hops", type=int, choices=[0, 1], default=None, help="Orbital domain mask expansion hops (0=strict, 1=1-hop bonded neighbors; default 1 for OO-MC-PDFT, 0 elsewhere; incompatible with --pt2-orbital-feedback)")
        parser.add_argument("--mc-pdft-cube-prefix", default=None, help="Export MC-PDFT R(r) and rho*eps_ot(r) Gaussian Cube (.cube) files with this prefix")
        parser.add_argument("--mc-pdft-optimize-orbitals", action="store_true", help="Enable opt-in OO-MC-PDFT iterative masked orbital relaxation")
        parser.add_argument("--mc-pdft-opt-max-iter", type=int, default=None, help="Max macro-iterations for OO-MC-PDFT orbital optimization (default 60)")
        parser.add_argument("--mc-pdft-trust-radius", type=float, default=None, help="Initial Riemannian trust-region radius (rad; default 0.10)")
        parser.add_argument("--mc-pdft-max-ref-rise", dest="mc_pdft_max_ref_rise_ha", type=float, default=None, help="Anti-collapse max CAS reference energy rise guard (Ha; default 0.25)")
        parser.add_argument("--mc-pdft-max-orb-rotation", dest="mc_pdft_max_orb_rotation_rad", type=float, default=None, help="Interpretability max orbital rotation guard (rad; default 0.50)")
        parser.add_argument("--mc-pdft-min-ci-overlap", type=float, default=None, help="Root-flip guard minimum active CI overlap for OO-MC-PDFT (default 0.70)")
        parser.add_argument("--no-mc-pdft-cache-ao-grid", dest="no_mc_pdft_cache_ao_grid", action="store_true", help="Disable fixed-geometry AO/gradient quadrature caching during OO-MC-PDFT (cached by default)")
        parser.add_argument("--no-mc-pdft-skip-trial-grid-on-guard", dest="no_mc_pdft_skip_trial_grid_on_guard", action="store_true", help="Evaluate trial on-top grid even when CAS ref-rise or root-flip guard triggers (skipped by default)")
        parser.add_argument("--fci-n-threads", dest="fci_n_threads", type=int, default=None, help="Opt-in OpenMP thread count for the symmetric Fortran FCI kernel (default 1, deterministic serial)")
        parser.add_argument("--eri-storage", dest="eri_storage", choices=["memory", "memmap", "auto"], default=None, help="Two-electron ERI storage policy ('auto', 'memory', or 'memmap'; default 'auto')")
        parser.add_argument("--eri-memory-limit-mb", dest="eri_memory_limit_mb", type=float, default=None, help="Memory budget ceiling in MiB before eri_storage='auto' switches to out-of-core memmap (default 2048.0)")
        parser.add_argument("--scratch-dir", dest="scratch_dir", default=None, help="Optional scratch directory for out-of-core ERI/grid memmap files (cleaned up on completion)")
        parser.add_argument("--pt2", dest="pt2_method", choices=["pair_domain_pt2", "nevpt2"], default=None, help="Enable post-VB pair-domain PT2 (mutually exclusive with --mc-pdft per C1)")
        parser.add_argument("--pt2-domain-tier", choices=["tier_0", "tier_1", "tier_2", "tier_full"], default=None, help="PT2 chemical PAO virtual domain tier (default tier_1)")
        parser.add_argument("--pt2-domain-mode", choices=["fixed_path", "tapered"], default=None, help="PT2 smooth-PES mode (fixed_path or tapered)")
        parser.add_argument("--pt2-integral-mode", choices=["exact", "two_center_only"], default=None, help="PT2 integral mode (exact or two_center_only diagnostic)")
        parser.add_argument("--pt2-level-shift", type=float, default=None, help="Explicit Dyall denominator level shift (Ha; default 0.0)")
        parser.add_argument("--pt2-orbital-feedback", action="store_true", help="Enable Stage 3c Level (iii) iterative masked orbital feedback (OO-PT2)")
        parser.add_argument("--pt2-opt-max-iter", type=int, default=None, help="Max macro-iterations for OO-PT2 orbital feedback (default 25)")
        parser.add_argument("--pt2-trust-radius", type=float, default=None, help="Initial Riemannian trust-region radius (rad; default 0.10)")
        parser.add_argument("--pt2-denom-min", type=float, default=None, help="Explicit Dyall denominator floor guard (Ha; default 0.05)")
        parser.add_argument("--pt2-max-ref-rise", dest="pt2_max_ref_rise_ha", type=float, default=None, help="Anti-collapse max CAS reference energy rise guard (Ha; default 0.05)")
        parser.add_argument("--pt2-max-orb-rotation", dest="pt2_max_orb_rotation_rad", type=float, default=None, help="Interpretability max orbital rotation guard (rad; default 0.50)")
        parser.add_argument("--pt2-fast-koopmans", dest="pt2_large_cas_fast_koopmans", action="store_true", help="Explicit opt-in fast Koopmans approximation for large CAS")
        parser.add_argument("--compare-regimes", action="store_true", help="Evaluate strict_1c -> bond_local -> delocalized or Blyholder regimes")
        parser.add_argument("-o", "--output", default=None, help="Output JSON results path")
        parser.add_argument("--json-stdout", action="store_true", help="Write structured JSON summary to standard output")
        parser.add_argument("--cube", default=None, help="Export total electron density to Gaussian Cube (.cube)")
        parser.add_argument("--view", action="store_true", help="Launch 3D WebGL viewer for localized VB orbitals")
        parser.add_argument("-n", "--no-browser", action="store_true", help="Do not open browser automatically when viewing")
        args = parser.parse_args(argv[1:])
        return handle_vb(args)

    # Handle 'assemble' command
    if argv and argv[0] in ("assemble", "assembler", "build-hybrid"):
        parser = argparse.ArgumentParser(
            prog="phatpsy assemble",
            description="Stepwise Valence-Bond Molecular Assembler: build structures from hybridized atoms."
        )
        parser.add_argument("-r", "--root", default="C", help="Root atom element (default: C)")
        parser.add_argument("--hybridization", default="sp3", help="Root hybridization ('sp3', 'sp2', 'sp', 'sp3_bent', 'delta', etc., default: sp3)")
        parser.add_argument("-c", "--cap", default="H", help="Terminal capping element (default: H)")
        parser.add_argument("--localized-vb", action="store_true", help="Export closed-shell Localized VB deck via to_localized_vb_deck()")
        parser.add_argument("-o", "--output", default=None, help="Output calculation deck (.yaml, .json) or HTML visualization (.html)")
        parser.add_argument("--interactive", "--view", action="store_true", help="Launch interactive 3D WebGL click-to-build assembler in browser")
        parser.add_argument("-n", "--no-browser", action="store_true", help="Do not open browser automatically")
        args = parser.parse_args(argv[1:])
        return handle_assemble(args)

    # Handle 'cube' command
    if argv and argv[0] in ("cube", "grid", "volumetric"):
        parser = argparse.ArgumentParser(
            prog="phatpsy cube",
            description="Evaluate 3D volumetric fields (orbitals, densities, ESP) and export Gaussian Cube files or interactive 3D visualizations."
        )
        parser.add_argument("input_file", help="Input calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("--mo", type=int, default=None, help="Molecular orbital index (1-based) to evaluate")
        parser.add_argument("--ao", type=int, default=None, help="Atomic orbital index (1-based) to evaluate")
        parser.add_argument("--vb-orbital", type=int, default=None, help="Localized VB orbital index (1-based) to evaluate")
        parser.add_argument("--density", action="store_true", help="Evaluate total electron density rho(r)")
        parser.add_argument("--spin-density", action="store_true", help="Evaluate spin density Delta rho_s(r)")
        parser.add_argument("--deformation", action="store_true", help="Evaluate deformation/binding density Delta rho(r)")
        parser.add_argument("--esp", action="store_true", help="Evaluate Molecular Electrostatic Potential (ESP/MEP)")
        parser.add_argument("--isovalue", type=float, default=None, help="Isosurface contour value (default: auto)")
        parser.add_argument("--spacing", type=float, default=0.2, help="Grid voxel spacing in Bohr (default: 0.2)")
        parser.add_argument("--padding", type=float, default=3.0, help="Grid spatial padding around molecule in Bohr (default: 3.0)")
        parser.add_argument("-o", "--output", default=None, help="Output path for Gaussian Cube file (.cube) or HTML viewer (.html)")
        parser.add_argument("--view", action="store_true", help="Open interactive 3D WebGL visualization in browser")
        parser.add_argument("-n", "--no-browser", action="store_true", help="Do not open web browser automatically")
        args = parser.parse_args(argv[1:])
        return handle_cube(args)


    # Handle 'supercell' or 'slab' command
    if argv and argv[0] in ("supercell", "slab"):
        parser = argparse.ArgumentParser(
            prog="phatpsy supercell",
            description="Generate 3D bulk supercells or oriented surface slabs with optional adsorbates."
        )
        parser.add_argument("-e", "--element", default="Ni", help="Chemical element (e.g. Ni, Cu, Ag, Pt, Fe, default: Ni)")
        parser.add_argument("-c", "--crystal", default=None, help="Crystal structure ('fcc', 'bcc', 'diamond')")
        parser.add_argument("-a", "--lattice-constant", type=float, default=None, help="Lattice constant in Angstroms")
        parser.add_argument("--bulk", action="store_true", help="Generate 3D bulk supercell instead of surface slab")
        parser.add_argument("-m", "--miller", default="1,0,0", help="Miller index for surface slab (e.g. '1,0,0', '1,1,1', '1,1,0')")
        parser.add_argument("-l", "--layers", type=int, default=3, help="Number of atomic layers in slab (default: 3)")
        parser.add_argument("-v", "--vacuum", type=float, default=15.0, help="Vacuum spacing above slab in Angstroms (default: 15.0)")
        parser.add_argument("-r", "--repeat", default=None, help="Supercell replication (e.g. '2,2' or '2x2' or '2,2,2')")
        parser.add_argument("-f", "--fixed-layers", type=int, default=1, help="Number of bottom layers frozen with QFIXED=T (default: 1)")
        parser.add_argument("--virtual-perimeter", action="store_true", help="Add ghost/virtual coordination atoms around lateral boundary")
        parser.add_argument("-s", "--auto-spin", action="store_true", help="Assign alternating-spin states (up/down)")
        parser.add_argument("--adsorbate", default=None, help="Adsorbate molecule formula ('CO', 'NO', 'H2') or geometry file")
        parser.add_argument("--site", choices=["top", "bridge", "hollow"], default="top", help="Adsorption site type (default: top)")
        parser.add_argument("--height", type=float, default=2.0, help="Adsorbate vertical clearance above surface in Angstroms (default: 2.0)")
        parser.add_argument("--tilt", type=float, default=0.0, help="Adsorbate tilt angle in degrees (default: 0.0)")
        parser.add_argument("-b", "--basis", default="DZP", help="Basis set name for calculation deck export (default: DZP)")
        parser.add_argument("--format", choices=["yaml", "stdin", "json", "poscar", "cif", "xyz"], default=None, help="Explicit output format")
        parser.add_argument("-o", "--output", default=None, help="Output file path (.yaml, .json, .stdin, .poscar, .cif, .xyz)")
        parser.add_argument("--view", action="store_true", help="Open interactive 3D WebGL visualization")
        parser.add_argument("-n", "--no-browser", action="store_true", help="Do not open web browser automatically when viewing")
        args = parser.parse_args(argv[1:])
        return handle_supercell(args)

    # Handle 'view' command
    if argv and argv[0] == "view":
        parser = argparse.ArgumentParser(
            prog="phatpsy view",
            description="Interactive 3D WebGL visualization of molecules and calculation decks."
        )
        parser.add_argument("input_file", help="Input file path (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-o", "--output", default=None, help="Output HTML file path")
        parser.add_argument("-s", "--auto-spin", action="store_true", help="Assign alternating-spin states before viewing")
        parser.add_argument("-e", "--edit", action="store_true", help="Open visualizer in interactive parameter editor mode")
        parser.add_argument("-n", "--no-browser", action="store_true", help="Do not open web browser automatically")
        args = parser.parse_args(argv[1:])
        return handle_view(args)

    # Handle 'elements' command
    if argv and argv[0] == "elements":
        parser = argparse.ArgumentParser(
            prog="phatpsy elements",
            description="Inspect available elements and STO basis sets in the built-in library."
        )
        parser.add_argument("symbol", nargs="?", default=None, help="Element symbol to inspect (e.g. C, Si, Au)")
        parser.add_argument("-b", "--basis", default=None, help="Specific basis name (e.g. SZ, DZ, THAKKAR)")
        args = parser.parse_args(argv[1:])
        return handle_elements(args)

    # Handle 'build' command
    if argv and argv[0] == "build":
        parser = argparse.ArgumentParser(
            prog="phatpsy build",
            description="Build a calculation deck from an XYZ molecular geometry file."
        )
        parser.add_argument("xyz_file", help="Input XYZ file path")
        parser.add_argument("-b", "--basis", default="DZP", help="Basis set name ('DZP', 'DZ', 'SZ', 'THAKKAR', default: DZP)")
        parser.add_argument("-u", "--units", default="angstrom", help="Coordinate units ('angstrom' or 'bohr', default: angstrom)")
        parser.add_argument("-t", "--title", default=None, help="Calculation title")
        parser.add_argument("--spins", default=None, help="Explicit per-atom spins (e.g. 'up,down' or 'up')")
        parser.add_argument("--net-spin", type=int, default=None, help="Net spin (n_up - n_down, default: 0)")
        parser.add_argument("--localized-vb", action="store_true", help="Generate a closed-shell Localized VB CalculationDeck")
        parser.add_argument("-s", "--auto-spin", action="store_true", help="[DEPRECATED] Automatically assign alternating spin states")
        parser.add_argument("-o", "--output", default=None, help="Output calculation deck file (.yaml, .json, .stdin)")
        args = parser.parse_args(argv[1:])
        return handle_build(args)

    # Handle 'convert' command
    if argv and argv[0] == "convert":
        parser = argparse.ArgumentParser(
            prog="phatpsy convert",
            description="Convert between legacy .stdin, YAML, and JSON calculation decks."
        )
        parser.add_argument("input_file", help="Input file path (.stdin, .yaml, .json)")
        parser.add_argument("-o", "--output", default=None, help="Output file path (.yaml, .json, or .stdin)")
        args = parser.parse_args(argv[1:])
        return handle_convert(args)

    # Handle 'scan' or 'pes' command
    if argv and argv[0] in ("scan", "pes"):
        parser = argparse.ArgumentParser(
            prog="phatpsy scan",
            description="Perform automated 1D or 2D Potential Energy Surface (PES) coordinate scans."
        )
        parser.add_argument("input_file", help="Input calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-b", "--bond", default=None, help="Bond indices to scan (e.g. '0,1' or '0-1')")
        parser.add_argument("-a", "--angle", default=None, help="Angle indices to scan (e.g. '0,1,2')")
        parser.add_argument("-c", "--coord", default=None, help="Custom coordinate specifier")
        parser.add_argument("-r", "--range", required=True, help="Coordinate range (e.g. '1.8:2.5:0.05')")
        parser.add_argument("--bond2", default=None, help="Second bond for 2D scan")
        parser.add_argument("--coord2", default=None, help="Second coordinate for 2D scan")
        parser.add_argument("--range2", default=None, help="Second coordinate range for 2D scan")
        parser.add_argument("-o", "--output", default=None, help="Output path for PES JSON data")
        parser.add_argument("-p", "--plot", default=None, help="Output path for PES plot image (.png, .pdf)")
        parser.add_argument("--no-warm-restart", action="store_true", help="Disable warm-restarting between scan points")
        args = parser.parse_args(argv[1:])
        return handle_scan(args)

    # Handle 'opt' or 'optimize' command
    if argv and argv[0] in ("opt", "optimize"):
        parser = argparse.ArgumentParser(
            prog="phatpsy opt",
            description="Ground-state molecular structure relaxation and geometry optimization (BFGS)."
        )
        parser.add_argument("input_file", help="Input calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-o", "--output", default=None, help="Output path for optimized deck (.yaml, .json, .stdin)")
        parser.add_argument("-t", "--trajectory", default=None, help="Output path for optimization trajectory JSON")
        parser.add_argument("-p", "--plot", default=None, help="Output path for convergence plot (.png, .pdf)")
        parser.add_argument("--max-steps", type=int, default=30, help="Maximum optimization steps (default: 30)")
        parser.add_argument("--grad-tol", type=float, default=1e-3, help="Gradient tolerance in Hartree/Bohr (default: 1e-3)")
        parser.add_argument("--energy-tol", type=float, default=1e-5, help="Energy tolerance in Hartree (default: 1e-5)")
        parser.add_argument("--no-warm-restart", action="store_true", help="Disable warm-restarting between optimization steps")
        args = parser.parse_args(argv[1:])
        return handle_opt(args)

    # Handle 'neb', 'ci-neb', or 'path' command
    if argv and argv[0] in ("neb", "ci-neb", "path"):
        parser = argparse.ArgumentParser(
            prog="phatpsy neb",
            description="Transition state searching and reaction pathway optimization using (Climbing-Image) Nudged Elastic Band."
        )
        parser.add_argument("initial", help="Reactant calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("final", help="Product calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-n", "--images", type=int, default=7, help="Number of pathway images including endpoints (default: 7)")
        parser.add_argument("-k", "--spring", type=float, default=0.1, help="Spring constant in Hartree/Bohr^2 (default: 0.1)")
        parser.add_argument("--max-iter", type=int, default=40, help="Maximum NEB optimization iterations (default: 40)")
        parser.add_argument("--force-tol", type=float, default=0.003, help="Force convergence tolerance in Hartree/Bohr (default: 0.003)")
        parser.add_argument("--no-climb", action="store_true", help="Disable climbing image (use standard NEB instead of CI-NEB)")
        parser.add_argument("--no-warm-restart", action="store_true", help="Disable warm-restarting between image SCF calculations")
        parser.add_argument("-o", "--output", default=None, help="Output path for pathway JSON data")
        parser.add_argument("--xyz", default=None, help="Output path for multi-frame XYZ trajectory")
        parser.add_argument("-p", "--plot", default=None, help="Output path for reaction profile plot (.png, .pdf)")
        parser.add_argument("--view", action="store_true", help="Launch interactive 3D WebGL reaction pathway viewer in browser")
        args = parser.parse_args(argv[1:])
        return handle_neb(args)

    # Handle 'md', 'bomd', or 'dynamics' command
    if argv and argv[0] in ("md", "bomd", "dynamics"):
        parser = argparse.ArgumentParser(
            prog="phatpsy md",
            description="Born-Oppenheimer Molecular Dynamics (BOMD) simulation on the PHATPSY potential energy surface."
        )
        parser.add_argument("input", help="Input calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-n", "--steps", type=int, default=50, help="Number of MD integration steps (default: 50)")
        parser.add_argument("--dt", type=float, default=0.5, help="Integration time step in femtoseconds (default: 0.5 fs)")
        parser.add_argument("-T", "--temp", type=float, default=300.0, help="Initial or target temperature in Kelvin (default: 300.0 K)")
        parser.add_argument("--thermostat", default="nve", choices=["nve", "berendsen", "rescale", "andersen"], help="Ensemble / thermostat type (default: nve)")
        parser.add_argument("--tau", type=float, default=50.0, help="Berendsen thermostat coupling time constant in fs (default: 50.0 fs)")
        parser.add_argument("--no-com-removal", action="store_true", help="Disable center-of-mass linear velocity drift removal")
        parser.add_argument("--no-warm-restart", action="store_true", help="Disable warm-restarting between successive time-step SCF calculations")
        parser.add_argument("-o", "--output", default=None, help="Output path for trajectory JSON data")
        parser.add_argument("--xyz", default=None, help="Output path for multi-frame XYZ trajectory")
        parser.add_argument("-p", "--plot", default=None, help="Output path for energy and temperature dynamics plot image")
        parser.add_argument("--view", action="store_true", help="Launch interactive 3D WebGL trajectory playback player in browser")
        args = parser.parse_args(argv[1:])
        return handle_md(args)

    # Handle 'freq', 'vib', or 'vibrations' command
    if argv and argv[0] in ("freq", "vib", "vibrations"):
        parser = argparse.ArgumentParser(
            prog="phatpsy freq",
            description="Harmonic vibrational frequency analysis, normal modes, and RRHO ideal-gas thermochemistry."
        )
        parser.add_argument("input", help="Input calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-s", "--step", type=float, default=0.005, help="Cartesian displacement step in Bohr (default: 0.005)")
        parser.add_argument("-m", "--method", default="central", choices=["central", "forward"], help="Finite difference stencil (default: central)")
        parser.add_argument("-T", "--temp", type=float, default=298.15, help="Thermochemistry temperature in Kelvin (default: 298.15 K)")
        parser.add_argument("-P", "--pressure", type=float, default=1.0, help="Thermochemistry pressure in atmospheres (default: 1.0 atm)")
        parser.add_argument("--no-project", action="store_true", help="Disable translational/rotational Eckart projection")
        parser.add_argument("-o", "--output", default=None, help="Output path for vibration results JSON data")
        parser.add_argument("--view", action="store_true", help="Launch interactive 3D WebGL normal mode visualizer in browser")
        args = parser.parse_args(argv[1:])
        return handle_vibrations(args)

    # Handle 'irc' command
    if argv and argv[0] == "irc":
        parser = argparse.ArgumentParser(
            prog="phatpsy irc",
            description="Intrinsic Reaction Coordinate (IRC) pathway tracing along mass-weighted steepest descent."
        )
        parser.add_argument("input", help="Input calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-s", "--step", type=float, default=0.1, help="Arc length integration step size in amu^(1/2)*Bohr (default: 0.1)")
        parser.add_argument("-n", "--max-steps", type=int, default=40, help="Maximum steps per branch (default: 40)")
        parser.add_argument("--direction", default="both", choices=["both", "forward", "reverse"], help="Integration direction (default: both)")
        parser.add_argument("--grad-tol", type=float, default=1e-3, help="Cartesian gradient norm convergence threshold (default: 1e-3)")
        parser.add_argument("--diff-step", type=float, default=0.005, help="Displacement step for numerical gradient (default: 0.005)")
        parser.add_argument("-o", "--output", default=None, help="Output path for IRC JSON dataset")
        parser.add_argument("--xyz", default=None, help="Output path for multi-frame XYZ trajectory")
        parser.add_argument("-p", "--plot", default=None, help="Output path for reaction coordinate profile plot image")
        parser.add_argument("--view", action="store_true", help="Launch interactive 3D WebGL IRC visualizer in browser")
        args = parser.parse_args(argv[1:])
        return handle_irc(args)

    # Handle 'dimer' command
    if argv and argv[0] == "dimer":
        parser = argparse.ArgumentParser(
            prog="phatpsy dimer",
            description="Dimer transition-state refinement (Heyden/Bell gradient-only algorithm)."
        )
        parser.add_argument("input", help="Input calculation deck (.yaml, .json, .stdin, .xyz) or NEB result JSON (.json)")
        parser.add_argument("-d", "--dimer-dist", type=float, default=0.005, help="Dimer separation Delta R in Bohr (default: 0.005)")
        parser.add_argument("-n", "--max-cycles", type=int, default=40, help="Maximum dimer translation cycles (default: 40)")
        parser.add_argument("--force-tol", type=float, default=1e-3, help="Effective force norm convergence threshold in Hartree/Bohr (default: 1e-3)")
        parser.add_argument("--rot-tol", type=float, default=1e-3, help="Rotational torque convergence threshold (default: 1e-3)")
        parser.add_argument("-o", "--output", default=None, help="Output path for Dimer JSON dataset")
        parser.add_argument("--xyz", default=None, help="Output path for multi-frame XYZ trajectory")
        parser.add_argument("--view", action="store_true", help="Launch interactive 3D WebGL Dimer visualizer in browser")
        args = parser.parse_args(argv[1:])
        return handle_dimer(args)

    # Handle 'eom' command
    if argv and argv[0] in ("eom", "properties"):
        parser = argparse.ArgumentParser(
            prog="phatpsy eom",
            description="Electronic, Optical, and Magnetic (EOM) properties: Dipole moments, UV-Vis spectra, SOS polarizabilities, and magnetic susceptibilities."
        )
        parser.add_argument("input", help="Input calculation deck (.yaml, .json, .stdin, .xyz)")
        parser.add_argument("-s", "--spacing", type=float, default=0.25, help="Grid spacing for multipole numerical integration in Bohr (default: 0.25)")
        parser.add_argument("-T", "--temp", type=float, default=298.15, help="Temperature in Kelvin for Curie susceptibility (default: 298.15 K)")
        parser.add_argument("--probe-wavelengths", default="589.3,632.8", help="Probe wavelengths in nm for dynamic polarizability (comma-separated, default: '589.3,632.8')")
        parser.add_argument("-o", "--output", default=None, help="Output path for EOM JSON results")
        parser.add_argument("-p", "--plot", default=None, help="Output path for UV-Vis spectrum plot image (.png, .pdf)")
        parser.add_argument("--html", default=None, help="Output path for standalone 3D WebGL HTML visualizer")
        parser.add_argument("--view", action="store_true", help="Launch interactive 3D WebGL EOM visualizer in browser")
        args = parser.parse_args(argv[1:])
        return handle_eom(args)

    # Handle 'library' command
    if argv and argv[0] == "library":
        parser = argparse.ArgumentParser(
            prog="phatpsy library",
            description="Manage the PHATPSY 2.0 spectator-atom library (list, show, export, match, verify, prune)."
        )
        parser.add_argument("action", choices=["list", "show", "export", "match", "verify", "prune"], help="Library operation")
        parser.add_argument("target", nargs="?", default=None, help="Entry ID (show/prune) or checkpoint state file (export)")
        parser.add_argument("--library-dir", default=None, help="Local spectator library directory path")
        parser.add_argument("--atom", default=None, help="Atom ID to export from state")
        parser.add_argument("--site-class", default=None, help="Site class (bulk, surface, subsurface, step_edge, defect, molecular_fragment)")
        parser.add_argument("--element", default=None, help="Element symbol filter/query")
        parser.add_argument("--basis", default=None, help="Basis set name filter/query")
        parser.add_argument("--tier", default=None, help="Admission tier filter (curated, standard, experimental)")
        parser.add_argument("--role", default="frozen", choices=["frozen", "cycle0"], help="Consumer role for match policy (default: 'frozen')")
        parser.add_argument("--match-policy", default=None, choices=["exact", "nearest"], help="Override matching policy ('exact' or 'nearest')")
        parser.add_argument("--basis-mismatch", default="error", choices=["error", "project"], help="Basis mismatch policy ('error' or 'project')")
        parser.add_argument("--r-nn", type=float, default=None, help="Nearest-neighbor distance in Bohr for matching")
        parser.add_argument("--facet", default=None, help="Surface facet descriptor (e.g. '100', '111')")
        parser.add_argument("--crystal-structure", default=None, help="Crystal structure descriptor (e.g. 'fcc', 'bcc')")
        parser.add_argument("--deck", default=None, help="Optional calculation deck file (.yaml/.json) providing geometry/provenance for export")
        parser.add_argument("-o", "--output", default=None, help="Optional output JSON path for export")
        parser.add_argument("--entry-id", default=None, help="Explicit entry ID when exporting")
        parser.add_argument("--owner", default=None, help="Owner subject scoping library operations")
        parser.add_argument("--allow-perturbed", action="store_true", help="Allow soft-perturbed entries into experimental tier on export")
        parser.add_argument("--invalid", action="store_true", help="Prune entries failing verification checks")
        parser.add_argument("--tag", action="append", default=None, help="Tag to attach on export (repeatable)")
        parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
        args = parser.parse_args(argv[1:])
        return handle_library(args)

    # Handle 'chemisorption' / 'ads' command
    if argv and argv[0] in ("chemisorption", "ads", "chemi"):
        parser = argparse.ArgumentParser(
            prog="phatpsy chemisorption",
            description="Phase 9 Transition-Metal Chemisorption: C4v d-band projection, multi-site binding energies, lateral PES scan, vibrational red-shifts, and SCLS."
        )
        parser.add_argument("input", help="Input slab calculation deck (.yaml, .json, .stdin)")
        parser.add_argument("--site", default="top", choices=["top", "bridge", "hollow"], help="Adsorption site (default: 'top')")
        parser.add_argument("--c4v", action="store_true", help="Project C4v crystal field d-band manifold on surface metal center")
        parser.add_argument("--atom", default="Ni1", help="Target atom ID for C4v projection (default: 'Ni1')")
        parser.add_argument("--sites", action="store_true", help="Perform 2D lateral PES scan across top, bridge, hollow sites")
        parser.add_argument("--lattice", type=float, default=4.71, help="Surface square lattice constant in Bohr (default: 4.71)")
        parser.add_argument("--vib", action="store_true", help="Compute adsorbate vibrational frequency red-shift")
        parser.add_argument("--scls", action="store_true", help="Compute surface core-level shifts (metal and adsorbate)")
        parser.add_argument("--all", action="store_true", help="Run comprehensive chemisorption analysis (C4v, sites, vib, SCLS)")
        parser.add_argument("-o", "--output", default=None, help="Output path for chemisorption JSON results")
        parser.add_argument("--json-stdout", action="store_true", help="Stream JSON results to stdout")
        args = parser.parse_args(argv[1:])
        return handle_chemisorption(args)

    parser = argparse.ArgumentParser(
        prog="phatpsy",
        description="PHATPSY Python driver - execute calculation and export structured JSON."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="Input calculation deck (.yaml, .json, .stdin), or '-' to read from stdin (default: -)"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Path to write structured JSON output (e.g. data/n2_python_driver.json)"
    )
    parser.add_argument(
        "--json-stdout",
        action="store_true",
        help="Stream complete JSON to standard output"
    )

    args = parser.parse_args(argv)

    driver = PhatpsyDriver()
    if args.input == "-" or args.input is None:
        results = driver.run_from_stdin()
    else:
        results = driver.run_file(args.input)

    if results is None:
        sys.stderr.write("PHATPSY: Calculation finished (check mode or EOF).\n")
        return 0

    if args.output:
        save_results_to_json(results, args.output)
        sys.stderr.write(f"PHATPSY: Calculation results saved to {args.output}\n")
        sys.stderr.write(f"  Total Energy:   {results['total_energy']:18.8f} Hartree\n")
        sys.stderr.write(f"  Kinetic Energy: {results['kinetic_energy']:18.8f} Hartree\n")
        sys.stderr.write(f"  SCF Cycles:     {results.get('cycles', 'N/A')}\n")

    if args.json_stdout or not args.output:
        import tempfile
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as tf:
            save_results_to_json(results, tf.name)
            tf.seek(0)
            sys.stdout.write(tf.read())

    return 0


if __name__ == "__main__":
    sys.exit(main())
