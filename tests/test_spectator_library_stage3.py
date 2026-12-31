"""Stage 3 tests: Spectator-atom library lookup/matching, YAML library:// + R9/R10, and CLI (R6, R7, R8).

Covers:
1. ``library://`` URI and dict reference parsing (valid forms, normalization, malformed rejections).
2. YAML / dict round-trip for ``library://`` refs and ``ControlConfig`` library keys, plus
   100% ``deck_hash`` invariance for canonical showcase decks without library keys.
3. Exact vs nearest matching, hard filters (element, schema, physics_compat, experimental,
   net_charge), basis mismatch (``error`` vs ``project``), ``spin_flip`` parity, and
   ``O(3)`` ``compute_frame_alignment_matrix`` (90° and 180° + ``p_z -> p_x`` orbital rotation).
4. End-to-end ``Ni2 SZ``: cold super-cycle -> ``CalculationState.export_spectator_state`` ->
   R10 cycle-0 seed (``outer_cycles <= 2`` and ``< cold_cycles``, energy parity) and R9/R10
   frozen opt-out (``mode == "frozen_opt_out"``, ``outer_cycles == 1``, energy parity,
   ``resolved_embedded_state_hashes``, ``has_analytical_gradient == True`` under Stage M2 ``R9a``).
5. ``phatpsy library`` CLI subcommands (``export``, ``list``, ``show``, ``match``, ``verify``,
   ``prune``) in-process via ``phatpsy.cli.main(...)``.
6. ``tools/docs_gen.py`` static AST parser smoke test (``build_cli_reference`` & ``build_yaml_reference``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from phatpsy.api.responses import compute_deck_hash
from phatpsy.cli import main as cli_main
from phatpsy.embedding import FrozenEnvironmentAtom
from phatpsy.localized_vb import atom_basis
from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.spectator_library import (
    AdmissionConfig,
    SpectatorInvalidationError,
    build_library_entry_from_state,
    canonical_deck_dict_for_hash,
    compute_basis_hash,
)
from phatpsy.spectator_library_match import (
    MatchQuery,
    SpectatorLibraryMatchError,
    compute_frame_alignment_matrix,
    is_library_ref,
    match_spectator_library,
    parse_library_ref,
    resolve_spectator_entry,
)
from phatpsy.spectator_library_store import SpectatorLibrary
from phatpsy.state import CalculationState
from phatpsy.symmetry_ops import transform_and_transfer_frozen_env
from phatpsy.vb_driver import LocalizedVBDriver, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_ni2_sc_deck(basis: str = "SZ") -> CalculationDeck:
    return CalculationDeck(
        title="Ni2 SZ super-cycle Stage 3 fixture",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis=basis,
            max_super_cycles=20,
            vb_orbital_specs=[
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
            ],
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                equivalent_to="Ni1",
            ),
        ],
    )


def _make_synthetic_ni_entry(
    *,
    basis_name: str = "SZ",
    site_class: str = "surface",
    facet: str = "100",
    crystal_structure: str = "fcc",
    r_nn_bohr: float = 4.71,
    spin_flip: bool = False,
    allow_perturbed: bool = False,
    local_frame: Dict[str, Any] | None = None,
) -> Any:
    basis = atom_basis((0.0, 0.0, 0.0), "Ni", basis_name)
    env = FrozenEnvironmentAtom.from_atomic_rohf(28.0, (0.0, 0.0, 0.0), basis, spin_flip=spin_flip)
    deck = CalculationDeck(
        title=f"Synthetic Ni {basis_name} {site_class}",
        net_spin=(-2 if spin_flip else 2),
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis=basis_name,
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[r_nn_bohr, 0.0, 0.0], active=False, clamped=True),
        ],
    )
    pol_warns = ["Synthetic polarization warning"] if allow_perturbed else []
    state = {
        "method": "masked_vb",
        "vb_wavefunction": "cas",
        "domain_mode": "custom",
        "core_embedding": "exact_backprojected",
        "environment_embedding": "exact_backprojected",
        "integral_backend": "sto_ng",
        "sto_ng_primitives": 6,
        "stop_reason": "converged",
        "optimization_grad_norm": 1.0e-8,
        "full_cluster_virial_ratio": 2.005,
        "spectator_super_cycle": {
            "mode": "super_cycle",
            "converged": True,
            "stop_reason": "converged",
            "outer_cycles": 4,
            "final_delta_e_ha": 1.0e-8,
            "final_delta_d_spec": 1.0e-7,
            "final_delta_p_b": 1.0e-7,
            "basis_projection_used": False,
            "min_projection_overlap": 1.0,
            "polarization_warnings": pol_warns,
            "history": [{"cycle": 4, "inner_converged": True}],
        },
        "own_atom_character": {"Ni1": [0.995, 0.992]},
    }
    adm_cfg = AdmissionConfig(allow_perturbed=allow_perturbed)
    return build_library_entry_from_state(
        state,
        "Ni1",
        site_class=site_class,
        deck=deck,
        env=env,
        basis_name=basis_name,
        crystal_structure=crystal_structure,
        facet=facet,
        local_frame=local_frame,
        canonicalize_spin=False,
        admission_config=adm_cfg,
    )


# ---------------------------------------------------------------------------
# 1. URI / dict parsing & YAML round-trip + deck_hash invariance
# ---------------------------------------------------------------------------


def test_library_ref_parsing_and_validation() -> None:
    assert is_library_ref("library://Ni_surface_SZ_abc123")
    assert is_library_ref("library:auto")
    assert is_library_ref({"library": "auto", "site_class": "surface"})
    assert not is_library_ref("data/ni_surf_embedded.json")
    assert not is_library_ref({"element": "Ni"})

    p1 = parse_library_ref("library://Ni_surface_SZ_abc123")
    assert p1 == {"mode": "id", "entry_id": "Ni_surface_SZ_abc123", "params": {}}

    p2 = parse_library_ref("library:Ni_bulk_DZ_123456")
    assert p2 == {"mode": "id", "entry_id": "Ni_bulk_DZ_123456", "params": {}}

    p3 = parse_library_ref("library://auto")
    assert p3 == {"mode": "match", "entry_id": None, "params": {}}

    p4 = parse_library_ref(
        "library://match?site_class=surface&facet=100&r_nn_bohr=4.71&basis_mismatch=project&allow_experimental=true&coordination_number=8"
    )
    assert p4["mode"] == "match"
    assert p4["params"]["site_class"] == "surface"
    assert p4["params"]["facet"] == "100"
    assert math.isclose(p4["params"]["r_nn_bohr"], 4.71)
    assert p4["params"]["basis_mismatch"] == "project"
    assert p4["params"]["allow_experimental"] is True
    assert p4["params"]["coordination_number"] == 8

    p5 = parse_library_ref({"library": "match", "site_class": "subsurface", "allow_spin_flip": "false"})
    assert p5["mode"] == "match"
    assert p5["params"]["site_class"] == "subsurface"
    assert p5["params"]["allow_spin_flip"] is False

    for bad in (
        "library://",
        "library://foo/bar",
        "library://match?site_class=invalid_site",
        "library://match?basis_mismatch=ignore",
        "library://match?match_policy=fuzzy",
        "library://match?allow_experimental=maybe",
        "library://match?unknown_param=1",
    ):
        with pytest.raises(ValueError):
            parse_library_ref(bad)


def test_yaml_round_trip_and_deck_hash_invariance(tmp_path: Path) -> None:
    deck = CalculationDeck(
        title="Library YAML round-trip",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            default_basis="SZ",
            spectator_library=str(tmp_path / "lib"),
            library_match_policy="nearest",
            library_basis_mismatch="project",
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                fixed_state=True,
                embedded_state="library://match?site_class=surface&facet=100",
            ),
            AtomConfig(
                id="Ni3",
                element="Ni",
                xyz=[-4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                embedded_state={"library": "auto", "site_class": "subsurface"},
            ),
        ],
    )
    yaml_path = tmp_path / "deck.yaml"
    deck.to_yaml(yaml_path)
    reloaded = CalculationDeck.from_yaml(yaml_path)
    assert reloaded.control.spectator_library == str(tmp_path / "lib")
    assert reloaded.control.library_match_policy == "nearest"
    assert reloaded.control.library_basis_mismatch == "project"
    assert reloaded.geometry[1].embedded_state == "library://match?site_class=surface&facet=100"
    assert reloaded.geometry[2].embedded_state == {"library": "auto", "site_class": "subsurface"}
    assert reloaded.geometry[1].is_active is False
    assert reloaded.geometry[2].is_active is False

    # canonical_deck_dict_for_hash must skip library refs without crashing
    canon = canonical_deck_dict_for_hash(reloaded)
    assert "_resolved_embedded_state_hashes" not in canon

    # Existing deck without library keys omits defaults and stays hash-invariant
    plain = _make_ni2_sc_deck("SZ")
    ctrl_d = plain.control.to_dict()
    assert "spectator_library" not in ctrl_d
    assert "library_match_policy" not in ctrl_d
    assert "library_basis_mismatch" not in ctrl_d
    deck_h = compute_deck_hash(plain)
    canon_h = compute_canonical_deck_hash(plain)
    assert deck_h.startswith("sha256:")
    assert canon_h.startswith(deck_h[len("sha256:") :])


# ---------------------------------------------------------------------------
# 2. Matching policies, hard filters, spin_flip, basis mismatch & O(3) frame
# ---------------------------------------------------------------------------


def test_match_policies_filters_spin_flip_and_basis_mismatch() -> None:
    lib = SpectatorLibrary.in_memory(include_bundled=False)
    e_surf = _make_synthetic_ni_entry(basis_name="SZ", site_class="surface", facet="100", r_nn_bohr=4.71)
    e_sub = _make_synthetic_ni_entry(basis_name="SZ", site_class="subsurface", facet="100", r_nn_bohr=4.71)
    e_bulk_dz = _make_synthetic_ni_entry(basis_name="DZ", site_class="bulk", facet="111", r_nn_bohr=4.71)
    e_exp = _make_synthetic_ni_entry(
        basis_name="SZ", site_class="surface", facet="100", r_nn_bohr=4.71, allow_perturbed=True
    )

    r_surf = lib.add(e_surf, entry_id="ni_surf_sz")
    r_sub = lib.add(e_sub, entry_id="ni_sub_sz")
    r_bulk_dz = lib.add(e_bulk_dz, entry_id="ni_bulk_dz")
    r_exp = lib.add(e_exp, entry_id="ni_surf_sz_exp")
    assert r_exp.tier == "experimental"

    # Frozen exact match returns only ni_surf_sz (excludes experimental, subsurface, DZ)
    hits_exact = match_spectator_library(
        lib,
        MatchQuery(
            element="Ni",
            site_class="surface",
            facet="100",
            basis_name="SZ",
            r_nn_bohr=4.71,
            role="frozen",
        ),
    )
    assert [h.record.entry_id for h in hits_exact] == ["ni_surf_sz"]
    assert hits_exact[0].exact is True

    # Frozen exact mismatch on site_class returns empty
    assert match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="step_edge", basis_name="SZ", role="frozen"),
    ) == []

    # Cycle0 defaults to nearest -> prefers surface over subsurface for step_edge/surface queries
    hits_near = match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="bulk", basis_name="SZ", role="cycle0"),
    )
    assert hits_near[0].record.entry_id == "ni_sub_sz"  # {bulk, subsurface}=0.5 < {bulk, surface}=1.0
    assert hits_near[1].record.entry_id == "ni_surf_sz"
    assert hits_near[0].exact is False

    # Hard filters: experimental excluded unless allow_experimental=True
    hits_with_exp = match_spectator_library(
        lib,
        MatchQuery(
            element="Ni",
            site_class="surface",
            basis_name="SZ",
            role="frozen",
            allow_experimental=True,
        ),
    )
    assert "ni_surf_sz_exp" in [h.record.entry_id for h in hits_with_exp]

    # Hard filter: wrong charge returns empty even in nearest mode
    assert match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="surface", basis_name="SZ", net_charge=2.0, role="cycle0"),
    ) == []

    # Opposite spin matches via spin_flip_needed=True
    hits_flip = match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="surface", basis_name="SZ", net_spin=-2.0, role="frozen"),
    )
    assert len(hits_flip) == 1
    assert hits_flip[0].record.entry_id == "ni_surf_sz"
    assert hits_flip[0].spin_flip_needed is True

    # Basis mismatch: error vs project
    sz_basis = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    with pytest.raises(SpectatorInvalidationError):
        resolve_spectator_entry(
            lib,
            "library://ni_bulk_dz",
            target_basis=sz_basis,
            target_center=(0.0, 0.0, 0.0),
            basis_name="SZ",
            basis_mismatch="error",
        )

    env_proj, mr_proj, _ = resolve_spectator_entry(
        lib,
        "library://ni_bulk_dz",
        target_basis=sz_basis,
        target_center=(0.0, 0.0, 0.0),
        basis_name="SZ",
        basis_mismatch="project",
    )
    assert mr_proj.basis_projection_needed is True
    assert len(env_proj.basis) == len(sz_basis)
    n_a, n_b, n_tot = env_proj.electron_counts()
    assert math.isclose(n_tot, 28.0, abs_tol=1.0e-5)
    assert n_a > n_b

    # Missing explicit ID raises SpectatorLibraryMatchError
    with pytest.raises(SpectatorLibraryMatchError):
        resolve_spectator_entry(
            lib,
            "library://does_not_exist",
            target_basis=sz_basis,
            target_center=(0.0, 0.0, 0.0),
        )

    assert r_surf.entry_id == "ni_surf_sz"
    assert r_sub.entry_id == "ni_sub_sz"
    assert r_bulk_dz.entry_id == "ni_bulk_dz"


def test_frame_alignment_90_180_and_pz_to_px_rotation() -> None:
    # 90° rotation: normal +z -> +x
    R90 = compute_frame_alignment_matrix({"normal": [0.0, 0.0, 1.0]}, {"normal": [1.0, 0.0, 0.0]})
    assert np.allclose(R90 @ np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), atol=1.0e-12)
    assert np.allclose(R90.T @ R90, np.eye(3), atol=1.0e-12)

    # 180° antiparallel rotation: normal +z -> -z
    R180 = compute_frame_alignment_matrix({"normal": [0.0, 0.0, 1.0]}, {"normal": [0.0, 0.0, -1.0]})
    assert np.allclose(R180 @ np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), atol=1.0e-12)
    assert np.allclose(R180.T @ R180, np.eye(3), atol=1.0e-12)

    # Full axes alignment
    src_axes = np.eye(3)
    dst_axes = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R_ax = compute_frame_alignment_matrix({"axes": src_axes.tolist()}, {"axes": dst_axes.tolist()})
    assert np.allclose(R_ax @ src_axes, dst_axes, atol=1.0e-12)

    # Verify orbital transformation rotates C p_z -> p_x identically
    c_basis = atom_basis((0.0, 0.0, 0.0), "C", "SZ")
    pz_idx = next(i for i, f in enumerate(c_basis) if f.l == 1 and f.m == 0)
    px_idx = next(i for i, f in enumerate(c_basis) if f.l == 1 and f.m == 1)
    C_pz = np.zeros((len(c_basis), 1), dtype=float)
    C_pz[pz_idx, 0] = 1.0
    env_pz = FrozenEnvironmentAtom(6.0, (0.0, 0.0, 0.0), c_basis, C_pz)
    env_px, _ = transform_and_transfer_frozen_env(
        env_pz, c_basis, (0.0, 0.0, 0.0), symmetry_matrix=R90
    )
    assert abs(float(env_px.C_occ[px_idx, 0])) > 1.0 - 1.0e-12
    assert abs(float(env_px.C_occ[pz_idx, 0])) < 1.0e-12


# ---------------------------------------------------------------------------
# 3. End-to-end Ni2 SZ: cold -> export -> cycle-0 seed & frozen opt-out
# ---------------------------------------------------------------------------


def test_ni2_sz_export_cycle0_seed_and_frozen_opt_out(tmp_path: Path) -> None:
    lib_dir = tmp_path / "ni_lib"
    lib = SpectatorLibrary.local(lib_dir, include_bundled=False)
    try:
        # Step A: cold super-cycle
        cold_deck = _make_ni2_sc_deck("SZ")
        cold_state = run_localized_vb(cold_deck, quiet=True)
        assert cold_state["converged"] is True
        sc_cold = cold_state["spectator_super_cycle"]
        assert sc_cold["mode"] == "super_cycle"
        assert sc_cold["converged"] is True
        cold_cycles = int(sc_cold["outer_cycles"])
        e_cold = float(cold_state["total_energy"])
        assert cold_cycles >= 3

        # Step B: export active Ni1 via CalculationState.export_spectator_state
        entry, rec = cold_state.export_spectator_state(
            "Ni1",
            site_class="surface",
            library=lib,
            facet="100",
            crystal_structure="fcc",
            tags=("ni2", "sz", "test"),
        )
        assert entry.schema_version == "2.0"
        assert rec.content_hash.startswith("sha256:")
        assert rec.tier == "standard"

        # Step C: R10 cycle-0 seed via library://<entry_id>
        c0_deck = _make_ni2_sc_deck("SZ")
        c0_deck.control.spectator_library = str(lib_dir)
        c0_deck.geometry[1].embedded_state = f"library://{rec.entry_id}"
        assert LocalizedVBDriver.has_analytical_gradient(c0_deck) is False
        c0_state = run_localized_vb(c0_deck, quiet=True)
        assert c0_state["converged"] is True
        sc_c0 = c0_state["spectator_super_cycle"]
        assert sc_c0["mode"] == "super_cycle"
        assert sc_c0["converged"] is True
        assert int(sc_c0["outer_cycles"]) <= 2
        assert int(sc_c0["outer_cycles"]) < cold_cycles
        assert abs(float(c0_state["total_energy"]) - e_cold) < 1.0e-6
        assert c0_state["resolved_embedded_state_hashes"]["Ni2"] == rec.content_hash
        assert c0_state["spectator_library_resolutions"]["Ni2"]["entry_id"] == rec.entry_id

        # Step D: R9/R10 frozen opt-out via fixed_state=True + library://
        frz_deck = _make_ni2_sc_deck("SZ")
        frz_deck.control.spectator_library = str(lib_dir)
        frz_deck.geometry[1].fixed_state = True
        frz_deck.geometry[1].embedded_state = f"library://{rec.entry_id}"
        # Stage M2 (R9a): frozen opt-out spectators with library:// have analytical gradients.
        assert LocalizedVBDriver.has_analytical_gradient(frz_deck) is True

        frz_state = run_localized_vb(frz_deck, quiet=True)
        assert frz_state["converged"] is True
        sc_frz = frz_state["spectator_super_cycle"]
        assert sc_frz["mode"] == "frozen_opt_out"
        assert int(sc_frz["outer_cycles"]) == 1
        assert abs(float(frz_state["total_energy"]) - e_cold) < 1.0e-6
        assert frz_state["resolved_embedded_state_hashes"]["Ni2"] == rec.content_hash

        # Stage M2 (R9a): frozen opt-out spectators with spectator_library != "off" have analytical gradients.
        grad_chk_deck = _make_ni2_sc_deck("SZ")
        grad_chk_deck.control.spectator_library = str(lib_dir)
        grad_chk_deck.geometry[1].fixed_state = True
        assert LocalizedVBDriver.has_analytical_gradient(grad_chk_deck) is True
    finally:
        lib.close()


# ---------------------------------------------------------------------------
# 4. phatpsy library CLI & tools/docs_gen.py smoke test
# ---------------------------------------------------------------------------


def test_cli_library_subcommands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lib_dir = tmp_path / "cli_lib"
    cold_deck = _make_ni2_sc_deck("SZ")
    cold_state = run_localized_vb(cold_deck, quiet=True)
    ckpt_path = tmp_path / "ni2_state.json"
    cold_state.save(ckpt_path)

    # export
    rc = cli_main([
        "library", "export", str(ckpt_path),
        "--library-dir", str(lib_dir),
        "--atom", "Ni1",
        "--site-class", "surface",
        "--facet", "100",
        "--tag", "cli-test",
        "--json",
    ])
    assert rc == 0
    exported = json.loads(capsys.readouterr().out)
    eid = exported["entry_id"]
    assert exported["element"] == "Ni"
    assert exported["site_class"] == "surface"

    # list
    rc = cli_main(["library", "list", "--library-dir", str(lib_dir), "--element", "Ni", "--json"])
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert any(r["entry_id"] == eid for r in listed)

    # show
    rc = cli_main(["library", "show", eid, "--library-dir", str(lib_dir), "--json"])
    assert rc == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["record"]["entry_id"] == eid
    assert shown["validity"]["valid"] is True

    # match
    rc = cli_main([
        "library", "match",
        "--library-dir", str(lib_dir),
        "--element", "Ni",
        "--site-class", "surface",
        "--basis", "SZ",
        "--role", "frozen",
        "--json",
    ])
    assert rc == 0
    matched = json.loads(capsys.readouterr().out)
    assert matched[0]["entry_id"] == eid
    assert matched[0]["exact"] is True

    # verify
    rc = cli_main(["library", "verify", "--library-dir", str(lib_dir), "--json"])
    assert rc == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["ok"] is True
    n_bundled = len(SpectatorLibrary.in_memory(include_bundled=True).list_records(include_bundled=True))
    assert verified["valid"] == 1 + n_bundled
    assert verified["invalid"] == 0

    # prune by ID
    rc = cli_main(["library", "prune", eid, "--library-dir", str(lib_dir), "--json"])
    assert rc == 0
    pruned = json.loads(capsys.readouterr().out)
    assert pruned["pruned"] == [eid]

    # list should now be empty (for local tier entries)
    rc = cli_main(["library", "list", "--library-dir", str(lib_dir), "--element", "Ni", "--json"])
    assert rc == 0
    after = json.loads(capsys.readouterr().out)
    assert not any(r["entry_id"] == eid for r in after)


def test_docs_gen_parses_library_cli_and_yaml_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import io
    import sys
    import types

    captured: Dict[str, str] = {}

    class _DummyOpen:
        def __init__(self, rel: str, mode: str = "w") -> None:
            self._rel = rel
            self._buf = io.StringIO()

        def __enter__(self) -> io.StringIO:
            return self._buf

        def __exit__(self, *args: Any) -> None:
            captured[self._rel] = self._buf.getvalue()

    dummy_mod = types.ModuleType("mkdocs_gen_files")
    dummy_mod.open = _DummyOpen  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mkdocs_gen_files", dummy_mod)

    spec = importlib.util.spec_from_file_location("docs_gen_smoke", REPO_ROOT / "tools" / "docs_gen.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cli_md = captured["user/cli/reference.md"]
    yaml_md = captured["user/yaml/reference.md"]
    api_md = captured["user/python/reference.md"]
    assert "## `phatpsy library`" in cli_md
    assert "spectator_library" in yaml_md
    assert "library_match_policy" in yaml_md
    assert "library_basis_mismatch" in yaml_md
    assert "resolve_spectator_entry" in api_md
