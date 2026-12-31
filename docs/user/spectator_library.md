# Spectator-Atom Library

The **spectator-atom library** stores converged, provenance-tracked, lossless spin-resolved
embedded atomic states so expensive bulk and clean-surface super-cycle calculations can be
reused across downstream slab and adsorbate runs without re-converging identical environments
from scratch.

---

## Key Concepts

* **Lossless spin-resolved format:** Entries serialize spin-resolved natural orbitals
  (`spin_channels` for alpha and beta) in full floating-point precision down to
  $10^{-8}$ occupation alongside a compatibility paired `orbitals` list. Fractional
  occupations and small polarization tails are preserved without truncation.
* **Explicit site-class taxonomy:** Each entry declares a `site_class` (`bulk`, `surface`,
  `subsurface`, `step_edge`, `defect`, or `molecular_fragment`), along with crystal
  structure, facet, layer index, coordination number, nearest-neighbor distance
  (`r_nn_bohr`), local frame, and canonical spin metadata (`M_S >= 0`).
* **Three content hashes & invalidation:**
  * `content_hash` immutably addresses the electronic state payload.
  * `basis_hash` hashes the canonical one-center `(n, l, zeta)` basis together with
    `integral_backend` and `sto_ng_primitives`.
  * `local_geometry_hash` is a translation-, rotation-, and permutation-invariant
    neighbor-shell fingerprint.
  * Hard invalidation triggers on `basis_hash`, `schema_version` major, or
    `physics_compat_version` mismatches. Build-commit or BLAS-backend differences emit
    soft staleness warnings while preserving reproducibility metadata (`where_ran`).
* **Convergence admission gates:** New entries pass checks for outer super-cycle
  convergence, fixed-point density and projector residuals, energy stability, inner
  orbital gradient, basis-projection integrity, own-atom character, polarization-bleed
  warnings, virial ratio, Pauli N-representability, electron conservation, and lossless
  round-trip reload parity. Soft-perturbed candidates are rejected by default unless
  explicitly quarantined in the `experimental` tier (`allow_perturbed=True`).

---

## Three-Tier Storage

| Tier | Default Location / Backend | Mutability | Purpose |
| :--- | :--- | :--- | :--- |
| **Bundled curated** | Package catalog shipped with PHATPSY | Read-only | Curated reference spectator states |
| **User local** | `~/.phatpsy/spectator_library/` (`PHATPSY_SPECTATOR_LIBRARY_DIR`) | Writable | SQLite index (`index.db`) + local content-addressed JSON blobs |
| **Cloud** | Firestore + GCS (`PHATPSY_STORAGE_BACKEND=firestore`, `PHATPSY_ARTIFACT_BACKEND=gcs`) | Writable (`owner_subject`-scoped) | Multi-user shared API deployments |

Resolution checks the writable user/cloud tier first (allowing local shadowing) before
falling back to the bundled curated catalog. The bundled catalog ships lossless v2
admitted Ni `SZ/STO-6G` states for bulk FCC Ni (`Ni_bulk_fcc_oh6orb_SZ`,
`Ni_bulk_fcc_single_config_SZ`) and the clean `Ni(100)` surface
(`Ni_surface_100_fcc_SZ`).

---

## Using `library://` References in YAML

Reference a stored spectator directly from `embedded_state` using a `library://` URI
(or a `{"library": ...}` mapping) and configure fallback behavior under `control:`.
For complete field lists and defaults, see the [YAML reference](yaml/reference.md).

```yaml
title: "Ni2 with Library-Seeded Spectator"
net_spin: 2
control:
  method: masked_vb
  domain_mode: custom
  core_embedding: exact_backprojected
  environment_embedding: exact_backprojected
  integral_backend: sto_ng
  default_basis: SZ
  spectator_library: auto
  library_match_policy: nearest
  library_basis_mismatch: error
  vb_orbital_specs:
    - {role: inactive, atoms: [Ni1]}
    - {role: inactive, atoms: [Ni1]}
    - {role: inactive, atoms: [Ni1]}
    - {role: inactive, atoms: [Ni1]}
    - {role: active, atoms: [Ni1]}
    - {role: active, atoms: [Ni1]}
geometry:
  - element: Ni
    id: Ni1
    xyz: [0.0, 0.0, 0.0]
    active: true
    clamped: true
  - element: Ni
    id: Ni2
    xyz: [4.71, 0.0, 0.0]
    active: false
    clamped: true
    fixed_state: true
    embedded_state: "library://match?site_class=surface&facet=100"
```

* **Frozen opt-out (`fixed_state: true` or `spectator_update: frozen`):** Matching
  defaults to `exact` across element, basis, site class, facet, coordination,
  nearest-neighbor distance, spin, and backend.
* **Cycle-0 super-cycle seed (`equivalent_to` + `spectator_update: auto` or `super_cycle`):**
  Matching defaults to `nearest` so a nearby bulk or surface state can accelerate outer
  super-cycle relaxation.
* **Orientation & spin alignment:** Source and target local frames are aligned via exact
  `O(3)` transformations (`symmetry_matrix` composed with frame alignment), and opposite
  spin orientations are handled via explicit `spin_flip`.

### Fractional-Spin, Multi-Config & QDPT-SOC Extensions (Schema v2)

Lossless v2 entries natively preserve arbitrary fractional `(w_alpha, w_beta)` occupations
and propagate multi-configuration and spin-orbit diagnostics without changing schema
version `2.0`:

* **Shell-separated Gate 7 locality:** For $3d$ transition metals, Gate 7 evaluates
  compact `core_3d` locality separately from more diffuse hybridized `diffuse_sp`
  valence tails (`own_atom_character_by_shell`), preventing physically valid metallic
  $4s$ hybridization from being falsely rejected.
* **Fractional-spin matching (`spin_tol` and `spin_mode`):** Both `MatchQuery` and
  `library://match?...` URIs accept `spin_tol` (for tolerance-bounded spin matching) and
  `spin_mode` (including `emergent_polarized` for matching polarized fractional-spin
  entries with automatic `spin_flip` alignment on opposite sign, and `closed_shell`).
* **Multi-config & SOC provenance:** Under `provenance.spin` and
  `provenance.electronic_structure`, admitted entries record `valence_config_weights`
  (with Jo & Sawatzky weights explicitly tagged as model-derived diagnostics),
  `mu_3d_spin`, `mu_cond_spin`, `mu_orbital`, `mu_total`, `orbital_moment_model`,
  `total_moment_gate_status`, `partitioning_scheme`, and (when active) `benchmark_gate`
  and `method.soc_mode`.

!!! note "Analytical Gradients and Orbital-Optimized MC-PDFT"
    Exact variational analytical nuclear gradients are enabled for frozen
    `embedded_state`, `library://`, spin-resolved, and odd-Z spectators under
    `spectator_projector_mode: closed_shell` (Stage M2 / `R9a`). Super-cycle
    decks, `core_smooth_pauli`, `entangled_bath`, and `restricted_config` /
    state-averaged CI modes fall back to finite differences. Orbital-optimized
    MC-PDFT currently rejects spin-resolved spectator densities (`R9b`); use
    unrelaxed MC-PDFT atop a converged VB super-cycle or frozen spectator state
    for spin-resolved clusters.

---

## Python API Workflow

Export a converged active atom directly from a `CalculationState` into a local library,
search entries with `MatchQuery`, and reload entries in downstream calculations. See
the [Python API reference](python/reference.md) for full signatures.

```python
from phatpsy import (
    AdmissionConfig,
    MatchQuery,
    SpectatorLibrary,
    match_spectator_library,
)

# Open a local writable library (merges bundled curated catalog on reads)
lib = SpectatorLibrary.local()

# Export a converged atom from a CalculationState `state` (enforces admission gates)
# entry, record = state.export_spectator_state(
#     "Ni1",
#     site_class="surface",
#     library=lib,
#     facet="100",
#     crystal_structure="fcc",
#     admission_config=AdmissionConfig(),
# )

# Query matching entries for a frozen spectator vs. cycle-0 super-cycle seed
frozen_hits = match_spectator_library(
    lib,
    MatchQuery(element="Ni", site_class="surface", basis_name="SZ", role="frozen"),
)
lib.close()
```

---

## Command-Line Interface (`phatpsy library`)

Manage local libraries from the shell with `phatpsy library`. See the
[CLI reference](cli/reference.md) for the complete generated flag reference.

```bash
# Export an admitted spectator atom from a saved calculation state
python -m phatpsy library export ni2_state.json --atom Ni1 --site-class surface --facet 100

# Browse, inspect, and match stored entries
python -m phatpsy library list --element Ni --site-class surface
python -m phatpsy library show <entry_id>
python -m phatpsy library match --element Ni --site-class surface --basis SZ --role frozen

# Verify integrity and prune invalid entries
python -m phatpsy library verify
python -m phatpsy library prune --invalid
```

---

## REST API & Web Console

When running `phatpsy serve`, the spectator-atom library is exposed through
authenticated, `owner_subject`-scoped `/api/v1` endpoints:

* List entries via `GET /api/v1/spectator-library`
* Rank matches via `POST /api/v1/spectator-library/match`
* Inspect or delete entries via `GET` / `DELETE /api/v1/spectator-library/{entry_id}`
* Export a converged job atom via `POST /api/v1/jobs/{job_id}/export-spectator`

See the [REST API reference](api/reference.md) for full request and response schemas.
In the browser console (`http://127.0.0.1:8000/`), use the **Spectator-Atom Library
Selector** panel to filter entries, insert a `library://` reference into the active
YAML deck (either frozen or as a cycle-0 super-cycle seed), or export a converged atom
from a completed job.
