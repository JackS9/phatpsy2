# YAML Input Format

YAML is the reference representation of a PHATPSY 2.0 calculation. Every calculation deck is a structured, schema-validated YAML (or JSON) document that round-trips identically through the Python API (`CalculationDeck`) and the `phatpsy` CLI.

---

## Top-Level Structure

A PHATPSY 2.0 calculation deck defines a title, net spin balance, atomic geometry with explicit `valence_config` spin/orbital declarations, and element basis mappings (optional `control:` settings override defaults when needed):

```yaml
title: "Diatomic Nitrogen (N2)"
net_spin: 0

geometry:
  - element: N
    id: N1
    xyz: [0.0, 0.0, 1.0372]
    spin: up
    hybridization: sp
    valence_config:
      - {orbital_type: sigma, occupation: 1, spin: up, connect_to: N2}
      - {orbital_type: pi, occupation: 1, spin: up, connect_to: N2}
      - {orbital_type: pi, occupation: 1, spin: up, connect_to: N2}
      - {orbital_type: lone_pair, occupation: 2}
  - element: N
    id: N2
    xyz: [0.0, 0.0, -1.0372]
    spin: down
    hybridization: sp
    valence_config:
      - {orbital_type: sigma, occupation: 1, spin: down, connect_to: N1}
      - {orbital_type: pi, occupation: 1, spin: down, connect_to: N1}
      - {orbital_type: pi, occupation: 1, spin: down, connect_to: N1}
      - {orbital_type: lone_pair, occupation: 2}

elements:
  N:
    symbol: N
    basis: DZ
```

---

## The `control:` Block

The `control:` section configures the SCF convergence criteria, numerical damping, acceleration, and debugging flags:

| Key | Type | Default | Scientific Meaning & Tuning |
| :--- | :--- | :--- | :--- |
| `spin_unrestricted` | `bool` | `true` | Enables Unrestricted Hartree-Fock (UHF). Solves separate $\alpha$ and $\beta$ Fock equations. Setting it to `false` runs a restricted closed-shell calculation: per-atom `spin` labels are optional and ignored. |
| `max_cycles` | `int` | `200` | Maximum number of SCF iterations before aborting. |
| `convergence` | `float` | `1.0e-6` | Convergence threshold on root-mean-square energy change ($\Delta E_h$). |
| `use_grid_fit` | `bool` | `true` | Fits each atom's Coulomb potential on a radial grid as a convex mixture of screening exponentials (weights in $[0,1]$ summing to 1), so charge conservation and the nuclear cusp hold exactly and the fitted coefficients cannot cancel. See `docs/science/model_potentials.md`, Section 5. |
| `atomic_smearing` | `float \| str` | `0.0` | Fermi-Dirac width in Hartree for the atomic orbital occupations. `0.0` (or `"auto"`) enables automatic early-cycle annealing + gap-floor + integer snap on unseeded UHF atoms (pure `MAXOVL` on seeded/RHF); a positive value sets a fixed width; `"off"` or `"maxovl"` explicitly opts out to pure `MAXOVL` everywhere (`SMEARW=-1.0`). |
| `use_global_fermi` | `bool` | `false` | Enables finite-temperature Fermi-Dirac orbital occupation smearing for metallic clusters. |
| `fermi_temperature` | `float` | `null` | Electron temperature (Kelvin) for Fermi smearing when enabled. |
| `exchange_kernel` | `str` | `"hartree-fock"` | Exchange-correlation kernel (`hartree-fock`, `slater`, `becke88`/`b88`, `pbe`). |
| `exchange_alpha` | `float` | `0.6667` | Slater $X\alpha$ exchange scaling parameter ($\alpha = 2/3$). |
| `correlation_kernel` | `str`/`null` | `null` | Correlation kernel: `pw92`/`lda` (LDA) or `pbe`/`gga` (GGA). Auto-set to `pbe` when `exchange_kernel: pbe`. `null` disables correlation. |
| `use_dispersion` | `bool` | `false` | Enables Grimme D3 dispersion correction (Becke-Johnson damping). |
| `dispersion_model` | `str` | `"d3bj"` | Dispersion model variant (`d3bj`). |
| `default_basis` | `str`/`null` | `null` | Cascading basis default for all atoms (e.g. `DZ`, `DZP`); individual atoms can override via their own `basis:` key. |
| `separate_atoms_first_cycle` | `bool` | `true` | Computes isolated atom states during cycle 1 to form a high-quality initial molecular density guess. Highly recommended. |
| `debug` | `bool` | `false` | Enables verbose matrix logging in the core Fortran engine. |
| `trace` | `bool` | `false` | Prints cycle-by-cycle execution timestamps and diagnostic traces. |
| `extra_namelist`| `dict` | `{}` | Key-value escape hatch passed directly to core engine variables if necessary. |

!!! note "Retired Control Parameters"
    The legacy parameters `time_limit`, `charge_damp`, `charge_accel`, `potential_damp`, `potential_accel`, `pk_scale`, `use_pseudometric`, `pk_energy`, `use_constrained_fit`, `use_diis`, and `use_dynamic_exponents` should **not** appear in modern YAML input files. They are handled internally by default radial-grid convex potential fitting (`use_grid_fit: true`), first-principles projection scale (`pk_scale: 1.0`, `use_pseudometric: true`), and LAPACK solvers.

!!! tip "Theoretical First-Principles Defaults & Hydrogen Core Exemption"
    In PHATPSY 2.0, the Phillips-Kleinman operator operates under strict first-principles unit scaling (`pk_scale: 1.0`, `use_pseudometric: true`) across all multi-electron elements. Because the energy-weighted projector (thesis Eq. III-24) dynamically suppresses valence-like contributions and Hydrogen's sole occupied orbital ($1s$) is valence-like, Hydrogen is governed by the physical **Hydrogen Core-Exemption Invariant**: Hydrogen centers neither receive nor contribute Phillips-Kleinman projection ($V_{\text{PK}} = 0$), and maintain an unperturbed overlap metric ($M = \mathbf{S}$) — keeping H's bonding $1s$ out of the unweighted pseudometric prevents unphysical valence over-projection. Standard input decks require no empirical tuning or scaling parameters.

---

## The `geometry:` Block

The `geometry:` key contains a list of atomic specifications. Each entry defines a single atomic center:

### Identity & Position

* **`element`** (`str`, required): Chemical symbol (e.g., `H`, `C`, `Ni`, `Ag`).
* **`id`** (`str`, optional): Unique label for the center (e.g., `Ni_surf_1`, `N_top`). If omitted, defaults to `<element><index>`.
* **`xyz`** (`list[float]`, required): Cartesian coordinates $[x, y, z]$ in **Bohrs** ($a_0$).

### Electronic Properties

* **`charge`** (`float`, default `0.0`): Net formal charge on the atom (must be integer-valued when `valence_config` is specified).
* **`spin`** (`str` or `int`, optional): Initial spin projection for the atom:
  * Accepts: `up`, `down`, `alpha`, `beta`, `+1`, `-1`, or `None`.
  * Used by the local valence bond (LVB) starting projector.
* **`hybridization`** (`str`, optional): Predefined directed-hybrid valence state type. Overrides automatic skeletal hybridization perception. Options include:
  * Main-group ($s + p$): `"s"`, `"sp"`, `"sp2"`, `"sp2_bent"`, `"sp3"`, `"sp3_pyramidal"`, `"sp3_bent"`, `"pure_p"`.
  * Transition-metal ($s + p + d$): `"dsp2"` (square planar), `"d2sp3"` (octahedral), `"dsp3"` (trigonal bipyramidal), `"sd3"`, `"sd"`, `"delta"` ($\delta$-bonding pair).
  The local hybrid frame automatically rotates via the Kabsch algorithm to maximize directional overlap with bonded neighbors.
* **`valence_config`** (`list[dict]`, optional): Explicit orbital-level valence electron and orientation assignment (`ValenceOrbital` records). Each entry supports:
  * `spin`: `"up"`, `"down"`, or `"none"` (consistent with `occupation`: `1` $\iff$ `"up"`/`"down"`; `0` or `2` $\iff$ `"none"`).
  * `orbital_type`: `"sigma"`, `"pi"`, `"delta"`, or `"lone_pair"` (orbital role/symmetry; emptiness is encoded via `occupation: 0`, and `"lone_pair"` requires `occupation: 2`).
  * `occupation`: `0` (empty), `1` (singly occupied), or `2` (doubly occupied).
  * `connect_to` (`str`, optional): Target atom `id` this orbital points toward. A dative/coordinate bond is encoded as a matched pair: a donor `lone_pair` (`occupation: 2`, `connect_to: <acceptor>`) and a vacant acceptor orbital on the partner (`occupation: 0`, `connect_to: <donor>`).
  * `plane` (`list[str]`, optional): 1–3 atom `id` labels defining a reference plane, paired with `orientation: "in_plane"` (default) or `"out_of_plane"` (requires $\ge 2$ plane labels).

### Special Center Roles (Settled Deck Vocabulary)

PHATPSY 2.0 separates atomic roles along four independent axes — **kind** (physical vs. virtual), **electronic state** (variational vs. fixed state / frozen core), **position** (free vs. clamped), and **participation** (active region vs. environment):

* **`active`** (`bool`, optional): Declares membership in the **active** embedding region ($\mathcal{A}$) vs. the non-bonded environment ($\mathcal{B}$). Reserved strictly for orbitals/the active space and the active embedding region.
* **`clamped`** (`bool`, optional): Marks a **clamped** center whose nuclear position is held during geometry optimization, MD, and vibrational Hessians.
* **`fixed`** (`bool`, optional): Deprecated alias for `clamped` retained for backward compatibility (existing decks continue to load unchanged with identical canonical deck hashes).
* **`fixed_state`** (`bool`, optional): Marks a **fixed-state** center whose electronic state is prescribed/frozen rather than variationally relaxed or updated by the spectator equivalence super-cycle (explicit per-atom frozen opt-out). For deck-wide opt-out, set `control.spectator_update: frozen` (see the [generated YAML key reference](reference.md)).
* **`embedded_state`** (`str | dict`, optional): Loads a pre-converged embedded atomic state from a JSON file path, an inline dictionary, or a `library://` spectator-atom library reference (for example `"library://match?site_class=surface&facet=100"` or `"library://<entry_id>"`). Configure lookup and basis-mismatch policy via `control.spectator_library`, `control.library_match_policy`, and `control.library_basis_mismatch`. See the [Spectator-Atom Library guide](../spectator_library.md) and the [generated YAML key reference](reference.md).
* **`virtual`** (`bool`, default `false`): Marks a **virtual** center (coordination-completion / external potential site without nuclear charge or electrons; every non-virtual atom is **physical** — the legacy term *"real"* is retired).
* **`cutoff`** (`float`, optional): Two-center interaction cutoff radius (in **Bohrs**) for an active atom. Can also be set globally in `control.cutoff`. See the [generated YAML key reference](reference.md) for defaults.

**Equivalence rule:** An equivalent atom (`equivalent_to`) inherits any **unspecified** axis from its reference atom's treatment (kind, state, position, participation, basis, cutoff); an explicitly declared axis on the atom overrides inheritance on that axis only.

### Symmetry Relations

To exploit molecular point symmetry, an atom can reference another atom:

* **`equivalent_to`** (`str`): `id` of the parent atom.
* **`symmetry_op`** (`int`): Symmetry transformation operator: `1`/`0` = identity,
  `-1` = reflection through the plane perpendicular to the axis, `-2` = inversion
  through the origin, `N > 1` = $N$-fold proper rotation ($C_N$) about the axis,
  `-N < -2` = $N$-fold roto-reflection ($S_N$). String aliases are also accepted
  (`"reflection"`, `"inversion"`, `"c4"`, `"s6"`, ...).
* **`symmetry_axis`** (`int`, `str`, or 3-element `list[float]`): Axis for the symmetry operation —
  `1` = $z$, `10` = $y$, `100` = $x$ (legacy Fortran `IXYZ` encoding; the strings
  `"x"`, `"y"`, `"z"` and arbitrary non-zero 3D vectors such as `[1, 1, 0]` are also accepted).
* **`symmetry_matrix`** (3×3 `list[list[float]]`, optional): Explicit parent-relative
  orthogonal transformation matrix $R \in O(3)$ ($\|R^T R - I\|_F \le 10^{-10}$,
  $|\det R| = 1$) applied directly to the parent's orbitals in localized-VB
  super-cycle transfers without wrapping legacy sequential chaining.
* **`control.super_cycle_basis_mismatch`** (`"error"` or `"project"`, default `"error"`):
  Controls how the localized-VB super-cycle handles a spectator whose STO basis differs
  from its `equivalent_to` parent (e.g., `SZP_mixed` / `DZP_mixed`). The default raises an
  explicit `ValueError`; setting `"project"` enables opt-in SVD polar Löwdin $S$-projection
  with `min_projection_overlap` diagnostics (see the [generated YAML key reference](reference.md)).
* **Super-cycle convergence & mixing controls:** `control.max_super_cycles` (default `20`),
  `control.super_cycle_etol` (default `1.0e-6` Ha), `control.super_cycle_dtol` (default
  `1.0e-5`, pre-mixed gauge-invariant 1-RDM residual), `control.super_cycle_damping`
  (default `0.5`, adaptive back-off), and `control.super_cycle_diis` (default `true`,
  SVD-regularized DIIS from outer cycle 3). On a super-cycle spectator, an `embedded_state`
  serves as the cycle-0 initial guess; add `fixed_state: true` (or set
  `control.spectator_update: frozen`) to hold it frozen.

### Multi-`valence_config` CI, Entangled $O_h$ Bath & QDPT-SOC

For transition-metal clusters with competing local configurations (for example, $3d^8 4s^2$, $3d^9 4s^1$, and $3d^{10} 4s^0$ on FCC Ni), PHATPSY 2.0 supports opt-in multi-configuration CI, entangled neighbor baths, and first-principles spin-orbit coupling. All keys are default-stripped when unused (zero impact on existing `deck_hash` values); see the [generated YAML key reference](reference.md) for full types, defaults, and enum values:

* **`geometry[].valence_configs`** (`ValenceConfigSpec` list): Declares candidate per-atom local configuration manifolds (for example, shell occupation ranges such as `d` in `[8, 9, 10]`) alongside or instead of a single fixed `valence_config`.
* **`control.vb_ci_mode` & `control.spin_sector_scan`**: Selects full CAS vs. spin-complete restricted-configuration CI (bounded by `vb_ci_max_charge_transfer`, `vb_ci_max_d_holes`, and `vb_ci_enforce_spin_complete`) and optionally scans candidate `2*S_z` sectors variationally to select `argmin E(2*S_z)`.
* **`control.entangled_bath` & `control.spectator_projector_mode`**: Enables symmetry-adapted neighbor-bath embedding (such as the 6-orbital $O_h$ bath `oh_6orb` with optional DMET neutrality via `entangled_bath_neutrality`), smooth occupation-weighted Pauli projection (`core_smooth_pauli`), degenerate-multiplet state averaging (`vb_ci_state_average_degeneracy`), fixed-weight state-averaged `SA(N)-MaskedVB` / `SA(N)-CASSCF` (`state_weights` with optional 0-indexed `state_target_root` for state-specific energies and coupled `SA-CPMCSCF` analytical nuclear gradients), multi-state `CMS-PDFT` (`mc_pdft_ms_method: cms` atop `mc_pdft_functional` and `state_weights`), and the super-cycle neutrality guard (`super_cycle_neutrality_guard`).
* **`control.soc_mode` & `control.soc_quantization_axis`**: Enables opt-in first-principles QDPT-SOC (`qdpt_somf` or `qdpt_1e`) over spin-free CI roots (with `soc_nroots`, `soc_include_delta_ms`, and `soc_somf_primitives`) to evaluate orbital and total magnetic moments. Spin-only runs (`soc_mode: "none"`) explicitly report `orbital_moment_model: "absent_no_soc"` and `total_moment_gate_status: "blocked_on_soc"`.

!!! tip "Clean-slab frozen workflow for chemisorption"
    For adsorption energies ($E_{\text{ads}}$), converge the **clean slab** with the
    spectator equivalence super-cycle first, then hold spectators frozen (`fixed_state: true`
    with the clean-slab `embedded_state`) during the adsorbate+slab calculation. Mapping
    border spectators directly onto an adsorbate-bound active atom triggers a
    polarization-bleed `UserWarning` and shifts $E_{\text{env}}$ (use
    `phatpsy.super_cycle.compute_environment_energy_shift` to inspect $\Delta E_{\text{env}}$).
* **`spin_flip`** (`bool`, optional): When paired with `equivalent_to`, marks a
  **relative** $\alpha \leftrightarrow \beta$ spin swap with respect to the parent
  atom's reference spin state (preserved on YAML round-trip without forcing an
  absolute `spin: down` label). For star-AFM clusters on closed-packed lattices
  (e.g., FCC `Ni13` with all 12 neighbors declaring `equivalent_to: Ni1` and
  `spin_flip: true`), the star flip graph is bipartite and validates without
  `NonBipartiteSpinGraphError`; parallel-spin nearest-neighbor pairs among flipped
  children are recorded in `embedding_diagnostics["spin_frustration_notes"]`.
  If the parent spectator has near-zero spin density, a `UserWarning` is emitted.

### Warm Starts & Embedded States

* **`starting_orbitals`** (`list[dict]`): Initial orbital populations and coefficients for warm restarting a calculation without recomputing from scratch.
* **`embedded_state`** (`int`): Index of pre-calculated embedded substrate atom state (used in surface slab calculations).

---

## The `elements:` Block

The `elements:` block maps each chemical element present in the geometry to a basis set or explicit basis functions:

```yaml
elements:
  N:
    symbol: N
    basis: DZ
  H:
    symbol: H
    basis: SZ
```

### Supported Basis Sets

| Name | Description | Elements |
| :--- | :--- | :--- |
| `SZ` | Single-Zeta Slater-Type Orbitals (Clementi–Roetti) | Z = 2–54 |
| `DZ` | Double-Zeta Slater-Type Orbitals (Clementi–Roetti) | Z = 2–54 |
| `SZP` | SZ plus polarization functions (2p on H/He, 3d on Li–Ar, 4p/4d on K–Kr, 5p/5d on Rb–Xe) | Z = 1–54 |
| `DZP` | DZ plus polarization functions (default; 2p on H/He, 3d on Li–Ar, 4p/4d on K–Kr, 5p/5d on Rb–Xe) | Z = 1–54 |
| `THAKKAR` | Thakkar even-tempered STO sets | Z = 1–103 |
| `ADF-DZ` | ADF ZORA-contracted STO, double-zeta | Z = 1–118 |
| `ADF-TZP` | ADF ZORA-contracted STO, triple-zeta + 1 polarization | Z = 1–118 |
| `ADF-TZ2P` | ADF ZORA-contracted STO, triple-zeta + 2 polarization | Z = 1–118 |
| `ADF-QZ4P` | ADF ZORA-contracted STO, quadruple-zeta + 4 polarization | Z = 1–118 |

The ADF tiers (van Lenthe & Baerends, *J. Comput. Chem.* **24**, 1142 (2003)) provide a systematic hierarchy for convergence studies: `DZ < TZP < TZ2P < QZ4P`. H/He polarization exponents are literature values (H 2p ζ = 1.25).

### Cascading Basis Hierarchy

`control.default_basis` sets the basis for all atoms; any atom can override it with its own `basis:` key. This enables mixed-basis calculations (e.g. a large basis on the active site, a compact basis on the environment):

```yaml
control:
  default_basis: DZ        # fallback for all atoms
net_spin: 0
geometry:
  - element: Ni
    xyz: [0.0, 0.0, 0.0]
    spin: up
    basis: ADF-TZP          # override: larger basis on the active center
  - element: Ni
    xyz: [0.0, 0.0, 4.0]
    spin: down
    # inherits default_basis: DZ
```

### Explicit Custom Basis Functions

For specialized calculations, basis functions can be defined explicitly:

```yaml
elements:
  C:
    symbol: C
    description: "Custom polarized STO basis"
    functions:
      - n: 1
        l: 0
        zeta: 5.6727   # 1s
      - n: 2
        l: 0
        zeta: 1.6083   # 2s
      - n: 2
        l: 1
        zeta: 1.5679   # 2p
```

### Selecting the Model-Potential Exponents

Each atom's spherically averaged Coulomb potential is represented as a $1/r$ term plus a sum of screening exponentials (see `docs/science/model_potentials.md`). By default, adopted heavy first-row atoms (`C`, `N`, `O`, `F`) use element-specific 2-exponential sets fitted to each isolated atom's Hartree-Fock density (`data/diagnostics/exponent_study.json`), Hydrogen uses the built-in `TFEXP` set, and all other elements (`Li`, `Na`, `Ni`, `Ag`, ...) use the Z-scaled even-tempered `et_beta_2.0` fallback (`[0.45, 0.9, 1.8, 3.6, 7.2] * 1.12956 * Z**(1/3)`). For heteronuclear multiple bonds in the heritage `phatpsy_scf` engine (e.g. `CO`, `NO`), directed seeding via `hybridization: sp` or `valence_config` is the canonical workflow. To choose a different exponent set for an element, list the exponentials in `potential_exponents`:

```yaml
elements:
  C:
    symbol: C
    potential_exponents: [0.45, 0.9, 1.8, 3.6, 7.2]
  O:
    symbol: O
    basis: DZ        # keeps the built-in exponent set
```

* The point-charge $1/r$ term is always present and must **not** be listed; `potential_exponents` holds only the exponentials.
* The listed values are multiplied by the engine's Z-based length scale, $1.12956\,Z^{1/3}$, so one set can be reused across elements. To give absolute exponents (in inverse bohr), also set `potential_exponent_scale: 1.0`; any other positive value replaces the Z-based scale by that multiplier.
* Between 2 and 19 distinct, positive values are accepted. Starting weights are uniform; every coefficient is refit from the first SCF cycle.
* The selection applies to the named element only (all of its basis variants), and it never alters the built-in library.

!!! note "Which set to use"
    The default set is unchanged. How to choose an exponent set is not settled: in studies on first-row atoms the default fits the atomic screening function noticeably worse than a Z-scaled even-tempered set, but a better fit did not by itself make the SCF converge (see [Model Potentials & Screening Fits](https://jacks9.github.io/phatpsy2/science/model_potentials/)). Report the exponent set together with any result that uses a non-default one.

### Localized VB & Active-Site Embedding (`method: localized_vb`)

By default (`control.method: phatpsy_scf`), decks execute the historical single-center embedded-atom UHF SCF solver (`spin_unrestricted: true`). Setting `control.method: localized_vb` (or `masked_vb`, with `spin_unrestricted: false`) switches to the variational exact-integral Localized Valence Bond / MaskedVB engine with optional active-site frozen-environment embedding:

* **`control.method` / `control.vb_wavefunction`:** Selects the variational VB wavefunction model over the active bonded orbital pairs.
* **`control.domain_mode`:** Controls per-orbital AO localization masks (ranging from strict one-center hybrids to bond-local covalent pair domains, Blyholder $\sigma/\pi$ chemisorption regimes, fully delocalized MOs, or explicit per-atom `orbital_domains`).
* **`control.integral_backend` & `control.sto_ng_primitives`:** Selects either exact numerical prolate-spheroidal / adaptive grid STO quadrature (`prolate`) or smooth Stewart `STO-KG` Gaussian expansions (`sto_ng`) enabling exact variational analytical nuclear forces for optimizations, Hessians, CI-NEB, P-RFO, and IRC paths.
* **`control.vb_orbital_specs` & `control.target_spin`:** Optional explicit orbital role and atom-support list (`role` plus localized `atoms` domain, with an optional `seed` AO coefficient vector on that domain to select a specific localized orbital diabat near electronic state crossings) and active spin-excess override (`n_alpha - n_beta`) for reaction-invariant active-space and ferromagnetic metal-plaquette partitioning across minima and spin states.
* **`control.optimize_orbitals` & `control.vb_orbital_grad_tol`:** Controls whether `MaskedVB` / `LocalizedVB` variationally optimizes orbitals within their declared domains via Riemannian projected L-BFGS (or runs exact zero-iteration CASCI over the seed orbitals when disabled or `max_cycles: 0`) and optionally overrides the projected horizontal orbital-gradient stationarity threshold. Analytical nuclear gradients require variationally stationary orbitals (`optimize_orbitals: true` with `max_cycles > 0`).
* **`control.core_embedding` & `control.environment_embedding`:** Configures active noble-gas core projection and how non-bonded spectator atoms embed the active region (including parameter-free joint $(S_{\mathcal{B}\mathcal{B}})^{-1}$ Huzinaga/PK projection, exact-backprojected closed-shell spectators enabling closed-form analytical `STO-KG` nuclear forces without CPHF, or fitted spectator model potentials).
* **Active vs. Spectator Partition (`geometry[*].active` & `geometry[*].orbital_domains`):** Atoms with `active: true` (default for non-`fixed`, non-`virtual` centers) form the exact-integral bonded region; atoms with `active: false` (or `fixed: true` spectators carrying an optional `embedded_state`) remain frozen as the environment.

!!! note "Auto-generated active-space guardrail & precedence"
    Orbital assignments follow `explicit > deck > auto` precedence: passing `vb_orbital_specs=None` preserves `control.vb_orbital_specs` in the deck, and auto-generation runs only when neither is specified. Before any CI allocation, auto-generated active spaces check their determinant count against the safety ceiling and raise an error naming the inferred `CAS(n_e,n_o)`, exact determinant count, and explicit `vb_orbital_specs` configuration (for example, the `CAS(4e,4o)` partition in `examples/EO_localized_vb.yaml`) rather than allocating multi-million-determinant FCI vectors; every run also logs the resolved active space (`CAS(n_e,n_o)`, determinant count, and `source`). See the [YAML Schema Reference](reference.md) and [CLI Reference](../cli/reference.md) for the opt-in override and ceiling keys.

See the [YAML Schema Reference](reference.md) for all allowed values and defaults.

---

## Validation & Common Errors

Calculation decks are validated on load by `phatpsy.schema.CalculationDeck`:

* **Coordinate Dimensions:** Every `xyz` entry must contain exactly 3 numerical coordinates.
* **Element Recognition:** Elements must correspond to valid entries in the periodic table and have valid basis assignments.
* **Symmetry References:** If `equivalent_to: AtomName` is specified, an atom with `id: AtomName` must exist earlier in the `geometry:` list.

---

## Format Conversion

Convert calculation decks between YAML and JSON with `phatpsy convert`:

```bash
python -m phatpsy convert n2.yaml -o n2.json
```
