# Multiconfiguration Pair-Density Functional Theory (MC-PDFT)

PHATPSY 2.0 provides an opt-in, post-VB **Multiconfiguration Pair-Density Functional Theory (MC-PDFT)** energy evaluation (`tPBE` and `ftPBE`) evaluated directly on converged localized valence-bond (`masked_vb`) wavefunctions. The production MC-PDFT path (`phatpsy.mc_pdft`) is self-contained in NumPy/SciPy (pure-NumPy spin-polarized PBE kernel, internal Becke-partitioned Treutler–Ahlrichs × Lebedev molecular grid, and a basis-agnostic AO evaluator interface), with zero runtime dependency on external DFT libraries.

!!! note "Opt-In & Defaults-Off Guarantee"
    MC-PDFT is strictly opt-in (`mc_pdft_functional: null` by default). Enabling it evaluates $E_{\text{PDFT}}$ as a post-processing step on the converged localized VB 1-RDM and 2-RDM without modifying the variational VB orbitals, CI coefficients, or `total_energy`.

---

## Energy Expression & No-Double-Counting Contract

For a converged localized VB wavefunction $|\Psi_{\text{VB}}\rangle$ with 1-RDM $\mathbf{D}$ and 2-RDM $\mathbf{d}$, MC-PDFT replaces the full wavefunction electron-electron exchange-correlation energy with an on-top pair-density functional $E_{\text{ot}}[\rho, \Pi]$:

$$E_{\text{PDFT}}[\Psi_{\text{VB}}] = V_{\text{nn}} + \mathrm{Tr}(\mathbf{h}\mathbf{D}) + \tfrac{1}{2}\mathrm{Tr}(\mathbf{J}[\mathbf{D}]\mathbf{D}) + E_{\text{ot}}[\rho, \Pi]$$

The on-top ratio $R(\mathbf{r}) = 4\Pi(\mathbf{r}) / \rho(\mathbf{r})^2$ maps the multiconfigurational pair density $\Pi(\mathbf{r})$ onto effective spin densities $(\tilde{\rho}_\alpha, \tilde{\rho}_\beta)$ evaluated by the spin-polarized PBE kernel:

- **`tpbe`** (translated PBE, Li Manni et al., *JCTC* 2014): piecewise translation with $\tilde{\zeta} = \sqrt{1 - R}$ for $R \le 1$ and $\tilde{\zeta} = 0$ for $R > 1$.
- **`ftpbe`** (fully-translated PBE, Carlson et al., *JCTC* 2015): smooth $C^2$ quintic interpolation over $R \in [0.90, 1.15]$ including $\nabla\Pi$ terms.

Zero empirical or fitted parameters are introduced, and no silent dispersion correction is added.

---

## Running MC-PDFT

MC-PDFT is exposed identically across YAML decks, the Python API, the CLI, and the REST API. For the full generated list of schema fields, defaults, and CLI/API options, consult the [YAML Reference](yaml/reference.md), [CLI Reference](cli/reference.md), [REST API Reference](api/reference.md), and [Python API Reference](python/reference.md).

### YAML Calculation Deck

Set `mc_pdft_functional` (and optionally grid or slab controls) under `control:`:

```yaml
title: H2 DZ localized VB with tPBE MC-PDFT
basis: DZ
geometry:
  - element: H
    id: H1
    xyz: [0.0, 0.0, -0.7005]
    spin: up
  - element: H
    id: H2
    xyz: [0.0, 0.0, 0.7005]
    spin: down
control:
  method: masked_vb
  integral_backend: sto_ng
  core_embedding: all_electron
  mc_pdft_functional: tpbe
  mc_pdft_grid_level: 3
```

### Python API

```python
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import run_localized_vb
from phatpsy.mc_pdft import compute_mc_pdft_spatial_grids

deck = CalculationDeck.from_yaml("h2_mc_pdft.yaml")
state = run_localized_vb(deck, quiet=True)

pdft = state["mc_pdft"]
print(pdft["functional"], pdft["energy_ha"], pdft["e_ot_ha"])

# Optional 3D Gaussian .cube export of R(r) and rho(r) * eps_ot(r)
grids = compute_mc_pdft_spatial_grids(
    state._mc_pdft_wf,
    functional=pdft["functional"],
    spacing=0.25,
)
grids["ontop_ratio"].to_cube("h2_ontop_ratio.cube")
grids["ontop_energy_density"].to_cube("h2_ontop_energy_density.cube")
```

### Command Line

```bash
phatpsy vb h2_vb.yaml --mc-pdft tpbe --mc-pdft-grid-level 4 --mc-pdft-cube-prefix h2_pdft -o h2_pdft.json
```

### REST API

Pass `mc_pdft_functional` (and optional grid/slab fields) in the JSON body of `POST /api/v1/vb`:

```json
{
  "deck": "<yaml string>",
  "input_format": "yaml",
  "mc_pdft_functional": "tpbe",
  "mc_pdft_grid_level": 3
}
```

---

## Embedded Slab Modes (Option S1 vs Option S2)

For embedded active-site calculations (`core_embedding: exact_backprojected`, such as `NO/Ni(100)`), two non-double-counting slab treatments are implemented:

- **`s1` (Full-Cluster Bare-Nucleus MC-PDFT):** Evaluates $E_{\text{ot}}[\rho_{\text{tot}}, \Pi_{\text{tot}}]$ on the combined active + frozen-environment density over the full cluster.
- **`s2` (Frozen-Density Embedding $\Delta E_{\text{ot}}$):** Evaluates $E_{\text{PDFT}} = E_{\text{VB,env}} + T_{\text{act}} + V_{\text{ne,act}} + E_{\text{J,act}} + E_{\text{xc,env}}^{\text{HF}} + (E_{\text{ot}}[\rho_{\text{tot}}, \Pi_{\text{tot}}] - E_{\text{ot}}[\rho_{\text{env}}, \Pi_{\text{env}}])$.

When `mc_pdft_slab_mode` is omitted on an embedded slab deck, PHATPSY evaluates **both** `s1` and `s2` and returns both under `state["mc_pdft"]` so neither treatment is silently preferred.

### Out-of-Core ERI Storage for Large Active Regions

For large embedded or active regions where the dense four-index ERI tensor and its $J$/$K$ views exceed the memory budget (for example `DZ` `NO/Ni(100)` slabs), `ControlConfig.eri_storage` (`auto`, `memory`, or `memmap`), `ControlConfig.eri_memory_limit_mb`, and `ControlConfig.scratch_dir` control disk-backed `s4` `memmap` streaming via `phatpsy.eri_storage` with deterministic scratch cleanup. When integrals fit inside `eri_memory_limit_mb` (or when `eri_storage: memory`), execution stays 100% in memory with zero scratch files. See the [YAML Reference](yaml/reference.md), [CLI Reference](cli/reference.md), and [REST API Reference](api/reference.md) for exact field defaults and flags.

---

## Spatial Interpretability

MC-PDFT is a **real-space** functional of $\rho(\mathbf{r})$ and $\Pi(\mathbf{r})$: it provides 3D spatial diagnostic maps — the on-top pair-density ratio $R(\mathbf{r})$ (approaching $1$ in closed-shell paired regions and $0$ in unpaired/diradicaloid regions) and the on-top energy density $\rho(\mathbf{r})\,\varepsilon_{\text{ot}}(\mathbf{r})$ — exportable to Gaussian `.cube` files via `--mc-pdft-cube-prefix` or `compute_mc_pdft_spatial_grids()`.

!!! info "Interpretability Distinction"
    MC-PDFT yields **spatial** (real-space $\mathbf{r}$) diagnostics rather than per-bond/per-pair structural energy decompositions (which require wavefunction perturbation theory such as pair-domain PT2).

---

## Unrelaxed MC-PDFT Validation Summary

The full unrelaxed MC-PDFT validation matrix (`data/diagnostics/mc_pdft_validation.json`, `THREADS=1`, locked `grid_level=4`, `nwchem_prune`, `treutler`) evaluates `tPBE` and `ftPBE` across all five correlation-remainder blocks against the PySCF CASSCF oracle in the identical STO-6G basis.

### Reassessment Summary Table (Blocks (a)–(e), `grid_level=4`)

| Block | Systems | Channel | Column A: `\|ΔE_PDFT^loc\|` (`tPBE` / `ftPBE`, mHa) | Column B: Out-of-Active-Space Dynamic Correlation | Key Takeaway |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **(a) Diatomics** | 56 | Null | Max `0.1526` / `0.1675` (`<= 1.5936` pass) | `DZP` $D_e$: `N2` `8.39 → 9.48/9.68`, `CO` `10.20 → 10.79/10.75`, `NO` `5.02 → 6.58/6.58 eV` | Null holds 10× below bar; large $D_e$ recovery |
| **(b) EO → AA** | 10 | `(B)` | `17.00–37.21` / `16.93–36.94`; `EO→TS1` gap `-5.99/-7.07` (`tPBE`), `-5.97/-7.20 kcal/mol` (`ftPBE`) | `DZP` `EO→TS1` barrier: bare VB `33.16` → `59.40` (`tPBE`) / `57.85 kcal/mol` (`ftPBE`) | Non-self-consistent MC-PDFT does **not** remove `(B)` 1-RDM $T[\mathbf{D}_{\text{VB}}]$ penalty; strong out-of-active-space barrier shift |
| **(c) Weak Pairs** | 28 | `(A)` + `(B)` | Short-range max `31.48` / `30.06`; long-range nonpolar `<= 0.011` (`tPBE`) / `<= 0.010` (`ftPBE`) | Long-range nonpolar size consistency `<= 0.031 mHa`; polar electrostatics `<= 0.65 mHa` | Clean long-range size consistency; short-range Pauli-repulsion localization gap remains |
| **(d) Embedded Slabs** | 7 | `(B)` + env | `Ni_bulk`/`Ni_slab` nulls `0.0000`; `NO/Ni(100)` `55.86–72.55` / `53.99–71.69` | Relative `NO/Ni(100)` shifts `-0.187` to `-0.454 eV` vs `CASSCF`-PDFT | Exact nulls on `Ni_bulk`/`Ni_slab`; S1 and S2 match to `<= 0.002 eV` on relative energies |
| **(e) Conjugated $\pi$** | 4 | `(B)` | `butadiene` `31.08`/`39.18`, `benzene` `50.36`/`61.22` (`ftPBE` within `0.29 mHa`) | Consistent with `(B)` 1-RDM localization penalty | Confirms `(B)` channel persists under non-self-consistent MC-PDFT |

### Embedded Slab Comparison: Option S1 vs Option S2 (`NO/Ni(100)`, `grid_level=4`, `THREADS=1`)

| Slab Geometry | `\|ΔE_PDFT^loc\|` S1 / S2 (`tPBE`, mHa) | `ΔE_rel` S1 / S2 (`tPBE`, eV) | `ΔE_rel` S1 / S2 (`ftPBE`, eV) | `E(S1) - E(S2)` (`tPBE` / `ftPBE`, eV) | Wall Time S1 / S2 (`tPBE`, s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ni_bulk` (null) | `0.0000` / `0.0000` | — | — | `-279.418` / `-354.799` | `22.3` / `39.7` |
| `Ni_slab` (null) | `0.0000` / `0.0000` | — | — | `-348.691` / `-442.014` | `328.3` / `60.0` |
| `NO_mol_tilted_S3` (ref) | `72.5522` / `72.5522` | `0.000` / `0.000` | `0.000` / `0.000` | `-256.228` / `-329.981` | `29.5` / `50.6` |
| `NO_eta2_precursor` | `59.1407` / `59.1407` | `-6.062` / `-6.061` | `-6.100` / `-6.100` | `-256.228` / `-329.981` | `24.2` / `46.9` |
| `N_hollow_O_bridge` | `59.3950` / `59.3950` | `-9.946` / `-9.945` | `-10.002` / `-10.000` | `-256.229` / `-329.982` | `31.6` / `56.6` |
| `N_bridge_O_hollow` | `65.6748` / `65.6748` | `-7.903` / `-7.902` | `-8.045` / `-8.044` | `-256.229` / `-329.982` | `28.8` / `54.5` |
| `NO_mol_C4v_S3` | `55.8617` / `55.8617` | `-7.112` / `-7.112` | `-7.128` / `-7.128` | `-256.227` / `-329.980` | `27.1` / `47.2` |

Both treatments give **identical** Column A `|ΔE_PDFT^loc|` (`0.0000 mHa` difference) and agree to **`<= 0.002 eV`** on all relative adsorption/dissociation energies across `NO/Ni(100)`, with S1 running ~2× faster per geometry.

---

## Orbital-Optimized MC-PDFT (OO-MC-PDFT)

Enabling `mc_pdft_optimize_orbitals: true` (opt-in; `false` by default) relaxes the localized VB reference orbitals against $E_{\text{MC-PDFT}}$ strictly inside their fixed `MaskedVB` orbital domain masks using exact analytic Variant O1 orbital gradients + Handy–Schaefer active CI Z-vector response (`phatpsy.mc_pdft`), `lbfgs_pdft_fock` preconditioned Riemannian trust-region optimization (`phatpsy.masked_trust_region`), and frozen-environment Option S1 slab decomposition (Option J1). For the full generated list of configuration fields, CLI flags, and defaults, see the [YAML Reference](yaml/reference.md), [CLI Reference](cli/reference.md), [REST API Reference](api/reference.md), and [Python API Reference](python/reference.md).

### Approved Relaxation Defaults

When `mc_pdft_optimize_orbitals: true` (and in direct calls to `optimize_mc_pdft_orbitals` / `build_frozen_slab_pdft_context`), PHATPSY applies the validated defaults:

- **Preconditioned L-BFGS optimizer (`lbfgs_pdft_fock`):** Sphere-transported Riemannian L-BFGS (`lbfgs_memory = 8`) with gauge-invariant spectral block-Fock preconditioning (`diag_hess_blocks`, `diag_hess_mode = "pdft_fock"`) and Fletcher trust-region bounds (`trust_radius = 0.10`, `trust_radius_min = 1e-4`, `trust_radius_max = 0.25` rad, `max_iter = 60`). Preconditioning resolves the ~`53–55 Ha/rad^2` core/polar curvature stiffness and reaches `||g||_2 < 0.05` in `13` iterations on both `EO DZ` and `TS1 DZ`.
- **Stability & root safeguards:** Anti-collapse CAS reference energy rise ceiling `0.25 Ha` (`max_ref_rise_ha = 0.25`), active CI root-flip overlap floor `0.70` (`min_ci_overlap = 0.70`), and orbital rotation interpretability ceiling `0.50 rad` (`max_orb_rotation_rad = 0.50`).
- **Bit-exact caching & guard acceleration:** Fixed-geometry AO/gradient quadrature caching (`cache_ao_grid = true`, capped at `1024 MB`) and skipping trial on-top grid evaluations once a CAS reference-rise or root-flip guard rejects a step (`skip_trial_grid_on_guard = true`) are enabled by default. Both options can be disabled via YAML, CLI (`--no-mc-pdft-cache-ao-grid`, `--no-mc-pdft-skip-trial-grid-on-guard`), or REST API.
- **Track A symmetric FCI / Davidson acceleration:** Active CASCI and CI Z-vector solves execute the symmetric $p \ge q$-packed Fortran 2018 kernel (`fci_apply_h_act_sym` + persistent workspace) with warm-start Ritz recycling (`k = 6`) across orbital iterations and adaptive CI/Z-vector tolerances that tighten to `1e-12` at convergence. Deterministic serial execution (`fci_n_threads = 1`) is the default; OpenMP parallelism over orbital-pair and determinant panels is opt-in via `fci_n_threads > 1` (YAML, CLI `--fci-n-threads`, or REST API) while remaining thread-count invariant (`<= 1e-12 Ha`).

!!! info "Interpretability Role of the Orbital Rotation Guard (0.50 rad)"
    The `0.50 rad` (`~28.6°`) orbital rotation guard is an intentional **chemical-interpretability boundary**, not a convergence failure. Functional-driven GGA relaxation would otherwise keep rotating localized VB orbitals past chemically meaningful atomic/bond domains toward delocalized Kohn–Sham-like orbitals. When a localized domain hits the `0.50 rad` sphere around the variational VB reference ($x_{\text{VB}}$), the optimizer halts cleanly with `stop_category: "safeguard_stop"` and `stop_reason: "interpretability_rotation_guard"` and reports exact final gradient norms, zero mask leakage (`mask_leakage = 0.0`), and orbital/population drift metrics alongside `EO → TS1` energetics.

!!! note "Contract & Defaults-Off Guarantee"
    - **`mc_pdft_optimize_orbitals: false` (default):** Bit-identical (`0.0` Ha diff) to unrelaxed post-VB MC-PDFT.
    - **Primary OO functional:** `ftpbe` ($C^2$-smooth across $R = 1$); `tpbe` uses explicit $\tilde{\zeta}$-floor clamping and is diagnostic only.
    - **Option C1 unchanged:** OO-MC-PDFT cannot be enabled together with `pt2_method`.

### CLI & Python Examples

```bash
phatpsy vb h2_vb.yaml --mc-pdft ftpbe --mc-pdft-optimize-orbitals -o h2_oo_pdft.json
```

```python
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import run_localized_vb

deck = CalculationDeck.from_yaml("h2_mc_pdft.yaml")
deck.control.mc_pdft_functional = "ftpbe"
deck.control.mc_pdft_optimize_orbitals = True
state = run_localized_vb(deck, quiet=True)
oo = state["mc_pdft"]["orbital_optimization"]
print(oo["stop_reason"], oo["delta_e_oo_mha"], oo["drift_metrics"]["mask_leakage"])
```

### Step B & Approved Defaults Validation (`THREADS=1`, `grid_level=4`, `ftPBE`)

Measured in `data/diagnostics/oo_mc_pdft_step_b.json` (Step B) and `data/diagnostics/oo_mc_pdft_defaults.json` (Block (b) `DZ` under live approved defaults):

| Benchmark / Metric | Unrelaxed MC-PDFT | OO-`ftPBE` (`VB` vs Unrel. / vs `OO-CAS`) | Key Observation |
| :--- | :---: | :---: | :--- |
| **Block (b) `\|ΔE_loc\|` (`EO→AA` `DZ`, mHa)** | `16.93–32.32` | `+2.91` to `+17.04` / **`+22.55` to `+42.98`** *(headline)* | `EO`/`TS1` reach `\|\|g\|\|_2 < 0.05` in `13`/`13` iters; all 5 VB runs halt cleanly at `interpretability_rotation_guard` (`0.500 rad`, `mask_leakage = 0.0`) |
| **Block (b) `\|ΔE_loc\|` (`EO→AA` `DZP`, mHa)** *(Step B)* | `23.56–36.94` | `2.90–13.43` / `30.25–45.72` | Same-level localization gap widens slightly under GGA relaxation |
| **`EO → TS1` `DZ` barrier (Col. B / Col. A gap, kcal/mol)** | `44.57` (`-5.96`) | `46.31` (`-4.23` vs unrel. / **`-6.18`** vs `OO-CAS`) | Both `OO-ftPBE(VB)` (`46.31`) and `OO-CAS-ftPBE` (`52.49`) shift upward; Column A barrier gap remains outside `< 2.0 kcal/mol` |
| **`EO → TS1` `DZP` barrier (Col. B / Col. A gap, kcal/mol)** *(Step B)* | `57.85` (`-7.20`) | `60.87` (`-6.58` vs OO-CAS) | `EO` relaxes more than `TS1` (`-25.48` vs `-20.66 mHa`), shifting barrier up |
| **Block (e) `butadiene` / `benzene` `DZ` (mHa)** *(Step B)* | `31.29` / `50.65` | `+14.81` / `+31.67` / `+33.56` / `+68.01` | `benzene DZ` converges cleanly (`23` iters, `rot=0.033`); zero mask leakage |
| **Block (d) `NO_mol_tilted_S3` (`SZ` S1)** *(Step B / Ref.)* | `71.69 mHa` (`264 s` Step A grad) | `dE_OO=-34.08 mHa` (`-25%` wall with AO cache + guard skip) | `mask_leakage=0.0`, halted at `root_flip_guard` (`ci_ov < 0.70`) |

---

## 1-Hop Semi-Delocalized Mask Mode (`mask_hops`)

Following the 1-hop SD-VB diagnostic (`data/diagnostics/sd_vb_1hop_diagnostic.json`), `ControlConfig.mask_hops` (CLI `--mask-hops`, REST `mask_hops`) controls orbital domain expansion across bonded neighbor atoms:

- **Automatic mode-based default (`mask_hops: null`):**
  - Resolves to **`1`** (1-hop bonded neighbors, keeping `1s` core shells strictly atomic) for production OO-MC-PDFT (`mc_pdft_optimize_orbitals: true`).
  - Resolves to **`0`** (strict bond-local masks, bit-identical to prior baselines) everywhere else — bare `MaskedVB`, unrelaxed MC-PDFT, unrelaxed pair-domain PT2, and OO-PT2.
  - Set `mask_hops: 0` explicitly to force strict masks under OO-MC-PDFT.
- **OO-PT2 pairing restriction:** Pairing `mask_hops: 1` with `pt2_orbital_feedback: true` raises a `ValueError` (HTTP `400`, `MASK_HOPS_PT2_CONFLICT` in the REST API) because 1-hop mask expansion deepens non-variational PT2 overshoot. OO-PT2 remains strictly `mask_hops: 0` with `pt2_max_ref_rise_ha: 0.05`.
- **Tail-weight reporting:** Every 1-hop run reports gauge-invariant Löwdin neighbor-atom tail weights (`mean_tail_weight_valence`, `max_tail_weight_valence`, `mean_tail_weight_active`, `max_tail_weight_active`) in the result dictionary (`state["tail_weights"]` and `state["mc_pdft"]["orbital_optimization"]["tail_weights"]`), CLI summary, and REST response.
- **Conjugated-$\pi$ locality budget warning:** Whenever `mean_tail_weight_active > 0.15`, the run sets `conjugated_pi_delocalization_warning: true`, emits a Python `UserWarning`, and prints a CLI warning (typical of planar conjugated $\pi$ systems such as butadiene or benzene; the PPP $\pi$ track remains parked).

For the full schema and CLI/REST field specifications, see the [YAML Reference](yaml/reference.md), [CLI Reference](cli/reference.md), [REST API Reference](api/reference.md), and [Python API Reference](python/reference.md).

```bash
# Run on a bundled localized-VB deck (or use examples/H2O_localized_vb.yaml for water)
phatpsy vb examples/EO_localized_vb.yaml --mc-pdft ftpbe --mc-pdft-optimize-orbitals --mask-hops 1 -o eo_1hop.json
```

---

## Dynamic-Correlation Energy Decomposition (EDA)

When MC-PDFT or OO-MC-PDFT is enabled, `run_localized_vb(deck)` attaches a sum-rule-verified (`<= 1e-8 Ha`) breakdown under `state["energy_decomposition"]` via `decompose_corrected_vb_energy` (`phatpsy.energy_decomposition`), also exposed through `tools/decompose_total_energy.py` and `POST /api/v1/decompose`:

- **Classical vs. on-top XC split:** $E_{\text{total}} = (V_{nn} + E_{1e} + E_J) + E_{\text{ot}}[\rho, \Pi]$, with `e_ot_by_atom_ha` partitioning $E_{\text{ot}}$ over Becke atomic grids (plus active vs. spectator subtotals on embedded slabs).
- **Localization price & tail weights:** Reports signed localization prices vs. unrelaxed CAS and vs. OO-CAS when supplied, alongside 1-hop Löwdin valence/active tail weights (`mask_hops: 1`).
- **`(A)`/`(B)` channel attribution:** Preserved where supplied from the remainder machinery; any unattributed residual is labeled explicitly as `unattributed_remainder_ha`.
- **Defaults-off invariant:** Bare VB runs without dynamic correlation omit `energy_decomposition` and remain bit-identical.

*For design notes and validation history, see [Developer Notes & Provenance](../development/provenance.md).*
