# Local Pair-Domain PT2

PHATPSY 2.0 provides an opt-in, post-VB **local pair-domain second-order perturbation theory (`pair_domain_pt2`)** evaluated directly on converged localized valence-bond (`masked_vb`) wavefunctions. The production implementation (`phatpsy.pair_domain_pt2`) uses a Dyall-type zeroth-order Hamiltonian $\hat{H}_0$ with zero level shift and zero IPEA shift, chemical projected-atomic-orbital (PAO) virtual domains, Hylleraas pair-amplitude equations across all eight first-order interacting space (FOIS) excitation classes, and pure-NumPy active-space determinant algebra with **zero runtime dependency on PySCF**.

!!! note "Opt-In & Defaults-Off Guarantee"
    Pair-domain PT2 is strictly opt-in (`pt2_method: null` by default). Enabling it evaluates $\Delta E^{\text{PT2}}$ as a post-processing step on the converged localized VB wavefunction without modifying the variational VB orbitals, CI coefficients, or `total_energy`.

---

## Channel Discipline & C1 Combination Contract

In PHATPSY's correlation-remainder decomposition, the localized VB remainder has two distinct channels:

- **Channel `(A)` (2-RDM pair correlation):** Dynamic correlation across electron pairs, directly comparable to the Nesbet pair decomposition $\varepsilon_{IJ}$. **Pair-domain PT2 targets this channel**, plus non-Brillouin singles relaxation from the localized reference.
- **Channel `(B)` (1-RDM orbital-domain relaxation):** Inter-domain delocalization living in the kinetic energy $T[\mathbf{D}_{\text{VB}}]$. Unrelaxed PT2 cannot eliminate `(B)` on its own; wherever `(B)` dominates (e.g., conjugated $\pi$ systems or strongly delocalized reaction barriers), PT2 must be paired with relaxed orbital domains or compared against MC-PDFT.

!!! warning "C1 Combination Contract (Never Summed)"
    Under the C1 combination contract, **MC-PDFT (`mc_pdft_functional`) and pair-domain PT2 (`pt2_method`) are distinct opt-in alternatives and are never summed.** Enabling both in the same calculation raises an explicit validation error (`ValueError` in YAML/Python/CLI, HTTP `400` `C1_COMBINATION_CONFLICT` in the REST API).

---

## Formulation & Per-Pair Interpretability

Using the converged localized VB reference $|\Psi_0\rangle$, PHATPSY constructs a Dyall-type zeroth-order Hamiltonian $\hat{H}_0$ (exact two-electron Hamiltonian inside the active space, Fock operator in the inactive and local virtual PAO subspaces) and solves the Hylleraas pair functional across the eight FOIS excitation classes ($V^{(0)}$, $V^{(-1)}$, $V^{(-2)}$, $V^{(+1)}$, $V^{(+2)}$, $V^{(+1')}$, $V^{(-1')}$, $V^{(0')}$):

$$\Delta E^{\text{PT2}} = \sum_{I \le J} \Delta\varepsilon_{IJ}^{\text{PT2}} = \Delta E_{\text{singles}}^{\text{PT2}} + \Delta E_{\text{doubles}}^{\text{PT2}}$$

Key structural properties:

- **Zero fitted parameters and zero silent shifts:** `pt2_level_shift` defaults to `0.0` Ha; all screening and orthogonalization thresholds (`pt2_tau_pair`, `pt2_tau_weak`, `pt2_tau_orth`) are explicit recorded inputs.
- **Chemical PAO domain tiers:** `tier_0` (on-site / 1c–2c), `tier_1` (default 1-hop chemical neighbors), `tier_2` (2-hop), and `tier_full` (all virtuals, matching canonical SC-NEVPT2).
- **Smooth-PES domain modes:** `fixed_path` (default for reaction-path scans with fixed domain union) and `tapered` ($C^2$-quintic distance tapering for general geometries).
- **Per-pair interpretability:** Each pair contribution $\Delta\varepsilon_{IJ}^{\text{PT2}}$ is reported under the same pair-label keys used by the Nesbet decomposition, with singles, doubles, and inter-pair dispersion subtotals reported separately.
- **Embedded slab treatment:** For `core_embedding: exact_backprojected`, PT2 operates strictly on the active region with frozen environment spectators (zero excitations out of or into frozen spectators), preserving exact `0.0000 mHa` nulls on `Ni_bulk` and `Ni_slab`.

---

## Running Pair-Domain PT2

Pair-domain PT2 is exposed identically across YAML decks, the Python API, the CLI, and the REST API. For the complete generated list of schema fields, defaults, and CLI/API options, consult the [YAML Reference](yaml/reference.md), [CLI Reference](cli/reference.md), [REST API Reference](api/reference.md), and [Python API Reference](python/reference.md).

### YAML Calculation Deck

Set `pt2_method: pair_domain_pt2` (and optional domain/threshold controls) under `control:`:

```yaml
title: H2 DZ localized VB with local pair-domain PT2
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
  pt2_method: pair_domain_pt2
  pt2_domain_tier: tier_1
  pt2_domain_mode: fixed_path
  pt2_integral_mode: exact
  pt2_level_shift: 0.0
```

### Python API

```python
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import run_localized_vb
from phatpsy.pair_domain_pt2 import evaluate_pair_domain_pt2

deck = CalculationDeck.from_yaml("h2_pt2.yaml")
state = run_localized_vb(deck, quiet=True)

pt2 = state["pt2"]
print(pt2["e_pt2_corr_mha"], pt2["e_singles_ha"], pt2["e_doubles_ha"])
for label, val_mha in pt2["pair_energies_mha"].items():
    print(f"  {label}: {val_mha:.4f} mHa")
```

### Command Line

```bash
phatpsy vb h2_vb.yaml --pt2 pair_domain_pt2 --pt2-domain-tier tier_1 --pt2-domain-mode fixed_path --pt2-integral-mode exact --pt2-level-shift 0.0 -o h2_pt2.json
```

### REST API

Pass `pt2_method` (and optional domain/mode controls) in the JSON body of `POST /api/v1/vb`:

```json
{
  "deck": "<yaml string>",
  "input_format": "yaml",
  "pt2_method": "pair_domain_pt2",
  "pt2_domain_tier": "tier_1",
  "pt2_domain_mode": "fixed_path"
}
```

---

## Unrelaxed Pair-Domain PT2 Validation Summary

The full unrelaxed pair-domain PT2 validation matrix (`data/diagnostics/pair_domain_pt2_validation.json`, generated with `THREADS=1` by `tools/validate_pair_domain_pt2.py`) reports Column A (localized VB vs CASSCF in the same basis/active space) and Column B (total correlation / barriers / $D_e$) side by side across all five correlation-remainder blocks, plus the `two_center_only` ERI diagnostic and the masked orbital-gradient diagnostic.

### (i) Oracle Parity (`tier_full` vs PySCF NEVPT2) & Block (a) Null Gate

- **Oracle parity (test-only PySCF `NEVPT2`, `6-31G`):** `H2` `1.42e-10 Ha`, `LiH` `7.61e-11 Ha`, `HF` `2.24e-14 Ha`, `H2O` `1.60e-08 Ha`, `N2` `1.55e-08 Ha`, `CO` `1.38e-07 Ha`; max Hylleraas stationarity residual `2.78e-17`.
- **Block (a) 56-entry null gate (`tier_1`):** max $|\Delta E_{\text{PT2}}^{\text{loc}}| = 0.1861\text{ mHa}$ (`H2O DZP R=3.20`; $\le 0.0362\text{ mHa}$ on 55/56 entries) — 8.5× below the `1.5936 mHa` bar, with zero intruder spikes.
- **Column B `DZP` dissociation energies $D_e$ (VB $\to$ PT2):** `H2` `3.090 -> 3.276`, `LiH` `1.350 -> 1.542`, `HF` `3.869 -> 5.021`, `N2` `8.386 -> 8.533`, `CO` `10.200 -> 10.130`, `NO` `5.016 -> 5.528 eV`.

### (ii)–(iii) Block (b) `EO -> AA` Path, Barriers, Tier Expansion & Smooth-PES

| Quantity | DZ | DZP | Notes |
| :--- | :---: | :---: | :--- |
| Block (b) $\lvert\Delta E_{\text{PT2}}^{\text{loc}}\rvert$ (`tier_1`, mHa) | `5.00 – 12.21` | `7.71 – 14.99` | Cut ~50–67% vs bare VB (`14.3–31.0 mHa`) via non-Brillouin singles (`-10.75` to `-25.27 mHa`) |
| `EO -> TS1` barrier: bare VB / CASSCF (kcal/mol) | `17.258 / 23.926` (`-6.668`) | `33.160 / 40.290` (`-7.130`) | Standing baseline |
| `EO -> TS1` barrier: PT2_VB / PT2_CAS (kcal/mol) | `42.712 / 44.670` (`-1.958`) | `60.735 / 63.741` (`-3.006`) | DZ gap crosses `< 2.0 kcal/mol`; DZP gap reduced by `4.12 kcal/mol` |
| `EO DZP` tier convergence (`e_pt2` / `loc`, mHa) | — | `t0`: `-461.96` (`40.29`) $\to$ `t1/t2/full`: `-489.75` (`12.50`) | Monotonic; converged at `tier_1` |
| 5-point `EO -> TS1` smooth-PES (`DZ`, `max|d2|`) | `5.3629 mHa` (`fixed_path` & `tapered`) | — | Continuous; zero domain-switching kinks |
| Block (c) long-range (`R=10` Bohr) | Nonpolar `|e_int| <= 0.0062 mHa` | All 7 dimers `|disp_inter| <= 0.0234 mHa` | `Ar...HF DZ` `+0.3285 mHa` electrostatic (`disp = -0.0012 mHa`) |
| Block (e) conjugated $\pi$ $\lvert\Delta E_{\text{PT2}}^{\text{loc}}\rvert$ (`tier_1`) | `46.95` (but.), `33.87` (benz.) mHa | `79.03` (but.), `52.14` (benz.) mHa | Confirms `(B)` $\pi$ delocalization persists under unrelaxed `(A)` PT2 |

### (iv) Block (d) `NO/Ni(100)` Embedded Slab (`SZ`, `CAS(11,11)`/`CAS(8,6)`)

| Slab System | $\Delta E_{\text{VB}}^{\text{PT2}}$ (mHa) | $\lvert\Delta E_{\text{PT2}}^{\text{loc}}\rvert$ (mHa) | Nesbet Spearman $\rho$ | Single-Thread Wall Time |
| :--- | :---: | :---: | :---: | :---: |
| `Ni_bulk` | `-0.00` | `0.00` | — | `0.31 s` |
| `Ni_slab` | `-0.00` | `0.00` | — | `0.38 s` |
| `NO_mol_tilted_S3` | `-46.71` | `27.32` | `0.868` | `100.62 s` |
| `NO_eta2_precursor` | `-52.88` | `16.39` | `0.786` | `90.09 s` |
| `N_hollow_O_bridge` | `-80.05` | `17.87` | `0.796` | `90.18 s` |
| `N_bridge_O_hollow` | `-63.21` | `23.16` | `0.807` | `104.33 s` |
| `NO_mol_C4v_S3` (unrelaxed) | `-98.13` | `38.25` | `0.361` | `89.43 s` |

- Exact `0.0000 mHa` nulls are preserved on `Ni_bulk` and `Ni_slab`.
- Relaxed slab localization penalties drop by `26%–56%` relative to bare VB (`33.5–40.2 mHa`).
- **Observed gaps against design targets:** Spearman rank ordering on the four relaxed minima is `0.786–0.868` (below the `0.90` target; `0.361` on unrelaxed `NO_mol_C4v_S3`), and single-threaded pure-NumPy `CAS(11,11)` wall times are `89.4–104.3 s` (above the `<= 30 s` target).

### (v) `exact` vs `two_center_only` ERI Diagnostic

Zeroing 3-center and 4-center AO ERIs (`pt2_integral_mode: two_center_only`) breaks Fock/virtual stability on polyatomics (`EO DZ`: `-5956.68` vs `-323.08 mHa` exact; `EO DZP`: `-33626.74` vs `-489.75 mHa` exact; `TS1 DZ`: `-4445.89` vs `-282.52 mHa` exact). Exact active-region 3c/4c ERIs are required for `tier_1` polyatomic PT2.

### (vi) Masked Orbital-Gradient Diagnostic (Reassessment Input)

| System | Basis | Horizontal Dirs | $\|g_{\text{PT2}}^{\mathcal{M}}\|_2$ | $\|g_{\text{PT2}}^{\mathcal{M}}\|/\|g_{\text{VB}}^{\mathcal{M}}\|$ | $\Delta E_{\text{1-step}}$ (mHa) | Safeguard Triggered |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EO` | `DZ` | `178/178` | `2.72e-01` | `1.35e+05` | `-28.0242` | `False` |
| `EO` | `DZP` | `319/319` | `3.00e-01` | `1.00e+05` | `-27.0925` | `False` |
| `TS1` | `DZ` | `178/178` | `2.47e-01` | `1.19e+05` | `-24.0411` | `False` |
| `TS1` | `DZP` | `319/319` | `2.74e-01` | `1.16e+05` | `-23.8366` | `False` |
| `butadiene` | `DZ` | `117/117` | `2.13e-01` | `1.05e+05` | `-25.4917` | `False` |
| `NO_mol_tilted_S3` | `SZ` | `8/115` | `6.11e+02` | `6.11e+14` | `+0.0000` | `True` |

On `EO -> TS1`, a single masked trust-region step shifts the barrier by `+3.98 mHa` (`+2.50 kcal/mol`, `DZ`) and `+3.26 mHa` (`+2.04 kcal/mol`, `DZP`), while on `NO_mol_tilted_S3` the trust-region safeguard rejected steps due to stiff slab curvature (`||g|| = 6.11e+02`). These measurements motivate comparing iterative orbital feedback (OO-PT2, below), orbital-optimized MC-PDFT, and semi-delocalized breathing-orbital approaches (SD-BOVB).

---

## OO-PT2: Iterative Masked Orbital Feedback

OO-PT2 provides an opt-in **iterative masked orbital feedback (`pt2_orbital_feedback: true`)** mode that relaxes the localized VB reference orbitals strictly inside their domain masks $\mathcal{M}$ using the exact reverse-mode analytic OO-PT2 orbital gradient + active CI Z-vector (`phatpsy.pair_domain_pt2_grad`) and the shared zero-PySCF masked Riemannian trust-region optimizer (`phatpsy.masked_trust_region`, using the gauge-invariant spectral block-Fock preconditioner `diag_hess_blocks`).

- **Opt-in & defaults-off guarantee:** `pt2_orbital_feedback` defaults to `false` (bit-identical to unrelaxed pair-domain PT2); `pt2_method: null` remains bit-identical to baseline `MaskedVB`. Combination contract C1 (`mc_pdft_functional` + `pt2_method` mutually exclusive) is unchanged.
- **Explicit recorded safeguards:** Zero silent level shifts (`pt2_level_shift: 0.0`), denominator floor guard (`pt2_denom_min: 0.05 Ha`), amplitude ceiling (`pt2_t_max: 0.25`), anti-collapse reference rise ceiling (`pt2_max_ref_rise_ha: 0.05 Ha`), CI root-overlap tracking (`>= 0.70`), and interpretability max orbital rotation guard (`pt2_max_orb_rotation_rad: 0.50 rad`). Zero mask leakage is guaranteed by construction.
- **CLI example:**

```bash
phatpsy vb examples/EO_localized_vb.yaml --pt2 pair_domain_pt2 --pt2-orbital-feedback --pt2-opt-max-iter 25 --pt2-trust-radius 0.10 --pt2-denom-min 0.05 --pt2-max-ref-rise 0.05 --pt2-max-orb-rotation 0.50 -o eo_oo_pt2.json
```

### OO-PT2 Four-Way Comparison (`THREADS=1`)

All OO-PT2 values are recomputed directly from the OO-PT2 validation dataset (`data/diagnostics/pair_domain_pt2_stage3c_validation.json`, generated by `tools/validate_pair_domain_pt2_stage3c.py`, `THREADS=1`).

| Metric | Bare VB | Unrelaxed MC-PDFT (`tPBE`) | Unrelaxed PT2 (`tier_1`) | OO-PT2 (`tier_1`) |
| :--- | :---: | :---: | :---: | :---: |
| Analytic vs FD gradient max error | — | — | — | `1.80e-10 – 1.19e-08 Ha` (4/4 `<= 1e-7`) |
| Tight-CASCI NEVPT2 oracle parity (`6-31G`) | — | — | `2.2e-14 – 1.38e-07 Ha` | `3.5e-17 – 1.37e-14 Ha` (`H2,LiH,HF,H2O`); `2.16e-08` (`CO`), `1.62e-07` (`N2`, deg. $\pi$) |
| `EO -> TS1` `DZ` barrier (Col. B / Col. A gap, kcal/mol) | `17.26` (`-6.67`) | `46.20` (`-5.99`) | `42.71` (`-1.96`) | **`43.50` (`-1.17`)** (`rot <= 0.127 rad`) |
| `EO -> TS1` `DZP` barrier (Col. B / Col. A gap, kcal/mol) | `33.16` (`-7.13`) | `59.4` (`-7.07`) | `60.74` (`-3.01`) | **`62.10` (`-1.64`)** (`rot <= 0.107 rad`, crosses `< 2.0` both bases) |
| 5-point `EO -> TS1` smooth-PES (`DZ`, `max|d2|`) | — | — | `5.36 mHa` | `25.64 mHa` (continuous, `fixed_path` = `tapered`) |
| Block (d) `Ni_bulk` / `Ni_slab` nulls (mHa) | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.000000 / 0.000009` |
| `NO_mol_tilted_S3` (`SZ`) $\lvert\Delta E_{\text{loc}}\rvert$ / Spearman $\rho$ | `36.5 mHa` | `55.9 mHa` | `27.32 mHa` / `0.868` | **`16.08 mHa` / `0.875`** (proof-of-fix: `81/81` dirs, `||g||=0.146 Ha`, `ΔE_1step=-6.37 mHa`) |
| `NO/Ni(100)` `CAS(11,11)` single-eval wall time | — | `~6 s` | `89.4 – 104.3 s` | `53.8 – 66.6 s` (Fortran `fci_kernel`; `large_cas_fast_koopmans` explicit opt-in) |
| Block (e) `butadiene` `DZ/DZP` $\lvert\Delta E_{\text{loc}}\rvert$ (mHa) | `62.7 / 78.6` | `38.2 / 48.0` | `46.95 / 79.03` | **`18.64 / 21.64`** (`rot <= 0.087 rad`, `mask_leakage = 0.0`) |
| Block (e) `benzene` `DZ/DZP` $\lvert\Delta E_{\text{loc}}\rvert$ (mHa) | `81.9 / 97.6` | `46.6 / 54.4` | `33.87 / 52.14` | `48.20 / 81.32` (`rot <= 0.067 rad`, `stop = ref_rise_guard`) |
| Interpretability drift (Block (b) `top3_jaccard` / `mask_leakage`) | — | Spatial $R(\mathbf{r})$ | Exact pairs | `1.00` / `0.0` (zero leakage) |

---

## Dynamic-Correlation Energy Decomposition (EDA)

When `pt2_method` (unrelaxed or OO-PT2) is enabled, `run_localized_vb(deck)` attaches `state["energy_decomposition"]` via `decompose_corrected_vb_energy` (`phatpsy.energy_decomposition`), also accessible via `tools/decompose_total_energy.py` and `POST /api/v1/decompose`:

- **Exact sum-rule closure (`<= 1e-8 Ha`):** $E_{\text{total}}^{\text{PT2}} = E_{\text{VB}}^{(0)} + \Delta E_{\text{ref}} + \sum_{I \le J} \Delta\varepsilon_{IJ}^{\text{PT2}}$, with `singles_vs_doubles` (`e_singles_ha + e_doubles_ha == e_pt2_corr_ha`) and per-pair Nesbet labels (`pair_energies_ha`).

*For design notes and validation history, see [Developer Notes & Provenance](../development/provenance.md).*
- **Localization price & `(A)`/`(B)` attribution:** Reports signed localization price vs. unrelaxed CAS when provided and preserves `(A)`/`(B)` channel attribution with explicit `unattributed_remainder_ha` labeling.
- **Bare VB unchanged:** When no dynamic correlation is requested, `energy_decomposition` is omitted and bare VB outputs remain bit-identical.

