# Ethylene Oxide $\to$ Acetaldehyde ($\mathrm{EO} \to \mathrm{AA}$): Two-Step Diradical Isomerization

The unimolecular isomerization of ethylene oxide (oxirane, $\mathrm{EO}$) to acetaldehyde ($\mathrm{AA}$) is the polyatomic reaction-pathway showcase in PHATPSY 2.0. It proceeds in **two distinct steps** through an open-shell singlet diradical intermediate:

$$\mathrm{EO} \;\xrightarrow{\;\mathrm{TS1}\;(\text{C–O ring opening})\;}\; \mathrm{BIRAD}\;(\text{singlet diradical}) \;\xrightarrow{\;\mathrm{TS2}\;(\text{rate-determining 1,2-H shift})\;}\; \mathrm{AA}$$

Because `TS1` and `BIRAD` carry strong multireference diradical character (active natural orbital occupations $\approx [2, 1, 1, 0]$), single-reference `RHF-CCSD(T)` breaks down catastrophically on the ring-opening intermediate while localized `MaskedVB` `CAS(4e, 4o)` traces all five stationary points smoothly.

!!! warning "Barrier Approval Status & Full-`DZP` Cloud Run Status (`C2b`)"
    - **`C2b` closed for `EO`, `BIRAD`, `TS2`, and `AA`:** Full `DZP/STO-6G` stationary-point re-optimization, central harmonic Hessians (`0/0/1/0` imaginary modes; `TS2` at `-1696.88 cm^-1`), and `DZP` RRHO thermochemistry completed on GCP Cloud Run (`36` executions, `15.08` worker-hours, `~$6.30` est., recorded in `data/diagnostics/eo_to_aa_gcp_dzp_run.json`). The rate-determining barrier **`EO → TS2`** and reaction enthalpy **`EO → AA`** rest strictly on those converged, Hessian-verified `DZP` stationary points.
    - **`TS1` remains pending (not a converged `DZP` saddle):** At `DZP/STO-6G`, `TS1` encountered a two-sheet VB switching seam between steps `15` and `16` during CI-NEB-seeded `P-RFO` refinement. All `DZP` `TS1` single points below are evaluated at the attempt-2 step-15 ridge geometry (`E = -152.78141995 Ha`, `C = -0.02916`, `||F|| = 0.005063`, `C1–O1 = 4.5013 Bohr`) and are explicitly flagged `unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle` — **pending** multi-state `SA-CASSCF` / `CMS-PDFT` revisit. No `DZP` harmonic Hessian was computed for `TS1`.
    - **Approval status:** Remaining compromises (`C1` safeguard-stopped OO rungs, `C3` `CAS(4,4)` active-space truncation, `C4` `STO-6G` expansion, `C_functional` sensitivity, and `C_composite_rrho` for `SZ`/`DZ` rungs) remain **pending** approval.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **EO → AA Stepwise Isomerization (Localized VB CAS(4e,4o))** under **Tutorial Examples** in the **1. Deck Editor** dropdown, select a named preset (`lvb_dz`, `mc_pdft_dzp`, `oo_mc_pdft_1hop`, or `pt2_dzp` — showing the exact YAML diff), and run on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Canonical `EO`, `BIRAD`, `TS2`, `AA` decks (`DZP` default) | `examples/EO_localized_vb.yaml`, `examples/EO_Biradical_localized_vb.yaml`, `examples/EO_to_AA_TS_localized_vb.yaml`, `examples/AA_localized_vb.yaml` |
| Canonical `TS1` deck (with `SZ` seed vectors; auto-stripped on basis change) | `examples/EO_to_Biradical_TS1_localized_vb.yaml` |
| Unified showcase ladder dataset (22 rungs + `DZP` GCP stationary points + `CAS(6,6)` & `tPBE` bounds) | `data/showcase/eo_to_aa_showcase.json` |
| Full-`DZP` GCP campaign diagnostic record (`36` executions) | `data/diagnostics/eo_to_aa_gcp_dzp_run.json` |
| Standalone showcase dataset generator & `DZP` promoter | `tools/generate_eo_to_aa_showcase.py`, `tools/refresh_eo_to_aa_dzp_showcase.py` |
| Legacy `SZ` pathway summary (5 stationary points + IRC) | `data/eo_to_aa_localized_vb/summary.json` |
| Sourced experimental benchmarks (schema 2.0, ATcT TN ver. 1.228) | `data/validation_baselines/experimental_benchmarks.json` |
| Read-first Jupyter notebooks (JupyterLite, no Pyodide) | `notebooks/04_EO_to_AA_isomerization.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=04_EO_to_AA_isomerization.ipynb)<br>`notebooks/11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb) |
| Automated dataset & console regression tests | `tests/test_eo_to_aa_showcase_dataset.py`, `tests/test_eo_to_aa_console_registration.py`, `tests/test_eo_to_aa_localized_vb.py` |

---

## Why Localized VB & 1-Hop OO-MC-PDFT Matter Here

If you are coming from MO-based methods (HF, DFT, CASSCF, NEVPT2, CCSD(T)), three features define the $\mathrm{EO} \to \mathrm{AA}$ study:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Compact reactive `CAS(4e, 4o)` inside 10 localized spectator orbitals** | $24$ electrons partition into $10$ doubly occupied `inactive` bond/core/lone-pair orbitals ($20e$, localized on non-reactive bonds) and $4$ active electrons in $4$ reactive orbitals on `{C1, C2, O1, H3}` ($36$ determinants), capturing both the C–O diradical cleavage (`TS1`, `BIRAD`) and the 1,2-H shift (`TS2`). |
| **Strict separation of `EO → TS2` (vs. expt) from `EO → TS1` (vs. same-basis ref)** | Experimental thermal kinetics measure the **rate-determining `EO → TS2` (1,2-H shift)** Arrhenius activation energy ($E_a = 57.2\text{ kcal/mol}$). Step 1 ring opening (**`EO → TS1`**) is **never** compared to experimental $57.2\text{ kcal/mol}$; it is compared strictly against same-basis `OO-CAS` / `SC-NEVPT2` references. |
| **Load-bearing 1-hop (`mask_hops=1`) & mutually exclusive correlation** | Expanding `OO-MC-PDFT` (`ftPBE`, **grid level 4**) from strict (`mask_hops=0`) to 1-hop (`mask_hops=1`) relaxes reactive orbitals onto nearest-neighbor atoms. **MC-PDFT and pair-domain PT2 are mutually exclusive alternatives and are never summed**; **`mask_hops=1` + `OO-PT2` is forbidden**. |

---

## See It: Pre-Baked Top Rungs vs. Experiment & Same-Basis References

All numbers below are read directly from `data/showcase/eo_to_aa_showcase.json`. All `DZP` rungs are evaluated on the **full `DZP/STO-6G` geometries** (`EO`, `BIRAD`, `TS2`, `AA` converged & central-Hessian-verified `0/0/1/0`; `TS1` at the unconverged attempt-2 step-15 two-sheet ridge). All `SZ` and `DZ` rungs retain the Hessian-verified `DZ/STO-6G` geometries (`0/1/0/1/0`). `BIRAD` sits strictly below `TS1` across every `DZP` PHATPSY rung, eliminating the earlier frozen-`SZ` inversion.

- **Definitions kept strictly separate:** electronic barrier $\Delta E^\ddagger$ (no ZPE) $\neq$ 298.15 K activation enthalpy $\Delta H^\ddagger_{298}$ (includes harmonic RRHO ZPE + thermal enthalpy) $\neq$ unimolecular Arrhenius activation energy $E_a(298.15\text{ K}) = \Delta H^\ddagger_{298} + RT$ ($RT = 0.592\text{ kcal/mol}$).
- **Reconciled ATcT TN ver. 1.228 reaction enthalpy:** $\Delta_r H^\circ(298.15\text{ K}) = \Delta_f H^\circ(\mathrm{AA}, -165.39 \pm 0.22) - \Delta_f H^\circ(\mathrm{EO}, -52.28 \pm 0.33) = \mathbf{-113.11 \pm 0.40\text{ kJ/mol}}$ (**$-27.03 \pm 0.10\text{ kcal/mol}$**, verified; 0 K: $-27.52 \pm 0.10\text{ kcal/mol}$, Ruscic et al., Argonne National Laboratory).

### Headline Table — Rate-Determining `EO → TS2` & Reaction Enthalpy `EO → AA` vs. Experiment (Full `DZP/STO-6G` + `DZP` RRHO)

| Observable | Definition | `mc_pdft_dzp` (Top Converged, Grid 4) | `oo_mc_pdft_1hop_dzp` (`max_cycles_reached`, Grid 4) | `pt2_dzp` (Mutually Exclusive PT2) | Experiment / Reference | Uncertainty & Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `EO → TS2` $\Delta E^\ddagger$ (kcal/mol) | Electronic barrier (no ZPE) | $58.03$ | $51.41$ | $56.15$ | — | Electronic only (not directly comparable to $E_a$) |
| `EO → TS2` $\Delta H^\ddagger_{298}$ (kcal/mol) | 298.15 K RRHO activation enthalpy (incl. ZPE) | $53.03$ | $46.41$ | $51.15$ | — | Full `DZP` RRHO ($\Delta\text{ZPE} = -5.250$, $\Delta H_{\text{corr}} = -4.998\text{ kcal/mol}$) |
| `EO → TS2` $E_a(298\text{ K})$ (kcal/mol) | Unimolecular Arrhenius $E_a = \Delta H^\ddagger_{298} + RT$ | **$53.62$** | $47.01$ | $51.74$ | $57.2$ | No single consensus uncertainty (Mueller & Walters 1951/1954; Lifshitz 1983; range `57–59`) |
| `EO → AA` $\Delta_r H^\circ(298\text{ K})$ (kcal/mol) | Gas-phase reaction enthalpy (incl. ZPE + thermal) | $-21.36$ | $-25.23$ | **$-26.69$** | **$-27.03$** | $\pm 0.10\text{ kcal/mol}$ (**verified**, ATcT TN ver. 1.228: $-113.11 \pm 0.40\text{ kJ/mol}$) |

*(Moving from frozen `DZ` geometries to full `DZP` geometries shifted every correlated barrier and enthalpy $+2.3$ to $+4.4\text{ kcal/mol}$ toward experiment: `mc_pdft_dzp` moved from `51.04 → 53.62 kcal/mol` (`-3.58` vs. expt `57.2`), and `pt2_dzp` moved from `-30.36 → -26.69 kcal/mol` (`+0.34` vs. ATcT `-27.03 ± 0.10`).)*

### Step 1 Ring Opening (`EO → TS1` Two-Sheet Ridge) vs. Same-Basis References Only (`not_for_experiment_comparison`)

| Method (Full `DZP/STO-6G`; `TS1` = Unconverged Ridge) | Status (`stop_reason`) | `EO → TS1_ridge` $\Delta E$ (kcal/mol) | `EO → BIRAD` $\Delta E$ (kcal/mol) | `BIRAD < TS1`? |
| :--- | :--- | ---: | ---: | :---: |
| `lvb_dzp` (`bond_local`) | converged (`4/5` geom; `TS1` ridge) | $35.71$ | $34.18$ | Yes |
| `oo_cas_dzp` (`delocalized`) | converged (exact PySCF `TS2`/`AA` parity) | $57.04$ | $50.06$ | Yes |
| `mc_pdft_dzp` (`ftPBE`, grid 4) | converged | $61.44$ | $59.88$ | Yes |
| `oo_mc_pdft_strict_dzp` (`mask_hops=0`, grid 4) | **guard-stopped** (`interpretability_rotation_guard+root_flip_guard+max_iter`) | $65.98$ | $61.83$ | Yes |
| `oo_mc_pdft_1hop_dzp` (`mask_hops=1`, grid 4) | **truncated** (`max_cycles_reached` on GCP; local Accelerate cross-BLAS `max |ΔE| = 3.55e-5 Ha`) | $69.15$ | $68.38$ | Yes |
| `pt2_dzp` (pair-domain PT2) | converged | $63.82$ | $61.22$ | Yes |
| `oo_pt2_dzp` (`mask_hops=0`, pair-domain PT2) | **guard-stopped** (`ref_rise_guard`) | $65.75$ | $63.11$ | Yes |
| `pyscf_casscf_dzp` (PySCF CASSCF(4,4)) | ref converged | $51.33$ | $51.27$ | Yes |
| `pyscf_nevpt2_dzp` (PySCF SC-NEVPT2) | ref converged | $62.44$ | $61.83$ | Yes |
| `pyscf_ccsd_t_dzp` (PySCF RHF-CCSD(T)) | ref converged *(breaks down on diradical)* | $6.19^*$ | $-156.32^*$ | Yes$^*$ |

*$^*$ Single-reference `RHF-CCSD(T)` fails catastrophically on open-shell singlet diradical `TS1` (`T1 = 0.1325`) and `BIRAD` (`T1 = 0.2038`), returning `+6.19` / `-156.32 kcal/mol` in full `DZP` (`-39.68` / `-321.71 kcal/mol` in `DZ`), illustrating why multireference localized VB is essential for this pathway.*

---

### Full Methodological Ladder Summary (`data/showcase/eo_to_aa_showcase.json`)

| Rung | Basis | Status (`stop_reason`) | `TS1` $\Delta E$ | `BIRAD` $\Delta E$ | `TS2` $\Delta E$ | `TS2` $E_a(298)$ | `AA` $\Delta_r H(298)$ | Wall (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lvb_sz` | `SZ` | converged (`DZ` geom) | $23.07$ | $22.49$ | $55.74$ | $51.58$ | $-27.22$ | $21.3$ |
| `lvb_dz` | `DZ` | converged (`DZ` geom) | $17.01$ | $16.96$ | $44.81$ | $40.64$ | $-39.82$ | $61.5$ |
| `oo_cas_dz` | `DZ` | converged (`DZ` geom) | $37.50$ | $38.25$ | $60.31$ | $56.14$ | $-43.57$ | $64.3$ |
| `mc_pdft_dz` | `DZ` | converged (`DZ` geom, grid 4) | $43.07$ | $43.37$ | $55.60$ | $51.43$ | $-24.42$ | $96.8$ |
| `oo_mc_pdft_strict_dz` | `DZ` | **guard-stopped** (`interpretability_rotation_guard`) | $45.29$ | $45.75$ | $52.04$ | $47.88$ | $-23.58$ | $233.5$ |
| `oo_mc_pdft_1hop_dz` | `DZ` | **guard-stopped** (`interpretability_rotation_guard`) | $49.80$ | $50.94$ | $46.01$ | $41.84$ | $-29.77$ | $271.7$ |
| `oo_cas_mc_pdft_dz` | `DZ` | **guard-stopped** (`interpretability_rotation_guard+max_iter`) | $38.47$ | $41.78$ | $39.28$ | $35.12$ | $-32.51$ | $229.3$ |
| `pt2_dz` | `DZ` | converged (`DZ` geom) | $39.64$ | $39.76$ | $51.24$ | $47.08$ | $-34.20$ | $75.9$ |
| `oo_pt2_dz` | `DZ` | **guard-stopped** (`ref_rise_guard`) | $42.71$ | $42.88$ | $50.69$ | $46.52$ | $-31.29$ | $375.6$ |
| `lvb_dzp` | `DZP` | converged (full `DZP`; `TS1` ridge) | $35.71$ | $34.18$ | $52.73$ | $48.33$ | $-36.84$ | $13464.1^\dagger$ |
| `oo_cas_dzp` | `DZP` | converged (full `DZP`, exact PySCF `TS2`/`AA` parity) | $57.04$ | $50.06$ | $63.02$ | $58.61$ | $-38.74$ | $108.0$ |
| **`mc_pdft_dzp`** | `DZP` | **converged** (full `DZP`, grid 4) | **$61.44$** | **$59.88$** | **$58.03$** | **$53.62$** | **$-21.36$** | **$162.7$** |
| `oo_mc_pdft_strict_dzp` | `DZP` | **guard-stopped** (`interpretability_rotation_guard+root_flip_guard+max_iter`) | $65.98$ | $61.83$ | $54.79$ | $50.39$ | $-20.90$ | $736.3$ |
| `oo_mc_pdft_1hop_dzp` | `DZP` | **truncated** (`max_cycles_reached`) | $69.15$ | $68.38$ | $51.41$ | $47.01$ | $-25.23$ | $349.8$ |
| `pt2_dzp` | `DZP` | converged (full `DZP`, C1-excl.) | $63.82$ | $61.22$ | $56.15$ | $51.74$ | $-26.69$ | $145.1$ |
| `oo_pt2_dzp` | `DZP` | **guard-stopped** (`ref_rise_guard`) | $65.75$ | $63.11$ | $52.48$ | $48.08$ | $-24.20$ | $472.2$ |
| `pyscf_casscf_dz` | `DZ` | ref `max_iter` (`DZ` geom) | $41.52$ | $38.72$ | $60.31$ | $56.14$ | $-43.57$ | $20.5$ |
| `pyscf_nevpt2_dz` | `DZ` | ref `max_iter` (`DZ` geom) | $40.61$ | $39.62$ | $49.13$ | $44.96$ | $-35.92$ | $0.1$ |
| `pyscf_casscf_dzp` | `DZP` | ref converged (full `DZP`) | $51.33$ | $51.27$ | $63.02$ | $58.61$ | $-38.74$ | $63.5$ |
| `pyscf_nevpt2_dzp` | `DZP` | ref converged (full `DZP`) | $62.44$ | $61.83$ | $54.42$ | $50.01$ | $-26.83$ | $0.7$ |

*$^\dagger$ `lvb_dzp` `wall_time_s` reports the summed GCP Cloud Run geometry-optimization active wall times (`EO`, `BIRAD`, `TS2`, `AA`, plus `TS1` attempt 2), not standalone single-point wall times. Wave 3 `DZP` wall times are summed GCP Cloud Run active seconds (`OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`), except `oo_mc_pdft_strict_dzp` and PySCF `DZP` oracles run locally (`THREADS=1`).*

---

## Try It: Live Compromise Lane (`lvb_dz` / `lvb_sz`)

For interactive local exploration, run `lvb_dz` (or `lvb_sz` for a 3-second smoke check) on the canonical stationary-point decks.

!!! warning "Compromise Card — `lvb_dz` Live Lane vs. `oo_mc_pdft_1hop_dzp` Pre-Baked Best"
    - **What is dropped:** Polarization functions (`DZ` vs. `DZP`), dynamic correlation (`ftPBE` MC-PDFT, grid level 4), and 1-hop orbital optimization (`mask_hops=1`).
    - **Expected error direction & size vs. `oo_mc_pdft_1hop_dzp`:** Shifts `EO → TS2` $E_a$ by $-6.37\text{ kcal/mol}$ (`40.64` vs. `47.01 kcal/mol`) and over-stabilizes `AA` $\Delta_r H(298\text{ K})$ by $-14.59\text{ kcal/mol}$ (`-39.82` vs. `-25.23 kcal/mol`).
    - **Runtime & memory:** $\sim 10.5\text{ s}$ per `DZ` single point (`~3.2 s` at `lvb_sz`), `61.5 s` for all 5 stationary points at `lvb_dz`, $< 200\text{ MB}$ RAM (`THREADS=1`).
    - **Supported claim:** Verifies the `CAS(4e, 4o)` two-step pathway, Hessian stationary-point characters (`0/1/0/1/0`), and singlet diradical NOONs `[2, 1, 1, 0]` locally — **not** quantitative barrier heights.

Run a live `EO` single point in Python (~3 s at `lvb_sz`, ~10 s at `lvb_dz` with `THREADS=1`):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb
from phatpsy.presets import apply_preset

deck = CalculationDeck.from_yaml(
    Path("examples/EO_localized_vb.yaml").read_text(encoding="utf-8")
)
applied = apply_preset(deck, "lvb_sz", extra_overrides={"core_embedding": "all_electron"})
state = run_localized_vb(applied.deck, quiet=True)
print(
    f"EO [lvb_sz]: E = {state['total_energy']:.6f} Ha | "
    f"-V/T = {state['virial_ratio']:.4f} | "
    f"converged = {state['converged']}"
)
```

---

## Interpretability: Priced Localization (`strict` / `1-hop` / `OO-CAS`) & Tail Weights

Evaluating `OO-MC-PDFT` (`DZ/STO-6G`, `ftPBE`, grid level 4) across strict (`mask_hops=0`), 1-hop (`mask_hops=1`), and delocalized `OO-CAS` (`oo_cas_mc_pdft_dz`) directly prices localization at every stationary point:

| Stationary Point | `oo_mc_pdft_strict_dz` vs. `oo_cas_mc_pdft_dz` (mHa) | `oo_mc_pdft_1hop_dz` vs. `oo_cas_mc_pdft_dz` (mHa) |
| :--- | ---: | ---: |
| `EO` | $+18.163$ | $-13.737$ |
| `TS1` | $+29.036$ | $+4.325$ |
| `BIRAD` | $+24.479$ | $+0.854$ |
| `TS2` | $+38.491$ | $-3.026$ |
| `AA` | $+32.390$ | $-9.368$ |

- **1-hop tail weights (mean and max reported explicitly):** At `DZ`, 1-hop `OO-MC-PDFT` averages `0.100` valence tail weight across the 5 stationary points with a single-orbital peak of `0.657` on `AA` (active-orbital mean `0.0095`, max `0.0558` on `TS2`). On the full `DZP` geometries, valence tail weight averages `0.173` with a peak of `0.674` on `EO` (active-orbital mean `0.0510`, max `0.1398` on `BIRAD`). Active-orbital tails remain compact even where an inactive/valence orbital delocalizes across the strained ring.

---

## Compromises Stated & Justified (Sensitivity Bounds)

1. **`DZP` geometries (`C2b` closed for `EO`, `BIRAD`, `TS2`, `AA`; `TS1` pending):** Full `DZP/STO-6G` re-optimization and central harmonic Hessians (`0/0/1/0` imaginary modes) closed `C2b` for `EO`, `BIRAD`, `TS2`, and `AA` with `DZP` RRHO thermochemistry. `TS1` remains evaluated at the attempt-2 step-15 two-sheet switching-seam ridge estimate (`unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle`) pending multi-state `SA-CASSCF` / `CMS-PDFT` revisit.
2. **Active-space truncation (`CAS(6,6)` sensitivity check in `DZ`):** Expanding `CAS(4,4)` to `CAS(6,6)` (promoting the `C2–O1` $\sigma$ bond + virtual) shifts bare `DZ` `EO → TS1` from `17.01` to `26.10 kcal/mol` (`+9.09 kcal/mol`) and `EO → TS2` from `44.81` to `49.70 kcal/mol` (`+4.90 kcal/mol`).
3. **Functional sensitivity (`tPBE` vs. `ftPBE` at `DZ`, grid level 4):** Switching from `ftPBE` to `tPBE` shifts barriers by `+1.19` to `+1.41 kcal/mol` (`EO → TS2`: `55.60 → 56.79 kcal/mol`) and $\Delta E_{\text{rxn}}$ by `+0.12 kcal/mol` (`-24.50 → -24.38 kcal/mol`).
4. **Guard-stopped / truncated OO rungs & `TS1` basis-agnostic seed stripping:** All `OO-MC-PDFT` (`interpretability_rotation_guard`, `interpretability_rotation_guard+max_iter`, `interpretability_rotation_guard+root_flip_guard+max_iter`, `max_cycles_reached`) and `OO-PT2` (`ref_rise_guard`) rungs record `converged = False` with explicit stop reasons. Cross-BLAS parity between GCP OpenBLAS and local macOS Accelerate on `oo_mc_pdft_1hop_dzp` agrees to `max |ΔE| = 3.55e-5 Ha` (`0.022 kcal/mol`; local runs halted at `interpretability_rotation_guard` / `max_iter`). Applying a `DZ`/`DZP` preset to `examples/EO_to_Biradical_TS1_localized_vb.yaml` automatically strips its 14 `SZ`-length seed vectors so seeds regenerate basis-agnostically.

---

## Check Your Understanding

1. **Why must `EO → TS1` never be compared against the experimental $57.2\text{ kcal/mol}$ activation energy?**
   ??? note "Answer"
       Experimental gas-phase pyrolysis/shock-tube kinetics measure the **rate-determining 1,2-H shift (`EO → TS2`)**, not the initial C–O ring opening (`EO → TS1`). Comparing `EO → TS1` to $57.2\text{ kcal/mol}$ confounds two different transition states.

2. **Why does single-reference `PySCF RHF-CCSD(T)` fail on `TS1` and `BIRAD`?**
   ??? note "Answer"
       `TS1` and `BIRAD` are open-shell singlet diradicals with two singly occupied active orbitals (NOONs $\approx [2, 1, 1, 0]$). A single closed-shell RHF reference cannot describe the two-configuration singlet, causing perturbative `(T)` denominators to blow up (`+6.19` / `-156.32 kcal/mol` in full `DZP`, with `T1 = 0.1325` and `0.2038`).

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/EO.yaml` and `examples/AA.yaml` for historical reference only) is **non-variational** at covalent bond lengths and does not locate a verified transition state for `EO → AA`. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
