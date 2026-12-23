# Ethylene Oxide $\to$ Acetaldehyde ($\mathrm{EO} \to \mathrm{AA}$): Two-Step Diradical Isomerization

The unimolecular isomerization of ethylene oxide (oxirane, $\mathrm{EO}$) to acetaldehyde ($\mathrm{AA}$) is the polyatomic reaction-pathway showcase in PHATPSY 2.0. It proceeds in **two distinct steps** through an open-shell singlet diradical intermediate:

$$\mathrm{EO} \;\xrightarrow{\;\mathrm{TS1}\;(\text{C–O ring opening})\;}\; \mathrm{BIRAD}\;(\text{singlet diradical}) \;\xrightarrow{\;\mathrm{TS2}\;(\text{rate-determining 1,2-H shift})\;}\; \mathrm{AA}$$

Because `TS1` and `BIRAD` carry strong multireference diradical character (active natural orbital occupations $\approx [2, 1, 1, 0]$), single-reference `RHF-CCSD(T)` breaks down catastrophically on the ring-opening intermediate while localized `MaskedVB` `CAS(4e, 4o)` traces all five stationary points smoothly.

!!! warning "Barrier Approval Status & Pending GCP Cloud Lane"
    - **Approval status:** Compromises on `EO → AA` (safeguard-stopped OO rungs, `DZP` single points on `DZ` geometries, `CAS(4,4)` active-space truncation, `STO-6G` expansion, functional sensitivity, and composite `DZ` RRHO thermochemistry) are **pending approval**. The `EO → AA` barrier is **not** marketed as a finalized showcase prediction until approved.
    - **Pending GCP cloud lane (`C2b`):** All `DZP` rungs below are evaluated single-point on `DZ/STO-6G` `MaskedVB` `CAS(4,4)` re-optimized stationary points with composite `DZ` RRHO ZPE/thermal corrections. Full `DZP/STO-6G` stationary-point re-optimization and central Hessians (`1.5–3.0 hours` across 5 parallel stationary points on 16-vCPU GCP) are **marked pending**.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **EO → AA Stepwise Isomerization (Localized VB CAS(4e,4o))** under **Tutorial Examples** in the **1. Deck Editor** dropdown, select a named preset (`lvb_dz`, `mc_pdft_dzp`, `oo_mc_pdft_1hop`, or `pt2_dzp` — showing the exact YAML diff), and run on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Canonical `EO`, `BIRAD`, `TS2`, `AA` decks (`DZP` default) | `examples/EO_localized_vb.yaml`, `examples/EO_Biradical_localized_vb.yaml`, `examples/EO_to_AA_TS_localized_vb.yaml`, `examples/AA_localized_vb.yaml` |
| Canonical `TS1` deck (with `SZ` seed vectors; auto-stripped on basis change) | `examples/EO_to_Biradical_TS1_localized_vb.yaml` |
| Unified showcase ladder dataset (22 rungs + `CAS(6,6)` & `tPBE` bounds) | `data/showcase/eo_to_aa_showcase.json` |
| Standalone showcase dataset generator | `tools/generate_eo_to_aa_showcase.py` |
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

All numbers below are read directly from `data/showcase/eo_to_aa_showcase.json` and `data/validation_baselines/experimental_benchmarks.json`. All 5 `DZ/STO-6G` stationary points are Hessian-verified (`0/1/0/1/0` imaginary modes; `BIRAD` sits strictly below `TS1` across every `DZP` PHATPSY rung, eliminating the earlier frozen-`SZ` inversion).

- **Definitions kept strictly separate:** electronic barrier $\Delta E^\ddagger$ (no ZPE) $\neq$ 298.15 K activation enthalpy $\Delta H^\ddagger_{298}$ (includes harmonic RRHO ZPE + thermal enthalpy) $\neq$ unimolecular Arrhenius activation energy $E_a(298.15\text{ K}) = \Delta H^\ddagger_{298} + RT$ ($RT = 0.592\text{ kcal/mol}$).
- **Reconciled ATcT TN ver. 1.228 reaction enthalpy:** $\Delta_r H^\circ(298.15\text{ K}) = \Delta_f H^\circ(\mathrm{AA}, -165.39 \pm 0.22) - \Delta_f H^\circ(\mathrm{EO}, -52.28 \pm 0.33) = \mathbf{-113.11 \pm 0.40\text{ kJ/mol}}$ (**$-27.03 \pm 0.10\text{ kcal/mol}$**, verified; 0 K: $-27.52 \pm 0.10\text{ kcal/mol}$, Ruscic et al., Argonne National Laboratory).

### Headline Table — Rate-Determining `EO → TS2` & Reaction Enthalpy `EO → AA` vs. Experiment (`DZP/STO-6G` on `DZ` Geometries; `C2b`)

| Observable | Definition | `mc_pdft_dzp` (Top Converged, Grid 4) | `oo_mc_pdft_1hop_dzp` (Guard-Stopped, Grid 4) | `pt2_dzp` (Mutually Exclusive PT2) | Experiment / Reference | Uncertainty & Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `EO → TS2` $\Delta E^\ddagger$ (kcal/mol) | Electronic barrier (no ZPE) | $55.21$ | $46.98$ | $53.07$ | — | Electronic only (not directly comparable to $E_a$) |
| `EO → TS2` $\Delta H^\ddagger_{298}$ (kcal/mol) | 298.15 K RRHO activation enthalpy (incl. ZPE) | $50.45$ | $42.23$ | $48.31$ | — | Composite `DZ` RRHO ($\Delta\text{ZPE} = -5.12\text{ kcal/mol}$) |
| `EO → TS2` $E_a(298\text{ K})$ (kcal/mol) | Unimolecular Arrhenius $E_a = \Delta H^\ddagger_{298} + RT$ | **$51.04$** | $42.82$ | $48.91$ | $57.2$ | No single consensus uncertainty (Mueller & Walters 1951/1954; Lifshitz 1983; range `57–59`) |
| `EO → AA` $\Delta_r H^\circ(298\text{ K})$ (kcal/mol) | Gas-phase reaction enthalpy (incl. ZPE + thermal) | **$-24.18$** | $-29.66$ | $-30.36$ | **$-27.03$** | $\pm 0.10\text{ kcal/mol}$ (**verified**, ATcT TN ver. 1.228: $-113.11 \pm 0.40\text{ kJ/mol}$) |

### Step 1 Ring Opening (`EO → TS1`) vs. Same-Basis References Only (`not_for_experiment_comparison`)

| Method (`DZP/STO-6G` on `DZ` Geoms) | Status (`stop_reason`) | `EO → TS1` $\Delta E^\ddagger$ (kcal/mol) | `EO → BIRAD` $\Delta E$ (kcal/mol) | `BIRAD < TS1`? |
| :--- | :--- | ---: | ---: | :---: |
| `lvb_dzp` (`bond_local`) | converged | $32.08$ | $30.80$ | Yes |
| `oo_cas_dzp` (`delocalized`) | converged | $52.50$ | $50.83$ | Yes |
| `mc_pdft_dzp` (`ftPBE`, grid 4) | converged | $56.21$ | $55.19$ | Yes |
| `oo_mc_pdft_1hop_dzp` (`mask_hops=1`, grid 4) | **guard-stopped** (`interpretability_rotation_guard`) | $63.11$ | $62.08$ | Yes |
| `pt2_dzp` (pair-domain PT2) | converged | $57.75$ | $55.53$ | Yes |
| `pyscf_casscf_dzp` (PySCF CASSCF(4,4)) | ref converged | $46.26$ | $45.98$ | Yes |
| `pyscf_nevpt2_dzp` (PySCF SC-NEVPT2) | ref converged | $56.97$ | $56.55$ | Yes |
| `pyscf_ccsd_t_dzp` (PySCF RHF-CCSD(T)) | ref converged *(breaks down on diradical)* | $5.57^*$ | $117.69^*$ | No$^*$ |

*$^*$ Single-reference `RHF-CCSD(T)` fails catastrophically on open-shell singlet diradical `TS1` and `BIRAD` (`+5.57` / `+117.69 kcal/mol` in `DZP`; `-39.68` / `-321.71 kcal/mol` in `DZ`), illustrating why multireference localized VB is essential for this pathway.*

---

### Full Methodological Ladder Summary (`data/showcase/eo_to_aa_showcase.json`)

| Rung | Basis | Status (`stop_reason`) | `TS1` $\Delta E$ | `BIRAD` $\Delta E$ | `TS2` $\Delta E$ | `TS2` $E_a(298)$ | `AA` $\Delta_r H(298)$ | Wall (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lvb_sz` | `SZ` | converged | $23.07$ | $22.49$ | $55.74$ | $51.58$ | $-27.22$ | $21.3$ |
| `lvb_dz` | `DZ` | converged | $17.01$ | $16.96$ | $44.81$ | $40.64$ | $-39.82$ | $61.5$ |
| `oo_cas_dz` | `DZ` | converged | $37.50$ | $38.25$ | $60.31$ | $56.14$ | $-43.57$ | $64.3$ |
| `mc_pdft_dz` | `DZ` | converged (grid 4) | $43.07$ | $43.37$ | $55.60$ | $51.43$ | $-24.42$ | $96.8$ |
| `oo_mc_pdft_strict_dz` | `DZ` | **guard-stopped** (`interpretability_rotation_guard`) | $45.29$ | $45.75$ | $52.04$ | $47.88$ | $-23.58$ | $233.5$ |
| `oo_mc_pdft_1hop_dz` | `DZ` | **guard-stopped** (`interpretability_rotation_guard`) | $49.80$ | $50.94$ | $46.01$ | $41.84$ | $-29.77$ | $271.7$ |
| `oo_cas_mc_pdft_dz` | `DZ` | **guard-stopped** (`interpretability_rotation_guard+max_iter`) | $38.47$ | $41.78$ | $39.28$ | $35.12$ | $-32.51$ | $229.3$ |
| `pt2_dz` | `DZ` | converged | $39.64$ | $39.76$ | $51.24$ | $47.08$ | $-34.20$ | $75.9$ |
| `oo_pt2_dz` | `DZ` | **guard-stopped** (`ref_rise_guard`) | $42.71$ | $42.88$ | $50.69$ | $46.52$ | $-31.29$ | $375.6$ |
| `lvb_dzp` | `DZP` | converged (`C2b`) | $32.08$ | $30.80$ | $51.56$ | $47.40$ | $-39.08$ | $398.5$ |
| `oo_cas_dzp` | `DZP` | converged (`C2b`, exact PySCF `TS2`/`AA` parity) | $52.50$ | $50.83$ | $63.20$ | $59.04$ | $-41.92$ | $404.6$ |
| **`mc_pdft_dzp`** | `DZP` | **converged** (`C2b`, grid 4) | **$56.21$** | **$55.19$** | **$55.21$** | **$51.04$** | **$-24.18$** | **$482.0$** |
| `oo_mc_pdft_strict_dzp` | `DZP` | **guard-stopped** (`interpretability_rotation_guard+root_flip_guard+max_iter`) | $60.46$ | $57.56$ | $51.83$ | $47.66$ | $-22.74$ | $793.9$ |
| `oo_mc_pdft_1hop_dzp` | `DZP` | **guard-stopped** (`interpretability_rotation_guard`) | $63.11$ | $62.08$ | $46.98$ | $42.82$ | $-29.66$ | $1527.1$ |
| `pt2_dzp` | `DZP` | converged (`C2b`) | $57.75$ | $55.53$ | $53.07$ | $48.91$ | $-30.36$ | $540.6$ |
| `oo_pt2_dzp` | `DZP` | **guard-stopped** (`ref_rise_guard`) | $60.19$ | $57.97$ | $49.97$ | $45.80$ | $-27.35$ | $1601.3$ |
| `pyscf_casscf_dzp` | `DZP` | ref converged | $46.26$ | $45.98$ | $63.20$ | $59.04$ | $-41.92$ | $98.5$ |
| `pyscf_nevpt2_dzp` | `DZP` | ref converged | $56.97$ | $56.55$ | $57.36$ | $53.19$ | $-30.19$ | $0.6$ |

---

## Try It: Live Compromise Lane (`lvb_dz` / `lvb_sz`)

The full `DZP` 1-hop `OO-MC-PDFT` ladder takes `~25.5 min` (`1527.1 s`). For interactive exploration, run `lvb_dz` (or `lvb_sz` for a 3-second smoke check) on the canonical stationary-point decks.

!!! warning "Compromise Card — `lvb_dz` Live Lane vs. `oo_mc_pdft_1hop_dzp` Pre-Baked Best"
    - **What is dropped:** Polarization functions (`DZ` vs. `DZP`), dynamic correlation (`ftPBE` MC-PDFT, grid level 4), and 1-hop orbital optimization (`mask_hops=1`).
    - **Expected error direction & size vs. `oo_mc_pdft_1hop_dzp`:** Shifts `EO → TS2` $E_a$ by $-2.18\text{ kcal/mol}$ (`40.64` vs. `42.82 kcal/mol`) and over-stabilizes `AA` $\Delta_r H(298\text{ K})$ by $-10.16\text{ kcal/mol}$ (`-39.82` vs. `-29.66 kcal/mol`).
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

- **1-hop tail weights (mean and max reported explicitly):** At `DZ`, 1-hop `OO-MC-PDFT` averages `0.100` valence tail weight across the 5 stationary points with a single-orbital peak of `0.657` on `AA` (active-orbital mean `0.0095`, max `0.0558` on `TS2`). At `DZP`, valence tail weight averages `0.170` with a peak of `0.696` on `EO` (active-orbital mean `0.0496`, max `0.1307` on `BIRAD`). Active-orbital tails remain compact even where an inactive/valence orbital delocalizes across the strained ring.

---

## Compromises Stated & Justified (Sensitivity Bounds)

1. **`DZP` geometries (`C2b`, GCP pending):** All `DZP` rungs sit on `DZ` `MaskedVB` geometries with composite `DZ` RRHO thermochemistry (`1.5–3.0 h` GCP re-opt pending).
2. **Active-space truncation (`CAS(6,6)` sensitivity check in `DZ`):** Expanding `CAS(4,4)` to `CAS(6,6)` (promoting the `C2–O1` $\sigma$ bond + virtual) shifts bare `DZ` `EO → TS1` from `17.01` to `26.10 kcal/mol` (`+9.09 kcal/mol`) and `EO → TS2` from `44.81` to `49.70 kcal/mol` (`+4.90 kcal/mol`).
3. **Functional sensitivity (`tPBE` vs. `ftPBE` at `DZ`, grid level 4):** Switching from `ftPBE` to `tPBE` shifts barriers by `+1.19` to `+1.41 kcal/mol` (`EO → TS2`: `55.60 → 56.79 kcal/mol`) and $\Delta E_{\text{rxn}}$ by `+0.12 kcal/mol` (`-24.50 → -24.38 kcal/mol`).
4. **Guard-stopped OO rungs & `TS1` basis-agnostic seed stripping:** All `OO-MC-PDFT` (`interpretability_rotation_guard`) and `OO-PT2` (`ref_rise_guard`) rungs record `converged = False` with explicit stop reasons. Applying a `DZ`/`DZP` preset to `examples/EO_to_Biradical_TS1_localized_vb.yaml` automatically strips its 14 `SZ`-length seed vectors so seeds regenerate basis-agnostically.

---

## Check Your Understanding

1. **Why must `EO → TS1` never be compared against the experimental $57.2\text{ kcal/mol}$ activation energy?**
   ??? note "Answer"
       Experimental gas-phase pyrolysis/shock-tube kinetics measure the **rate-determining 1,2-H shift (`EO → TS2`)**, not the initial C–O ring opening (`EO → TS1`). Comparing `EO → TS1` to $57.2\text{ kcal/mol}$ confounds two different transition states.

2. **Why does single-reference `PySCF RHF-CCSD(T)` fail on `TS1` and `BIRAD`?**
   ??? note "Answer"
       `TS1` and `BIRAD` are open-shell singlet diradicals with two singly occupied active orbitals (NOONs $\approx [2, 1, 1, 0]$). A single closed-shell RHF reference cannot describe the two-configuration singlet, causing perturbative `(T)` denominators to blow up (`+5.57` / `+117.69 kcal/mol` in `DZP`).

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/EO.yaml` and `examples/AA.yaml` for historical reference only) is **non-variational** at covalent bond lengths and does not locate a verified transition state for `EO → AA`. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
