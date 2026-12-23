# Water ($\mathrm{H}_2\mathrm{O}$): Orbital-Optimized Correlation & Priced Localization

Water ($\mathrm{H}_2\mathrm{O}$, $10$ electrons, $C_{2v}$ in the $yz$-plane, experimental $r_e = 1.810\text{ Bohr}$, $\theta_e = 104.48^\circ$) is the first **polyatomic** showcase in PHATPSY 2.0 and the smallest molecule where **1-hop mask expansion (`mask_hops=1`)** is non-trivial (allowing an $\mathrm{O}\text{–}\mathrm{H}_1$ bond orbital to borrow basis functions on $\mathrm{H}_2$). Starting from a single science-only YAML deck (`examples/H2O_localized_vb.yaml`, inheriting the authoritative **`DZP`** default), the unified showcase ladder steps one variable at a time across basis (`SZ → DZ → DZP → ADF-TZP`), localization regime (`strict_1c → bond_local → delocalized OO-CAS`), and mutually exclusive dynamic correlation (`MC-PDFT` / `OO-MC-PDFT` vs. `PT2` / `OO-PT2`), with full 2D $(R_{\text{OH}}, \theta_{\text{HOH}})$ optimization and harmonic frequencies at every rung.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **H2O Orbital-Optimized Dynamic Correlation (OO-MC-PDFT / OO-PT2)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, select a named preset (such as `lvb_dzp`, `mc_pdft_dzp`, `oo_mc_pdft_strict`, or `oo_mc_pdft_1hop` — which displays the exact YAML diff), and run on `POST /api/v1/vb`. Console OO options remain explicitly configured in the YAML Deck Editor (`oo_yaml_only: true`). The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Science-only canonical YAML deck (`yz`-plane, `DZP` default) | `examples/H2O_localized_vb.yaml` |
| Unified showcase ladder dataset (14 rungs + $r = 3.2\text{ Bohr}$ branch resolution) | `data/showcase/h2o_showcase.json` |
| Standalone showcase dataset generator | `tools/generate_h2o_showcase.py` |
| Sourced experimental benchmarks (schema 2.0) | `data/validation_baselines/experimental_benchmarks.json` |
| Read-first Jupyter notebook (JupyterLite, no Pyodide) | `notebooks/03_H2O_water.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=03_H2O_water.ipynb) |
| Automated dataset, OO & console regression tests | `tests/test_h2o_showcase_dataset.py`, `tests/test_h2o_oo_tutorial.py`, `tests/test_h2o_console_registration.py` |

---

## Why Polyatomic Localized VB & 1-Hop OO-MC-PDFT Matter Here

If you are fluent in MO-based quantum chemistry (HF, DFT, CASSCF, NEVPT2, CCSD(T)), the polyatomic VB concepts introduced on $\mathrm{H}_2\mathrm{O}$ map directly onto familiar ideas:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **`CAS(4e, 4o)` active space** | $10$ electrons partition into $3$ doubly occupied `inactive` orbitals ($1s^2$ core + $2$ oxygen lone pairs, $6e$) and $4$ active electrons in $4$ active $\mathrm{O}\text{–}\mathrm{H}$ bonding/antibonding orbitals ($n_\alpha = 2, n_\beta = 2$, $36$ determinants). |
| **Priced localization (`strict_1c` → `bond_local` → `delocalized`)** | In `strict_1c`, every orbital is restricted to a single atom; in `bond_local`, each $\mathrm{O}\text{–}\mathrm{H}$ bond spans its 2-atom pair while lone pairs remain on $\mathrm{O}$; in `delocalized` (`oo_cas_dzp`), orbitals mix freely across all 3 atoms (identical to canonical `CASSCF(4,4)`). Comparing the three in the exact same `DZP/STO-6G` basis directly prices the energy cost of localization. |
| **1-hop mask expansion (`mask_hops=1`)** | In `OO-MC-PDFT` (`mc_pdft_functional: ftpbe`, **grid level 4**), `mask_hops=0` keeps strict `bond_local` domains during orbital optimization, while `mask_hops=1` lets each active bond orbital expand by one bond hop onto the neighboring $\mathrm{H}$ atom, recovering delocalization stabilization while staying interpretable. **`mask_hops=1` is forbidden with `OO-PT2`** (raises a validation error). |
| **Mutually exclusive dynamic correlation (never summed)** | On-top pair-density functional theory (**MC-PDFT** / **OO-MC-PDFT**) and **local pair-domain PT2** (`tier_1`) are mutually exclusive post-VB alternatives and are **never summed**. |

---

## See It: Pre-Baked Top Rungs vs. Experiment

All numbers below are traced directly to `data/showcase/h2o_showcase.json` and `data/validation_baselines/experimental_benchmarks.json`.

- **Highest defensible converged level:** **`mc_pdft_dzp`** (2D-optimized `DZP/STO-6G`, unrelaxed `ftPBE` MC-PDFT, **grid level 4**, `converged = True`, $\|\mathbf{g}\| = 9.9 \times 10^{-9}$).
- **Pre-baked 1-hop OO-MC-PDFT (`oo_mc_pdft_1hop`):** 2D-optimized `DZP/STO-6G`, `ftPBE` (grid level 4), `mask_hops = 1` — **guard-stopped** (`interpretability_rotation_guard`, $\|\mathbf{g}\| = 0.306$, `max_orb_rotation_rad = 0.5000`, `mask_leakage = 0.0`, `converged = False`). Moves $D_0$ (`203.963 kcal/mol`) and $\theta_e$ (`101.60°`) closer to experiment than unrelaxed `mc_pdft_dzp` (`185.434 kcal/mol`, `100.82°`), while honestly reporting its guard stop.
- **Definitions kept strictly separate:**
  - $D_0(0\text{ K}) \neq D_e$: verified ATcT $D_0(0\text{ K}) = 219.3 \pm 0.01\text{ kcal/mol}$ (`917.83 ± 0.03 kJ/mol`) vs. verified $D_e = 232.5 \pm 0.1\text{ kcal/mol}$ (ZPE $\approx 13.2\text{ kcal/mol}$).
  - $\mu_e \neq \mu(v=0)$: computed equilibrium $\mu_e$ vs. Clough et al. (1973) equilibrium $\mu_e \approx 1.847\text{ D}$ (no compilation uncertainty), distinct from verified Shostak et al. (1991) $\mu(v=0) = 1.85498 \pm 0.00009\text{ D}$ (and Clough et al. $1.8546 \pm 0.0006\text{ D}$).
  - Harmonic $\omega_i \neq$ experimental fundamentals $\nu_i$: computed harmonic $\omega_i$ are compared against Benedict, Gailar & Plyler (1956) harmonic $\omega = (3832.0, 1648.5, 3942.5)\text{ cm}^{-1}$, distinct from fundamentals $\nu = (3657.05, 1594.75, 3755.93)\text{ cm}^{-1}$ (`+175, +54, +187 cm^-1` anharmonicity).

### Headline Table — $\mathrm{H}_2\mathrm{O}$ ($X\,{}^1A_1$, 2D-Optimized `DZP/STO-6G`)

| Observable | Definition | `mc_pdft_dzp` (Top Converged, Grid 4) | `oo_mc_pdft_1hop` (Guard-Stopped, Grid 4) | Experiment / Reference | Uncertainty & Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| $r_{\text{OH}}$ (Bohr) | Equilibrium $\mathrm{O}\text{–}\mathrm{H}$ bond length ($r_e$) | $1.9188$ | $1.9078$ | $1.810$ | No uncertainty in compilation (Hoy & Bunker 1979) |
| $\theta_{\text{HOH}}$ (deg) | Equilibrium $\mathrm{H}\text{–}\mathrm{O}\text{–}\mathrm{H}$ angle ($\theta_e$) | $100.82$ | $101.60$ | $104.48$ | No uncertainty in compilation (Hoy & Bunker 1979) |
| $\mu_e$ (Debye) | Equilibrium dipole at $(r_e, \theta_e)$ (distinct from $\mu(v=0)$) | $1.6871$ | $1.5859$ | $1.847$ | No compilation uncertainty (Clough 1973; $\mu(v=0) = 1.85498 \pm 0.00009\text{ D}$, **verified**) |
| $\omega_1, \omega_2, \omega_3$ ($\text{cm}^{-1}$) | Harmonic sym. stretch, bend, asym. stretch | `3234.9 / 1621.9 / 3334.3` | `3229.8 / 1413.9 / 3293.5` | `3832.0 / 1648.5 / 3942.5` | No compilation uncertainty (Benedict 1956; $\nu = 3657.1 / 1594.8 / 3755.9$) |
| $D_0(0\text{ K})$ (kcal/mol) | Total atomization to $\mathrm{O}({}^3P) + 2\,\mathrm{H}({}^2S)$ | $185.434$ | $203.963$ | $219.3$ | $\pm 0.01\text{ kcal/mol}$ (**verified**, ATcT $917.83 \pm 0.03\text{ kJ/mol}$) |
| $D_e$ (kcal/mol) | Equilibrium atomization ($D_0 + \text{ZPE}$, distinct from $D_0$) | $197.143$ | $215.310$ | $232.5$ | $\pm 0.1\text{ kcal/mol}$ (**verified**, Feller / ATcT) |

---

### Full One-Variable-at-a-Time 2D-Optimized Ladder (`data/showcase/h2o_showcase.json`)

| Rung | Basis / Method | Status (`stop_reason`) | $r_{\text{OH}}$ (Bohr) | $\theta_{\text{HOH}}$ (°) | $\mu_e$ (D) | $D_e$ (kcal/mol) | $D_0$ (kcal/mol) | Wall Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lvb_sz` | `SZ`, `bond_local` | converged | $2.0799$ | $93.96$ | $1.1470$ | $121.064$ | $110.020$ | $3.9$ |
| `lvb_dz` | `DZ`, `bond_local` | converged | $2.0508$ | $99.18$ | $2.0721$ | $124.055$ | $113.132$ | $11.6$ |
| `l0_strict_1c_dzp` | `DZP`, `strict_1c` | converged | $1.9255$ | $99.44$ | $1.7579$ | $146.992$ | $135.054$ | $20.8$ |
| `lvb_dzp` | `DZP`, `bond_local` | converged | $1.9198$ | $99.18$ | $1.7128$ | $153.682$ | $141.787$ | $82.7$ |
| `lvb_tzp` | `ADF-TZP`, `bond_local` | **guard-stopped** (`max_cycles_reached`, $\|\mathbf{g}\|=0.191$) | $1.8289$ | $102.81$ | $2.1320$ | $183.536$ | $172.336$ | $235.5$ |
| `oo_cas_dzp` | `DZP`, delocalized OO-CAS | converged | $1.9045$ | $99.67$ | $1.6155$ | $162.597$ | $150.476$ | $31.7$ |
| **`mc_pdft_dzp`** | `DZP`, `ftPBE` (grid 4) | **converged** | **$1.9188$** | **$100.82$** | **$1.6871$** | **$197.143$** | **$185.434$** | **$116.8$** |
| `oo_mc_pdft_strict` | `DZP`, OO-`ftPBE` strict (grid 4) | **guard-stopped** (`max_iter`, $\|\mathbf{g}\|=0.0064$) | $1.9177$ | $99.07$ | $1.7150$ | $205.603$ | $198.616$ | $557.3$ |
| `oo_mc_pdft_1hop` | `DZP`, OO-`ftPBE` 1-hop (grid 4) | **guard-stopped** (`interpretability_rotation_guard`, $\|\mathbf{g}\|=0.306$) | $1.9078$ | $101.60$ | $1.5859$ | $215.310$ | $203.963$ | $305.8$ |
| `pt2_dzp` | `DZP`, pair-domain PT2 | converged *(non-smooth PES; see compromises)* | $1.8902$ | $98.17$ | $1.7338$ | $364.814^*$ | $268.507^*$ | $130.0$ |
| `oo_pt2` | `DZP`, OO-PT2 | **guard-stopped** (`energy_increase`, $\|\mathbf{g}\|=9.32$) | $1.7830$ | $103.13$ | $1.6744$ | $589.226^*$ | $394.081^*$ | $253.8$ |
| `pyscf_casscf_dzp` | `DZP`, PySCF CASSCF(4,4) | ref converged | $1.9042$ | $99.67$ | $1.6155$ | $162.597$ | $150.343$ | $32.0$ |
| `pyscf_nevpt2_dzp` | `DZP`, PySCF SC-NEVPT2 | ref converged | $1.9042$ | $99.46$ | $1.6186$ | $192.992$ | $180.663$ | $31.3$ |
| `pyscf_ccsd_t_dzp` | `DZP`, PySCF CCSD(T) | ref converged | $1.9055$ | $99.85$ | $1.5702$ | $191.170$ | $178.840$ | $14.9$ |

*$^*$ `pt2_dzp` and `oo_pt2` exhibit intruder/non-smooth pair-domain denominators on $\mathrm{H}_2\mathrm{O}$ `DZP`, over-correlating atomization energies and distorting finite-difference harmonic frequencies; `mc_pdft_dzp` and `oo_mc_pdft_1hop` are the physically sound correlated rungs.*

---

## Try It: Live Compromise Lane (`lvb_dzp`)

For interactive runs in a terminal, notebook, or the Console, apply the **`lvb_dzp`** preset to the science-only canonical deck.

!!! warning "Compromise Card — `lvb_dzp` Live Lane vs. `oo_mc_pdft_1hop` Pre-Baked Best"
    - **What is dropped:** Dynamic correlation (`ftPBE` MC-PDFT, grid level 4) and 1-hop orbital optimization (`mask_hops=1`); live single point also omits 2D geometry relaxation (evaluated at experimental $(1.810\text{ Bohr}, 104.48^\circ)$).
    - **Expected error direction & size vs. `oo_mc_pdft_1hop`:** Underbinds atomization $D_e$ by $-61.63\text{ kcal/mol}$ (`153.682` vs. `215.310 kcal/mol`), narrows $\theta_{\text{HOH}}$ by $-2.42^\circ$ (`99.18°` vs. `101.60°`), lengthens $r_{\text{OH}}$ by $+0.0121\text{ Bohr}$, and raises $\mu_e$ by $+0.1269\text{ D}$.
    - **Runtime & memory:** $\sim 3.1\text{ s}$ single point (`82.7 s` full 2D optimization + Hessian), $< 120\text{ MB}$ RAM (`THREADS=1`).
    - **Supported claim:** Verifies the `CAS(4e, 4o)` bond-local electronic structure, virial ratio ($-V/T = 1.9982$), oxygen lone-pair locality, and active NOONs in three seconds — **not** quantitative atomization energy.

Run the live compromise lane in Python (~3 s at `THREADS=1`):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb
from phatpsy.presets import apply_preset

deck = CalculationDeck.from_yaml(
    Path("examples/H2O_localized_vb.yaml").read_text(encoding="utf-8")
)
applied = apply_preset(deck, "lvb_dzp", extra_overrides={"core_embedding": "all_electron"})
state = run_localized_vb(applied.deck, quiet=True)
print(
    f"H2O [lvb_dzp]: E = {state['total_energy']:.6f} Ha | "
    f"-V/T = {state['virial_ratio']:.4f} | "
    f"mu = {state['dipole_moment_debye']:.4f} D | "
    f"converged = {state['converged']}"
)
```

---

## Interpretability: Priced Localization, 1-Hop Tails & Structure Weights

$\mathrm{H}_2\mathrm{O}$ lets us price localization across all three domain regimes (`strict_1c`, `bond_local`, `delocalized OO-CAS`) in `DZP/STO-6G`, and compare strict (`mask_hops=0`) vs. 1-hop (`mask_hops=1`) under `OO-MC-PDFT`:

| Regime (`DZP/STO-6G`) | $E_{\text{total}}$ (Ha) | Localization Price vs. `oo_cas_dzp` (mHa) | Mean Own-Atom Character | Leading Paired-Bond Weight | Active NOONs (sum $= 4.0000$) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `l0_strict_1c_dzp` (`strict_1c`) | $-76.018708$ | **$+24.869\text{ mHa}$** | $0.6840$ | $0.9755$ | `[1.9781, 1.9725, 0.0262, 0.0232]` |
| `lvb_dzp` (`bond_local`) | $-76.029370$ | **$+14.207\text{ mHa}$** | $0.6860$ | $0.9741$ | `[1.9744, 1.9735, 0.0266, 0.0255]` |
| `oo_cas_dzp` (`delocalized` = PySCF CASSCF) | $-76.043577$ | $0.000\text{ mHa}$ | $0.6969$ | $0.9750$ | `[1.9750, 1.9748, 0.0255, 0.0247]` |
| `mc_pdft_dzp` (`bond_local` + `ftPBE`, grid 4) | $-76.305432$ | — | $0.6853$ | $0.9743$ | `[1.9747, 1.9736, 0.0266, 0.0251]` |
| `oo_mc_pdft_strict` (`mask_hops=0`, guard `max_iter`) | $-76.320970$ | — | $0.6864$ | $0.9742$ | `[1.9745, 1.9736, 0.0265, 0.0254]` |
| `oo_mc_pdft_1hop` (`mask_hops=1`, guard `rotation`) | $-76.336440$ | — | $0.6953$ | $0.9751$ | `[1.9751, 1.9747, 0.0257, 0.0245]` |

`oo_cas_dzp` reproduces PySCF `CASSCF(4,4)` to `0.00015 mHa` in total energy and `0.0003 Bohr` in $r_{\text{OH}}$. Under `OO-MC-PDFT`, expanding from strict (`mask_hops=0`) to 1-hop (`mask_hops=1`) lowers the energy by `-15.47 mHa` with zero mask leakage (`mask_leakage = 0.0`) while keeping oxygen lone-pair atom character above `93.4%`.

---

## Compromises Stated & Justified (Including $r = 3.2\text{ Bohr}$ Branch Resolution)

1. **Resolved $r = 3.2\text{ Bohr}$ `DZP` symmetric-stretch branch mismatch (`84.1 mHa`):** Cold-started `CAS(4,4)` optimization at stretched $r \ge 3.2\text{ Bohr}$ could rotate the $\mathrm{O}\;2p_z$ orbital into the inactive core (`inact_O_pz` jumping from `~0.00` to `~0.67`), landing on an excited single-bond-breaking branch (`-75.773394 Ha`). Warm-start continuation from equilibrium keeps both $\mathrm{O}\;2p_y$ and $\mathrm{O}\;2p_z$ in the active space (`-75.857395 Ha`, monotonic rising, `no_inactive_pz_swap = True`), smoothly dissociating to $\mathrm{O}({}^3P) + 2\,\mathrm{H}({}^2S)$.
2. **Guard-stopped OO rungs & `lvb_tzp`:** `oo_mc_pdft_strict` (`max_iter`, $\|\mathbf{g}\|=0.0064$), `oo_mc_pdft_1hop` (`interpretability_rotation_guard`, $\|\mathbf{g}\|=0.306$), `oo_pt2` (`energy_increase`, $\|\mathbf{g}\|=9.32$), and `lvb_tzp` (`max_cycles_reached`, $\|\mathbf{g}\|=0.191$) all record `converged = False` with explicit stop reasons.
3. **Explicit `grid_level: 4` and PT2 intruder pathology:** All MC-PDFT presets set `mc_pdft_grid_level: 4`. Pair-domain PT2 (`pt2_dzp`, `oo_pt2`) suffers small-denominator over-correlation on $\mathrm{H}_2\mathrm{O}$ `DZP` and is reported transparently as a cross-check rather than a production headline.

---

## Canonical Science-Only YAML & Visible Preset Diff

`examples/H2O_localized_vb.yaml` declares only the molecule, spin-restricted VB method (`method: masked_vb`, `spin_unrestricted: false`), $yz$-plane geometry ($r_{\text{OH}} = 1.810\text{ Bohr}$, $\theta_{\text{HOH}} = 104.48^\circ$), `sp3_bent` hybridization, and neutral `valence_config`. Omitting `default_basis` inherits the authoritative **`DZP`** default.

```yaml
title: Water (H2O) Localized VB (yz-plane, R=1.810 Bohr, theta=104.48 deg)
control:
  method: masked_vb
  spin_unrestricted: false
geometry:
- element: O
  id: O1
  xyz: [0.0, 0.0, 0.0]
  spin: up
  hybridization: sp3_bent
  valence_config:
  - {spin: up, occupation: 1, orbital_type: sigma, connect_to: H1}
  - {spin: up, occupation: 1, orbital_type: sigma, connect_to: H2}
  - {spin: none, occupation: 2, orbital_type: lone_pair}
  - {spin: none, occupation: 2, orbital_type: lone_pair}
- element: H
  id: H1
  xyz: [0.0, 1.430955, 1.108363]
  spin: down
  valence_config:
  - {spin: down, occupation: 1, orbital_type: sigma, connect_to: O1}
- element: H
  id: H2
  xyz: [0.0, -1.430955, 1.108363]
  spin: down
  valence_config:
  - {spin: down, occupation: 1, orbital_type: sigma, connect_to: O1}
```

Applying named presets via `phatpsy.presets.apply_preset()` or the Console selector produces an explicit diff:

| Preset | Explicit `control` Overrides Applied over Canonical Deck |
| :--- | :--- |
| **`lvb_dzp`** *(live compromise)* | `integral_backend: sto_ng`, `default_basis: DZP`, `max_cycles: 400`, `convergence: 1.0e-8` |
| **`mc_pdft_dzp`** *(top converged)* | `lvb_dzp` + `mc_pdft_functional: ftpbe`, `mc_pdft_grid_level: 4`, `mc_pdft_optimize_orbitals: false` |
| **`oo_mc_pdft_strict`** | `mc_pdft_dzp` + `mc_pdft_optimize_orbitals: true`, `mask_hops: 0` |
| **`oo_mc_pdft_1hop`** *(pre-baked best)* | `mc_pdft_dzp` + `mc_pdft_optimize_orbitals: true`, `mask_hops: 1` |

---

## Numerical Reproducibility & Tolerances

Cross-BLAS tolerances recorded in `data/showcase/h2o_showcase.json` (`THREADS=1`): energy `1e-5 Ha`, dipole `1e-4 D`, virial ratio `1e-4`, harmonic frequency `1.0 cm^-1`, bond length `1e-4 Bohr`, angle `0.05 deg`, and atomization energy `0.05 kcal/mol`.

---

## Check Your Understanding

1. **Why is $\mathrm{H}_2\mathrm{O}$ the first showcase system where `oo_mc_pdft_1hop` (`mask_hops=1`) differs from `oo_mc_pdft_strict` (`mask_hops=0`)?**
   ??? note "Answer"
       On diatomics, only two atoms exist so 1-hop is identical to `bond_local`. On triatomic $\mathrm{H}_2\mathrm{O}$, 1-hop lets an $\mathrm{O}\text{–}\mathrm{H}_1$ bonding orbital borrow basis functions from the neighboring $\mathrm{H}_2$ atom, lowering the `OO-MC-PDFT` energy by `15.47 mHa` (`-76.336440` vs. `-76.320970 Ha`) with zero mask leakage.

2. **Why must computed harmonic frequencies $\omega_i$ not be compared directly to experimental fundamentals $\nu_i$ without noting anharmonicity?**
   ??? note "Answer"
       For $\mathrm{H}_2\mathrm{O}$, O–H stretch anharmonicity is $+175\text{ cm}^{-1}$ ($\omega_1 = 3832.0$ vs. $\nu_1 = 3657.05\text{ cm}^{-1}$) and $+187\text{ cm}^{-1}$ ($\omega_3 = 3942.5$ vs. $\nu_3 = 3755.93\text{ cm}^{-1}$). Comparing harmonic $\omega_i$ against experimental $\omega_i$ avoids a spurious $\sim 180\text{ cm}^{-1}$ discrepancy.

3. **Why did cold-started `DZP` stretches at $r = 3.2\text{ Bohr}$ previously disagree by $84.1\text{ mHa}$?**
   ??? note "Answer"
       Cold-starting rotated the $\mathrm{O}\;2p_z$ orbital into the doubly occupied inactive core, trapping the wavefunction on a higher-energy single-bond-breaking branch. Warm-starting sequentially from equilibrium keeps both $\mathrm{O}\;2p_y$ and $\mathrm{O}\;2p_z$ active across the dissociation curve.

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/H2O.yaml` for historical reference only) is **non-variational** at covalent bond lengths and is excluded from the variational localized-VB ladder. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
