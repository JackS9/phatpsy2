# Nitric Oxide ($\mathrm{NO}$): Open-Shell Doublet Radical ($X\,{}^2\Pi$)

Nitric oxide ($\mathrm{NO}$, $15$ electrons, $C_{\infty v}$, experimental $r_e = 2.1747\text{ Bohr}$) is the open-shell radical showcase system in PHATPSY 2.0. Its single unpaired electron occupies a $\pi^*$ orbital — giving a formal bond order of $2.5$ and a spin-pure $X\,{}^2\Pi$ doublet ground state ($2S = 1$, $2S + 1 = 2$) — and serves as the gas-phase diabatic building block for open-shell chemisorption studies. Starting from a single science-only YAML deck (`examples/NO_localized_vb.yaml`), you can step one methodological variable at a time from `l0_strict_1c` through `DZP`/`ADF-TZP`, delocalized `oo_cas_dzp`, and mutually exclusive dynamic correlation (`mc_pdft_dzp` or `pt2_dzp`).

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **NO Open-Shell Doublet Radical (X²Π)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, select a named preset in **Calculation Level Preset** (which displays the exact YAML diff), and run on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Science-only canonical YAML deck (`net_spin: 1`, `DZP` default) | `examples/NO_localized_vb.yaml` |
| Unified showcase ladder dataset (13 rungs) | `data/showcase/no_showcase.json` |
| Standalone showcase dataset generator | `tools/generate_no_showcase.py` |
| Sourced experimental benchmarks (schema 2.0) | `data/validation_baselines/experimental_benchmarks.json` |
| Read-first Jupyter notebook (JupyterLite, no Pyodide) | `notebooks/13_NO_open_shell_radical.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=13_NO_open_shell_radical.ipynb) |
| Automated dataset & console regression tests | `tests/test_diatomic_showcase_datasets.py`, `tests/test_no_open_shell_radical.py`, `tests/test_no_console_registration.py` |

---

## Why Open-Shell Localized VB Works Here

If you are coming from MO-based methods (UHF, ROHF, DFT, CASSCF, NEVPT2, CCSD(T)), the open-shell valence-bond (VB) concepts introduced here map directly onto familiar ideas:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Spin-adapted open-shell `MaskedVB` vs. UHF** | Unrestricted Hartree–Fock (UHF) relaxes $\alpha$ and $\beta$ spatial orbitals separately, introducing spin contamination ($\langle S^2 \rangle > 0.75$). In PHATPSY's `MaskedVB` (`vb_wavefunction: cas`, `spin_unrestricted: false`, `net_spin: 1`), a shared set of spin-restricted spatial orbitals is optimized inside declared atomic-orbital domains (`domain_mode: bond_local`) and coupled through an exact spin-adapted `CAS(7e, 6o)` CI problem ($n_\alpha = 4, n_\beta = 3$, $\binom{6}{4}\binom{6}{3} = 300$ determinants, $2S + 1 = 2$). |
| **Two-center three-electron ($2c\text{-}3e$) $\pi$ bond** | Across $\mathrm{N}\text{–}\mathrm{O}$, the $11$ valence electrons form one $\sigma$ bond ($2e$), one standard $\pi$ bond ($2e$), two outward `inactive` lone pairs ($4e$), and one **three-electron $\pi$ bond** ($3e$). Because nitrogen is less electronegative than oxygen, the unpaired spin density localizes predominantly on $\mathrm{N}$ (Löwdin spin `0.6666` on `N1` vs. `0.3334` on `O1` at `mc_pdft_dzp`). |
| **Explicit `net_spin: 1` & `valence_config`** | `valence_config` assigns neutral $\mathrm{N}$ ($5$ valence $e^-$) with `net_orbital_spin = +1` and neutral $\mathrm{O}$ ($6$ valence $e^-$) with `net_orbital_spin = 0`, giving `physical_net_spin = 1` and matching `net_spin: 1` ($2S = 1$). |
| **Diabatic state vs. adiabatic state** | A **diabatic** state preserves a fixed localized electronic and spin configuration as nuclei move, whereas an **adiabatic** state mixes configurations at avoided crossings. Holding the odd-electron $\mathrm{NO}$ doublet inside its localized domain yields a clean diabatic building block (see also [LiF Diabatic Crossing](lif_diabatic_crossing.md)). |
| **Dynamic correlation (MC-PDFT vs. Pair-Domain PT2)** | Bare `CAS(7e, 6o)` captures static correlation (dissociating smoothly to $\mathrm{N}({}^4S) + \mathrm{O}({}^3P)$) but omits short-range dynamic correlation. PHATPSY provides two **mutually exclusive** post-VB paths — `ftPBE` **MC-PDFT** (grid level 4) or **pair-domain PT2** (`tier_1`) — which are **never summed**. |

---

## See It: Pre-Baked Top Rung vs. Experiment

All numbers below are traced directly to `data/showcase/no_showcase.json` and `data/validation_baselines/experimental_benchmarks.json`. Every rung uses all-electron STO-6G integrals and separated ground-state atoms ($\mathrm{N}({}^4S) + \mathrm{O}({}^3P)$) at the identical basis and correlation method.

The **highest defensible converged level** is **`mc_pdft_dzp`** (unrelaxed `ftPBE` MC-PDFT, grid level 4, `DZP/STO-6G`, converged to $\|\mathbf{g}\| = 7.7 \times 10^{-9}$), shown alongside its mutually exclusive **`pt2_dzp`** cross-check and sourced experimental benchmarks.

### Headline Table — $\mathrm{NO}$ ($X\,{}^2\Pi$)

| Observable | Definition | `mc_pdft_dzp` (Top Converged, Grid 4) | `pt2_dzp` (Mutually Exclusive PT2) | Experiment / Reference | Uncertainty & Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| $r_e$ (Bohr) | Equilibrium bond length ($X\,{}^2\Pi$) | $2.2071$ | $2.2337$ | $2.1747$ | No uncertainty in compilation (Huber & Herzberg / NIST WebBook) |
| $\omega_e$ ($\text{cm}^{-1}$) | Harmonic vibrational constant ($X\,{}^2\Pi_{1/2}$: $1904.204$; $X\,{}^2\Pi_{3/2}$: $1904.040$) | $1866.42$ | $1801.84$ | $1904.2$ | No uncertainty in compilation (Huber & Herzberg / NIST WebBook) |
| $D_0(0\text{ K})$ (eV) | Ground-state ($v=0$) dissociation to $\mathrm{N}({}^4S)+\mathrm{O}({}^3P)$ | $6.3770$ | $5.3447$ | $6.496391$ | $\pm 0.000025\text{ eV}$ (**verified**, Mar 2026 $626.8064 \pm 0.0024\text{ kJ/mol}$; ATcT $6.49664 \pm 0.00062\text{ eV}$) |
| $D_e$ (eV) | Equilibrium well depth ($D_0 + G(0)$, distinct from $D_0$) | $6.4927$ | $5.4564$ | $6.61$ | Uncertainty unverified (Huber & Herzberg compilation, ZPE $\approx 0.118\text{ eV}$) |
| $\mu$ (Debye) | Computed $\mu_e$ at $r_e$ vs. Stark $\mu(v=0)$ ($X\,{}^2\Pi_{1/2}, v=0, J=1/2$; $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$) | $0.2436$ ($\mu_e$) | $0.2221$ ($\mu_e$) | $0.15872$ ($\mu(v=0)$) | No uncertainty in compilation (Neumann 1970 via NIST WebBook; $\mu_e \neq \mu(v=0)$) |

!!! note "Dipole Sign Convention and $\mu_e \neq \mu(v=0)$"
    With `N1` at $z = 0$ and `O1` at $z = +2.1747\text{ Bohr}$, a positive $\mu_z > 0$ in the physics convention $\boldsymbol{\mu} = \sum_A Z_A \mathbf{R}_A - \sum_i \langle \mathbf{r}_i \rangle$ points from $\mathrm{N}$ toward $\mathrm{O}$, confirming the experimental $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$ polarity. Only the unpolarized `lvb_dz` rung briefly flips sign ($\mu = 0.0046\text{ D}$, $\mathrm{N}^+\mathrm{O}^-$); once polarization functions enter at `DZP`, every correlated and uncorrelated rung recovers $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$ (`0.207`–`0.244 D`).

---

### Full One-Variable-at-a-Time Methodological Ladder (`data/showcase/no_showcase.json`)

1-hop mask expansion (`oo_mc_pdft_1hop`) is **omitted** because no third atom exists on a diatomic. Guard-stopped orbital-optimized rungs (`converged = False`) are explicitly labeled with their guard stop reason and $\|\mathbf{g}\|$.

| Rung | Basis / Method | Status (`stop_reason`) | $r_e$ (Bohr) | $\omega_e$ ($\text{cm}^{-1}$) | $D_e$ (eV) | $D_0$ (eV) | $\mu_e$ (D) | Wall Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `l0_strict_1c` | `SZ`, strict 1-center | converged | $2.4056$ | $1637.19$ | $3.5041$ | $3.4026$ | $0.4534$ | $16.9$ |
| `lvb_sz` | `SZ`, `bond_local` | converged | $2.4056$ | $1637.49$ | $3.5041$ | $3.4026$ | $0.4534$ | $10.2$ |
| `lvb_dz` | `DZ`, `bond_local` | converged | $2.3675$ | $1441.68$ | $2.8477$ | $2.7583$ | $0.0046^\dagger$ | $44.7$ |
| `lvb_dzp` | `DZP`, `bond_local` | converged | $2.2208$ | $1845.04$ | $4.8807$ | $4.7663$ | $0.2325$ | $105.1$ |
| `lvb_tzp` | `ADF-TZP`, `bond_local` | converged | $2.1975$ | $1879.98$ | $5.1161$ | $4.9995$ | $0.2068$ | $205.9$ |
| `oo_cas_dzp` | `DZP`, delocalized OO-CAS | converged | $2.2227$ | $1840.52$ | $4.9379$ | $4.8238$ | $0.2329$ | $125.3$ |
| **`mc_pdft_dzp`** | `DZP`, `ftPBE` (grid 4) | **converged** | **$2.2071$** | **$1866.42$** | **$6.4927$** | **$6.3770$** | **$0.2436$** | **$100.5$** |
| `oo_mc_pdft_strict` | `DZP`, OO-`ftPBE` (grid 4) | **guard-stopped** (`interpretability_rotation_guard`, $\|\mathbf{g}\|=0.225$) | $2.2070^*$ | — | $6.7754$ | — | $0.2436$ | $167.9$ |
| `pt2_dzp` | `DZP`, pair-domain PT2 | converged | $2.2337$ | $1801.84$ | $5.4564$ | $5.3447$ | $0.2221$ | $65.0$ |
| `oo_pt2` | `DZP`, OO-PT2 | **guard-stopped** (`ref_rise_guard`, $\|\mathbf{g}\|=0.260$) | $2.2436$ | $1789.46$ | $5.3029$ | $5.1920$ | $0.2141$ | $1959.5$ |
| `pyscf_casscf_dzp` | `DZP`, PySCF CASSCF(7,6) | reference converged | $2.2228$ | $1840.49$ | $4.9379$ | $4.8238$ | $0.2330$ | $28.3$ |
| `pyscf_nevpt2_dzp` | `DZP`, PySCF SC-NEVPT2 | reference converged | $2.2345$ | $1802.88$ | $5.5778$ | $5.4660$ | — | $29.0$ |
| `pyscf_ccsd_t_dzp` | `DZP`, PySCF UHF-CCSD(T) | reference converged | $2.2291$ | $1807.94$ | $5.5586$ | $5.4465$ | — | $18.6$ |

*$^\dagger$ Unpolarized `lvb_dz` gives nearly zero dipole with inverted sign ($\mathrm{N}^+\mathrm{O}^-$); polarization restores $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$.*
*$^*$ `oo_mc_pdft_strict` is evaluated single-point at the `mc_pdft_dzp` minimum ($r_e = 2.207\text{ Bohr}$) after stopping at the $0.50\text{ rad}$ rotation guard (`max_orb_rotation_rad = 0.5000`); $\omega_e$ and $D_0$ are omitted (`null`).*

---

## Try It: Live Compromise Lane (`lvb_sz`)

For interactive runs in a terminal, notebook, or the Console, apply the **`lvb_sz`** preset to the science-only canonical deck.

!!! warning "Compromise Card — `lvb_sz` Live Single Point vs. `mc_pdft_dzp` Top Rung"
    - **What is dropped:** Polarized `DZP` basis functions (replaced by minimal `SZ`), post-VB dynamic correlation (`ftPBE` MC-PDFT), and bond-length relaxation (evaluated single-point at $r_{\text{expt}} = 2.1747\text{ Bohr}$).
    - **Expected error direction & size vs. `mc_pdft_dzp`:** Minimal `SZ` underbinds $\mathrm{NO}$ ($D_0$ drops by $-2.97\text{ eV}$), lengthens $r_e$ by $+0.20\text{ Bohr}$, softens $\omega_e$ by $-229\text{ cm}^{-1}$, and overestimates $\mu_e$ ($0.4534\text{ D}$ vs. $0.2436\text{ D}$) while **preserving the right $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$ sign** and **$\mathrm{N}$-dominant radical spin localization** (`N1 = 0.7503 / O1 = 0.2497`).
    - **Runtime & memory:** $\sim 1.0\text{ s}$ single point ($\sim 10.2\text{ s}$ full PES fit), $< 100\text{ MB}$ RAM on 1 CPU thread (`THREADS=1`).
    - **Supported claim:** Verifies the spin-pure $X\,{}^2\Pi$ doublet (`CAS(7e, 6o)`, $300$ determinants, $2S+1=2$), virial theorem ($-V/T = 2.0067$), singly occupied $\pi^*$ NOON ($\approx 1.03$), and $\mathrm{N}$-centered radical spin density in one second — **not** quantitative $D_0$.

### Live Preset Run vs. Pre-Baked & Experiment

| Lane | Energy / $r_e$ | $D_0$ (eV) | $\mu$ (D) | Löwdin Spins (`N1 / O1`) |
| :--- | :--- | ---: | ---: | :--- |
| **Live `lvb_sz` single point** ($r_{\text{expt}}$, $\sim 1.0\text{ s}$) | $E = -128.868333\text{ Ha}$, $-V/T = 2.0067$ | — | $0.5390$ ($\mathrm{N}^-\mathrm{O}^+$) | $\mathrm{N}$-dominant (sum $= 1.0000$) |
| **Pre-baked `lvb_sz`** (opt $r_e = 2.4056\text{ Bohr}$) | $E = -128.895687\text{ Ha}$, $-V/T = 2.0073$ | $3.4026$ | $0.4534$ ($\mathrm{N}^-\mathrm{O}^+$) | `0.7503 / 0.2497` |
| **Pre-baked `mc_pdft_dzp`** (top converged, $r_e = 2.2071\text{ Bohr}$) | $E = -129.754908\text{ Ha}$, $-V/T = 1.9999$ | $6.3770$ | $0.2436$ ($\mathrm{N}^-\mathrm{O}^+$) | `0.6666 / 0.3334` |
| **Experiment** | $r_e = 2.1747\text{ Bohr}$ | $6.496391 \pm 0.000025$ | $0.15872$ ($\mu(v=0)$) | $X\,{}^2\Pi$ doublet ($2S+1 = 2$) |

Run the live compromise lane in Python (~1 s at `THREADS=1`):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb
from phatpsy.presets import apply_preset

deck = CalculationDeck.from_yaml(
    Path("examples/NO_localized_vb.yaml").read_text(encoding="utf-8")
)
applied = apply_preset(deck, "lvb_sz", extra_overrides={"core_embedding": "all_electron"})
state = run_localized_vb(applied.deck, quiet=True)
print(
    f"NO [lvb_sz]: E = {state['total_energy']:.6f} Ha | "
    f"-V/T = {state['virial_ratio']:.4f} | "
    f"2S+1 = {state['ispin']} | "
    f"mu = {state['dipole_moment_debye']:.4f} D | "
    f"converged = {state['converged']}"
)
```

Or run the canonical deck from the CLI (uses the default `DZP` basis):

```bash
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/NO_localized_vb.yaml -o no_vb_results.json
```

---

## Interpretability: Radical Spin Density & Priced Localization

| Metric (`DZP/STO-6G`) | `lvb_dzp` (`bond_local`) | `oo_cas_dzp` (Delocalized / PySCF CASSCF) | `mc_pdft_dzp` (`ftPBE`, Grid 4) |
| :--- | ---: | ---: | ---: |
| **Localization price** ($E_{\text{LVB}} - E_{\text{OO-CAS}}$, mHa) | **$+2.1003\text{ mHa}$** ($0.057\text{ eV}$) | $0.0000\text{ mHa}$ (exact match to PySCF) | — |
| **Mean own-atom character** (`strict_1c` $= 1.000$) | $0.6211$ | $0.6213$ | $0.6224$ |
| **Mayer bond order** (formal $2.5$) | $2.1271$ | $2.1218$ | $2.1338$ |
| **Löwdin atomic spin populations** (`N1 / O1`, sum $= 1.0000$) | `0.6696 / 0.3304` | `0.6695 / 0.3305` | `0.6666 / 0.3334` |
| **Active NOONs** (`CAS(7e, 6o)`, sum $= 7.0000$) | `[1.9758, 1.9742, 1.9245, 1.0231, 0.0762, 0.0263]` | `[1.9755, 1.9734, 1.9242, 1.0233, 0.0765, 0.0271]` | `[1.9763, 1.9749, 1.9263, 1.0226, 0.0744, 0.0256]` |

Keeping the orbitals localized in `bond_local` domains costs only **$+2.1003\text{ mHa}$** ($0.057\text{ eV}$) relative to fully delocalized `CASSCF(7,6)` in `DZP/STO-6G`, while `oo_cas_dzp` matches PySCF `CASSCF(7,6)` to $0.00000\text{ Ha}$ and $0.00002\text{ Bohr}$. Unrelaxed `pt2_dzp` tracks PySCF `SC-NEVPT2` to within $0.121\text{ eV}$ on $D_e$ ($5.4564$ vs. $5.5778\text{ eV}$) and $1.0\text{ cm}^{-1}$ on $\omega_e$ ($1801.84$ vs. $1802.88\text{ cm}^{-1}$).

---

## Compromises Stated & Justified

1. **All-electron `STO-6G` across the ladder:** Ensures exact integral-backend parity across all PHATPSY rungs, separated-atom references, and PySCF `CASSCF`/`SC-NEVPT2`/`UHF-CCSD(T)` oracles.
2. **Separated ground-state atom asymptote (fixes stretched-$R$ bias):** Earlier stretched-$R$ (`R = 5.0 Bohr`) $\mathrm{NO}$ `OO-PT2` calculations converged to an excited state ($+116.9\text{ mHa}$ / $+3.18\text{ eV}$ too high), artificially inflating $D_e$ to $8.8909\text{ eV}$. Subtracting separated ground-state atoms ($\mathrm{N}({}^4S) + \mathrm{O}({}^3P)$) at the identical basis and correlation method removes this bias cleanly ($D_e = 5.3029\text{ eV}$).
3. **Explicit `grid_level: 4` and guard-stopped OO rungs:** All MC-PDFT presets set `mc_pdft_grid_level: 4`. Both `oo_mc_pdft_strict` (`interpretability_rotation_guard`, $\|\mathbf{g}\| = 0.225$) and `oo_pt2` (`ref_rise_guard`, $\|\mathbf{g}\| = 0.260$) are guard-stopped (`converged = False`) and are never labeled converged.
4. **Spin-orbit coupling omitted:** Non-relativistic $X\,{}^2\Pi$ calculations do not split $X\,{}^2\Pi_{1/2}$ ($\omega_e = 1904.204\text{ cm}^{-1}$) and $X\,{}^2\Pi_{3/2}$ ($\omega_e = 1904.040\text{ cm}^{-1}$); the splitting ($\sim 0.16\text{ cm}^{-1}$ in $\omega_e$) is negligible at showcase precision.

---

## Canonical Science-Only YAML & Visible Preset Diff

`examples/NO_localized_vb.yaml` specifies only the molecule, doublet spin (`net_spin: 1`), spin-restricted VB method (`method: masked_vb`, `spin_unrestricted: false`), geometry, hybridization, and neutral `valence_config`. Omitting `default_basis` inherits the authoritative **`DZP`** default.

```yaml
title: Nitric Oxide (NO) Localized VB X^2Pi Doublet (R=2.1747 Bohr)
net_spin: 1
control:
  method: masked_vb
  spin_unrestricted: false
geometry:
- element: N
  id: N1
  xyz: [0.0, 0.0, 0.0]
  spin: up
  hybridization: sp
  valence_config:
  - {spin: up, occupation: 1, orbital_type: sigma, connect_to: O1}
  - {spin: down, occupation: 1, orbital_type: pi, connect_to: O1}
  - {spin: up, occupation: 1, orbital_type: pi, connect_to: O1}
  - {spin: none, occupation: 2, orbital_type: lone_pair}
- element: O
  id: O1
  xyz: [0.0, 0.0, 2.1747]
  spin: down
  hybridization: sp
  valence_config:
  - {spin: down, occupation: 1, orbital_type: sigma, connect_to: N1}
  - {spin: up, occupation: 1, orbital_type: pi, connect_to: N1}
  - {spin: none, occupation: 2, orbital_type: lone_pair}
  - {spin: none, occupation: 2, orbital_type: lone_pair}
```

Applying a named preset via `phatpsy.presets.apply_preset()` or the Console selector produces an explicit, inspectable diff over the canonical deck:

| Preset | Explicit `control` Overrides Applied over Canonical Deck |
| :--- | :--- |
| **`lvb_sz`** *(live compromise)* | `integral_backend: sto_ng`, `default_basis: SZ`, `max_cycles: 400`, `convergence: 1.0e-8` *(plus `core_embedding: all_electron` for ladder parity)* |
| **`lvb_dzp`** *(default basis)* | `integral_backend: sto_ng`, `default_basis: DZP`, `max_cycles: 400`, `convergence: 1.0e-8` |
| **`mc_pdft_dzp`** *(top converged)* | `lvb_dzp` + `mc_pdft_functional: ftpbe`, `mc_pdft_grid_level: 4`, `mc_pdft_optimize_orbitals: false` |
| **`pt2_dzp`** *(mutually exclusive PT2)* | `lvb_dzp` + `pt2_method: pair_domain_pt2`, `pt2_domain_tier: tier_1`, `pt2_orbital_feedback: false` |

---

## Numerical Reproducibility & Tolerances

Cross-BLAS tolerances recorded in `data/showcase/no_showcase.json` (`provenance.tolerances`, `THREADS=1`): energy `1e-5 Ha`, dipole `1e-4 D`, virial ratio `1e-4`, harmonic frequency `1.0 cm^-1`, bond length `1e-4 Bohr`, and dissociation energy `1e-3 eV`. Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` when regenerating locally.

---

## Check Your Understanding

1. **How do we get `CAS(7e, 6o)` and $300$ determinants for a 15-electron radical?**
   ??? note "Answer"
       Subtract the $4$ core $1s^2$ electrons and $4$ electrons in the two doubly occupied `inactive` outward lone pairs ($15 - 4 - 4 = 7$ active electrons in $6$ active orbitals). With $2S = 1$, $n_\alpha = 4$ and $n_\beta = 3$, giving $\binom{6}{4}\binom{6}{3} = 15 \times 20 = 300$ spin-restricted determinants.

2. **Why does `lvb_dz` briefly invert the $\mathrm{NO}$ dipole sign while `lvb_dzp` and `mc_pdft_dzp` recover $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$?**
   ??? note "Answer"
       $\mathrm{NO}$ has a very small permanent dipole ($\mu(v=0) = 0.15872\text{ D}$) whose sign depends on balancing charge polarization across the $2c\text{-}3e$ $\pi$ bond. Unpolarized `DZ` lacks $d$ polarization functions; adding polarization at `DZP` restores the experimental $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$ polarity across every correlated and uncorrelated rung.

3. **Why did earlier stretched-$R$ (`R = 5.0 Bohr`) `OO-PT2` calculations overestimate $D_e$ by $+3.18\text{ eV}$?**
   ??? note "Answer"
       At $R = 5.0\text{ Bohr}$, the stretched molecule converged to an excited electronic state ($+116.9\text{ mHa}$ above the ground-state asymptote). Evaluating separated ground-state atoms $\mathrm{N}({}^4S) + \mathrm{O}({}^3P)$ at the identical basis and correlation method eliminates that bias ($D_e = 5.3029\text{ eV}$).

4. **Why is `oo_mc_pdft_strict` marked `guard-stopped` instead of `converged`?**
   ??? note "Answer"
       Its orbital-optimization loop reached the $0.50\text{ rad}$ interpretability rotation guard (`max_orb_rotation_rad = 0.5000`, residual $\|\mathbf{g}\| = 0.225$). PHATPSY never labels a safeguard-truncated run converged; unrelaxed `mc_pdft_dzp` is the converged production rung.

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/NO.yaml` for historical reference only, where `net_spin: 0` reflected atom-label balance rather than molecular $2S = 1$) is **non-variational** at covalent bond lengths and is excluded from the localized-VB methodological ladder. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
