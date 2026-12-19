# Dinitrogen ($\mathrm{N}_2$) and Carbon Monoxide ($\mathrm{CO}$): Localized VB Triple Bonds

Dinitrogen ($\mathrm{N}_2$, $D_{\infty h}$, $R_e = 2.0744\text{ Bohr} = 1.0977\text{ \AA}$) and isoelectronic carbon monoxide ($\mathrm{CO}$, $C_{\infty v}$, $R_e = 2.132\text{ Bohr} = 1.1282\text{ \AA}$) form the **Rung 1** closed-shell benchmarks of the PHATPSY 2.0 tutorial ladder. Together they introduce exact-integral **localized valence-bond (LVB)** calculations on a symmetric covalent triple bond ($:\mathrm{N}\equiv\mathrm{N}:$) and a polar **dative-$\pi$ triple bond** represented with **zero formal charges** — including the famous $\mathrm{CO}$ dipole polarity ($\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$).

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **N2 Dinitrogen Triple Bond (Localized VB)** or **CO Carbon Monoxide Dative-π Bond (Localized VB)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, and click **Load Example**. The Console loads `examples/N2_localized_vb.yaml` or `examples/CO_localized_vb.yaml` and selects `POST /api/v1/vb` so you can run the calculation locally (the Fortran 2018 computational core does not run inside the browser).

---

## Included Files

| Role | Path |
| :--- | :--- |
| Primary $\mathrm{N}_2$ LVB YAML deck (`DZ`, `bond_local`, `prolate`) | `examples/N2_localized_vb.yaml` |
| Primary $\mathrm{CO}$ LVB YAML deck (`DZ`, `bond_local`, `prolate`) | `examples/CO_localized_vb.yaml` |
| Heritage $\mathrm{N}_2$ comparison deck (`phatpsy_scf`, `DZP` default) | `examples/n2.yaml` |
| Heritage $\mathrm{CO}$ comparison deck (`phatpsy_scf`, `DZP` default) | `examples/CO.yaml` |
| $\mathrm{N}_2$ pre-baked demonstration stash JSON | `data/diagnostics/notebook_01_n2_prestash.json` |
| $\mathrm{CO}$ pre-baked demonstration stash JSON | `data/diagnostics/notebook_02_co_prestash.json` |
| Read-first $\mathrm{N}_2$ Jupyter notebook (24 cells) | `notebooks/01_N2_dinitrogen.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=01_N2_dinitrogen.ipynb) |
| Read-first $\mathrm{CO}$ Jupyter notebook (24 cells) | `notebooks/02_CO_carbon_monoxide.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=02_CO_carbon_monoxide.ipynb) |
| Automated scientific & schema regression test | `tests/test_n2_co_diatomics.py` |
| Console registration & surface-parity test | `tests/test_n2_co_console_registration.py` |

---

## Why Localized VB & Dative-$\pi$ Bonding Work Here

If you are coming from MO-based methods (HF, DFT, CASSCF, MRCI, or CC), the four core valence-bond (VB) concepts introduced in Rung 1 map directly onto familiar ideas:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Localized VB (`domain_mode: bond_local`)** | In canonical HF or Kohn–Sham DFT, orbitals delocalize over the entire molecule ($\sigma_g, \pi_u$). In localized VB, each orbital is expanded only inside a **declared atomic-orbital domain** and optimized variationally — conceptually closest to **CASSCF with domain-constrained orbitals**. Here `bond_local` restricts each bonding orbital to the bonded pair (`N1`–`N2` or `C1`–`O1`), while keeping direct correspondence to Lewis bonds and lone pairs. |
| **Spin-coupling (`vb_wavefunction: cas`)** | Rather than breaking spin symmetry with a single unrestricted determinant (UHF, which suffers spin contamination) or forcing 50% ionic character in single-determinant RHF, PHATPSY solves a **spin-adapted** multi-configurational wavefunction (`CAS(6e, 6o)`, $n_\alpha = 3, n_\beta = 3$, $400$ determinants, `spin_unrestricted: false`, $S = 0$) over the three active triple-bond pairs using shared spatial orbitals inside the declared domains. |
| **`valence_config` (explicit per-orbital occupations)** | Declares each atom's valence orbitals (`sigma`, `pi`, `delta`, or `lone_pair`), integer `occupation` (`0`, `1`, or `2`), `spin` (`up`, `down`, or `none`), and optional `connect_to` partner. For $\mathrm{N}_2$, each neutral N atom ($5$ valence $e^-$) assigns three singly occupied orbitals (`sigma`, `pi`, `pi`) with alternating spins (`N1` `up`, `net_orbital_spin = +3`; `N2` `down`, `net_orbital_spin = -3`) plus one outward `lone_pair` (`occupation: 2`), giving `net_spin = 0` and `physical_net_spin = 0`. |
| **Dative-$\pi$ bond (no formal charges)** | Standard MO/Lewis diagrams often write $\mathrm{CO}$ as charge-separated $^-\mathrm{C}\equiv\mathrm{O}^+$. PHATPSY instead keeps both atoms **strictly neutral** in `valence_config`: $\mathrm{C}$ ($4$ valence $e^-$) has two spin-paired covalent orbitals (`sigma`, `pi_x`, `occ=1, spin=up`), one **vacant** `pi_y` acceptor (`occ=0, spin=none, connect_to: O1`), and one outward lone pair (`occ=2`); $\mathrm{O}$ ($6$ valence $e^-$) has matching covalent `sigma`, `pi_x` (`occ=1, spin=down`), one **dative donor** `lone_pair` (`occ=2, spin=none, connect_to: C1`), and one outward lone pair (`occ=2`). |

### Neutral `valence_config` for $\mathrm{CO}$ (`examples/CO_localized_vb.yaml`)

| Atom | $Z$ | Val $e^-$ | Orbital 1 ($\sigma$) | Orbital 2 ($\pi_x$) | Orbital 3 ($\pi_y$ dative) | Orbital 4 (outward lone pair) | `net_orbital_spin` |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **`C1`** (`[0, 0, 0]`, `spin: up`) | $6$ | $4$ | `sigma(up, occ=1, ->O1)` | `pi(up, occ=1, ->O1)` | `pi(none, occ=0, ->O1)` *(vacant acceptor)* | `lone_pair(none, occ=2)` | **$+2$** |
| **`O1`** (`[0, 0, 2.132]`, `spin: down`) | $8$ | $6$ | `sigma(down, occ=1, ->C1)` | `pi(down, occ=1, ->C1)` | `lone_pair(none, occ=2, ->C1)` *(dative $\pi$ donor)* | `lone_pair(none, occ=2)` | **$-2$** |

Because both $\mathrm{N}_2$ and $\mathrm{CO}$ share $10$ valence electrons ($2$ doubly occupied `inactive` outward lone pairs + $6$ active bonding electrons in $6$ active orbitals, with $1s^2$ cores held frozen via `core_embedding: unprojected_eri`), both solve an exact-integral `CAS(6e, 6o)` problem ($400$ determinants). Diagonalizing the spin-summed active 1-RDM yields **natural orbital occupations (NOONs)**: values close to `2` or `0` are weakly correlated (HF-like), while fractional deviations quantify **static correlation** across the $\sigma$ and $\pi$ bonds.

---

## Basis Set & Method Framing

Both primary Rung 1 decks run `method: localized_vb` with exact two-center prolate-spheroidal STO integrals (`integral_backend: prolate`), `domain_mode: bond_local`, `vb_wavefunction: cas`, `core_embedding: unprojected_eri`, `environment_embedding: exact_joint_pk`, `spin_unrestricted: false`, and an explicit Clementi–Roetti **`DZ`** basis (`control.default_basis: DZ` and per-atom `basis: DZ`).

| Deck | Role | Method | Basis | Geometry (Bohr) |
| :--- | :--- | :--- | :--- | :--- |
| `examples/N2_localized_vb.yaml` | **Primary (LVB-first)** | `localized_vb` (`cas`, `bond_local`, `prolate`) | **`DZ`** *(explicit)* | `N1` `[0, 0, 1.0372]`, `N2` `[0, 0, -1.0372]` ($R = 2.0744$) |
| `examples/CO_localized_vb.yaml` | **Primary (LVB-first)** | `localized_vb` (`cas`, `bond_local`, `prolate`) | **`DZ`** *(explicit)* | `C1` `[0, 0, 0]`, `O1` `[0, 0, 2.132]` ($R = 2.132$) |
| `examples/n2.yaml` | Heritage comparison | `phatpsy_scf` (`PhatpsyDriver`) | **`DZP`** *(driver default)* | Same as `N2_localized_vb.yaml` ($R = 2.0744$) |
| `examples/CO.yaml` | Heritage comparison | `phatpsy_scf` (`PhatpsyDriver`) | **`DZP`** *(driver default)* | Same as `CO_localized_vb.yaml` ($R = 2.132$) |

!!! info "Method Limits, Basis Choice & Dynamic-Correlation Offset"
    - **Explicit `DZ` vs. API default `ADF-TZP`:** `ControlConfig.localized_vb()` defaults to `ADF-TZP` when a basis is omitted. Both Rung 1 reference decks pin `DZ` explicitly for fast, reproducible parity with the pre-baked demonstration stashes.
    - **Static vs. dynamic correlation ($D_e$ offset):** Bare `LocalizedVB` (`CAS(6e, 6o)`) captures **static (nondynamical) correlation** across the triple bond, which resolves the $\mathrm{CO}$ dipole sign reversal of uncorrelated HF, but **omits dynamic (short-range) correlation** and uses an unpolarized `DZ` basis. Consequently, computed dissociation energies sit below experiment: $\mathrm{N}_2$ $D_e = 5.658\text{ eV}$ vs. experimental $9.91\text{ eV}$ ($D_0 = 9.759\text{ eV}$; total energy $-109.003840\text{ Ha}$ vs. exact non-relativistic $\approx -109.542\text{ Ha}$), and $\mathrm{CO}$ $D_e = 8.231\text{ eV}$ vs. experimental $11.23\text{ eV}$ ($D_0 = 11.087\text{ eV}$). To recover dynamic correlation, see [MC-PDFT & OO-MC-PDFT](mc_pdft.md) or [Local Pair-Domain PT2](pair_domain_pt2.md).
    - **Heritage `phatpsy_scf` comparison is non-variational:** The 1978 single-center spherical model-potential engine (`examples/n2.yaml`, `examples/CO.yaml`, `DZP` with D3 `free_2exp` exponents) is retained strictly for comparison and analytical CPHF/EOM demonstrations. Its functional is non-variational at covalent bond lengths (yielding softened BFGS minima, a flipped $\mathrm{CO}$ dipole sign $\mu_z = -0.380\text{ D}$, and negative asymptotic $\mathrm{CO}$ $D_e = -7.573\text{ eV}$).
    - **Dipole sign convention:** PHATPSY uses the standard physics convention $\boldsymbol{\mu} = \sum_A Z_A \mathbf{R}_A - \sum_i \langle \mathbf{r}_i \rangle$ (pointing from negative to positive charge). With `C1` at $z = 0$ and `O1` at $z = +2.132\text{ Bohr}$, a positive $\mu_z > 0$ means $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$ (matching experiment).

### Headline Computed Quantities (`DZ`, `bond_local`, `prolate`, `THREADS=1`)

**$\mathrm{N}_2$ at $R = 2.0744\text{ Bohr}$** (`data/diagnostics/notebook_01_n2_prestash.json`):

- **Total energy:** $E = -109.003840\text{ Ha}$ *(heritage `phatpsy_scf` `DZP`: $-108.858649\text{ Ha}$ at $R_e$; $-108.929078\text{ Ha}$ at $R_{\mathrm{opt}} = 2.3287\text{ Bohr}$; exact non-rel. $\approx -109.542\text{ Ha}$)*.
- **Virial ratio:** $-V/T = 1.9923$ ($|-V/T - 2.0| = 0.0077$).
- **Dissociation energy:** $D_e = 5.658\text{ eV}$ *(bare `CAS`, no dynamic correlation; expt $9.91\text{ eV}$, $D_0 = 9.759\text{ eV}$)*.
- **Permanent dipole:** $\mu = 1.92 \times 10^{-7}\text{ D}$ *(zero within numerical precision; expt $0.000\text{ D}$)*.
- **Active space & NOONs:** `CAS(6e, 6o)`, $400$ determinants, `[1.9807, 1.9373, 1.9373, 0.0627, 0.0627, 0.0194]`.

**$\mathrm{CO}$ at $R = 2.132\text{ Bohr}$** (`data/diagnostics/notebook_02_co_prestash.json`):

- **Total energy:** $E = -112.793971\text{ Ha}$ *(heritage `phatpsy_scf` `DZP`: $-112.054746\text{ Ha}$ at $R_e$; $-112.307970\text{ Ha}$ at $R_{\mathrm{opt}} = 3.2553\text{ Bohr}$)*.
- **Virial ratio:** $-V/T = 1.9928$ ($|-V/T - 2.0| = 0.0072$).
- **Dissociation energy:** $D_e = 8.231\text{ eV}$ *(bare `CAS`, no dynamic correlation; expt $11.23\text{ eV}$, $D_0 = 11.087\text{ eV}$)*.
- **Permanent dipole:** $\mu = 0.1271\text{ D}$ ($\mu_z = +0.05000\text{ a.u.}$, $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$; expt $0.112\text{ D}$, $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$).
- **Active space & NOONs:** `CAS(6e, 6o)`, $400$ determinants, `[1.9815, 1.9573, 1.9573, 0.0426, 0.0426, 0.0186]`.

---

## Numerical Reproducibility & Tolerances

Cross-platform checks in `tests/test_n2_co_diatomics.py` match the `provenance.tolerances` block of both pre-baked stashes and separate algebraic checks from live orbital-optimization checks rather than asserting exact floating-point equality (`==`):

| Check | Tolerance | Numerical Mechanism |
| :--- | :--- | :--- |
| **Algebraic invariants** (NOON sum $= 6$, dipole norm conversion) | $\max(10^{-12},\; 128\,\varepsilon\,\lvert\text{scale}\rvert)$ | Covers 1–2 ULP rounding differences in summation and Euclidean norm between macOS Accelerate and Linux OpenBLAS. |
| **Live single-point energy** (`run_localized_vb`) | `1e-5 Ha` | Orbital-optimization gradient stopping threshold (`control.convergence = 1e-6`, `max_cycles = 200`): 1-ULP SIMD/BLAS differences across Accelerate and OpenBLAS shift the stopping point by $\sim 10^{-14}$–$10^{-9}\text{ Ha}$ (observed `5.68e-14 Ha` on $\mathrm{N}_2$, `2.33e-9 Ha` on $\mathrm{CO}$). |
| **Virial ratio (`-V/T`)** | `1e-4` | Propagated from the same orbital-optimization stopping precision onto kinetic and potential energy expectation values ($-V/T$ is sensitive to small $O(10^{-6})$ orbital rotations). |
| **Dipole moment ($\mu$)** | `1e-4 D` | One-electron expectation values are first-order sensitive to orbital-rotation stopping precision (unlike the variational energy, which is second-order). |
| **Binding energy ($D_e$)** | `1e-3 eV` | Propagated from the `1e-5 Ha` energy tolerance ($\approx 2.7 \times 10^{-4}\text{ eV}$) plus atomic-reference subtraction. |
| **Legacy BFGS bond length / harmonic frequency** | `1e-4 Bohr` / `1.0 cm^-1` | Quasi-Newton geometry-optimization stopping threshold and central finite-difference Hessian of CPHF-relaxed gradients (demonstrated in Part II of Notebooks 01 and 02). |

Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` (`THREADS=1`) when regenerating locally; the notebooks set these automatically before importing NumPy.

---

## Quick Usage

Run either canonical deck from the command line:

```bash
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/N2_localized_vb.yaml -o n2_vb_results.json
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/CO_localized_vb.yaml -o co_vb_results.json
```

Load a canonical deck and run it in Python (~7 s for $\mathrm{N}_2$, ~12 s for $\mathrm{CO}$ at `THREADS=1`):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb

for name in ("N2_localized_vb.yaml", "CO_localized_vb.yaml"):
    deck = CalculationDeck.from_yaml((Path("examples") / name).read_text(encoding="utf-8"))
    state = run_localized_vb(deck, quiet=True)
    print(
        f"{name}: E = {state['total_energy']:.6f} Ha | "
        f"-V/T = {state['virial_ratio']:.4f} | "
        f"mu = {state['dipole_moment_debye']:.4f} D | "
        f"D_e = {state['binding_energy_ev']:.3f} eV"
    )
```

---

## Check Your Understanding

1. **Why do both $\mathrm{N}_2$ and $\mathrm{CO}$ have `CAS(6e, 6o)` with $400$ determinants, even though $\mathrm{CO}$ has a dative $\pi$ bond instead of a symmetric covalent $\pi$ bond?**
   ??? note "Answer"
       Both molecules have $14$ total electrons: $4$ in the frozen $1s^2$ cores, $4$ in the two doubly occupied `inactive` outward lone pairs, and $6$ in the three triple-bond pairs ($\sigma, \pi_x, \pi_y$). For $n_\alpha = 3$ and $n_\beta = 3$ in $6$ active spatial orbitals, the spin-restricted determinant count is $\binom{6}{3} \times \binom{6}{3} = 20 \times 20 = 400$. In $\mathrm{CO}$, the dative $\pi_y$ bond contributes $2$ electrons from $\mathrm{O}$ and $0$ from $\mathrm{C}$ (still $2$ electrons in $2$ active $\pi_y$ orbitals).

2. **Why is the $\mathrm{N}_2$ `LocalizedVB` binding energy ($5.658\text{ eV}$) $4.25\text{ eV}$ below the experimental value ($9.91\text{ eV}$)?**
   ??? note "Answer"
       The canonical Rung 1 deck runs bare `CAS(6e, 6o)` in an unpolarized `DZ` basis. It captures static correlation across the breaking triple bond, but omits **dynamic (short-range) electron correlation** and higher-angular-momentum polarization functions ($3d, 4f$). Adding `OO-MC-PDFT` or `OO-PT2` recovers dynamic correlation (see [MC-PDFT & OO-MC-PDFT](mc_pdft.md) and [Local Pair-Domain PT2](pair_domain_pt2.md)).

3. **With `C1` at $z = 0$ and `O1` at $z = +2.132\text{ Bohr}$, why does $\mu_z = +0.05000\text{ a.u.}$ ($0.1271\text{ D}$) confirm the experimental $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$ polarity?**
   ??? note "Answer"
       In the physics convention $\boldsymbol{\mu} = \sum_A Z_A \mathbf{R}_A - \sum_i \langle \mathbf{r}_i \rangle$, the dipole vector points from the negative end to the positive end. Because $\mu_z > 0$ points from `C1` ($z = 0$) toward `O1` ($z = +2.132$), carbon carries the slight negative charge ($\mathrm{C}^{\delta-}$) and oxygen carries the slight positive charge ($\mathrm{O}^{\delta+}$). By contrast, legacy `phatpsy_scf` gives $\mu_z = -0.380\text{ D}$ (the inverted $\mathrm{O}^{\delta-}\mathrm{C}^{\delta+}$ polarity).

4. **What is the difference between `examples/N2_localized_vb.yaml` and `examples/n2.yaml`?**
   ??? note "Answer"
       `examples/N2_localized_vb.yaml` is the primary, self-contained LVB deck with an explicit `control:` block (`method: localized_vb`, `vb_wavefunction: cas`, `domain_mode: bond_local`, `integral_backend: prolate`, `default_basis: DZ`). `examples/n2.yaml` omits `control:` and serves as the heritage `phatpsy_scf` comparison deck (which defaults to `DZP` and D3 `free_2exp` exponents under `PhatpsyDriver`).
