# Nitric Oxide ($\mathrm{NO}$): Open-Shell Doublet Radical ($X\,{}^2\Pi$)

Nitric oxide ($\mathrm{NO}$, $15$ electrons, $C_{\infty v}$, experimental $R_e = 2.1747\text{ Bohr} = 1.1508\text{ \AA}$) is the **Rung 2a open-shell radical** tutorial in PHATPSY 2.0. Its single unpaired electron occupies a $\pi^*$ orbital — giving a formal bond order of $2.5$ and an $X\,{}^2\Pi$ doublet ground state ($2S = 1$, $2S + 1 = 2$) — and serves as the gas-phase **diabatic precursor** to the flagship $\mathrm{NO}/\mathrm{Ni}(100)$ chemisorption study (Notebooks 07 and 10).

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **NO Open-Shell Doublet Radical (X²Π)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, and click **Load Example**. The Console loads `examples/NO_localized_vb.yaml` and selects `POST /api/v1/vb` so you can run the `MaskedVB` calculation locally (the Fortran 2018 computational core does not run inside the browser).

---

## Included Files

| Role | Path |
| :--- | :--- |
| Canonical `MaskedVB` YAML deck (`DZP/STO-6G`, `R = 2.1747 Bohr`) | `examples/NO_localized_vb.yaml` |
| Heritage comparison YAML deck (`phatpsy_scf`, atom-label spin) | `examples/NO.yaml` |
| Gas-phase benchmark runner script | `tools/run_no_ni100_dissociation.py` |
| Gas-phase benchmark dataset (`SZ`/`SZP`/`DZP` + 12-point PECs) | `data/no_ni100_dissociation/stage1_gas_benchmarks.json` |
| Read-first Jupyter notebook (14 cells) | `notebooks/13_NO_open_shell_radical.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=13_NO_open_shell_radical.ipynb) |
| Automated scientific & schema regression test | `tests/test_no_open_shell_radical.py` |
| Console registration & surface-parity test | `tests/test_no_console_registration.py` |

---

## Why Open-Shell Localized VB Works Here

If you are coming from MO-based methods (HF, DFT, CASSCF, MRCI, or CC), the five core valence-bond (VB) ideas introduced in Rung 2a map directly onto familiar concepts:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Open-shell radical (`MaskedVB` vs. UHF)** | In unrestricted Hartree–Fock (UHF), treating an odd-electron radical lets $\alpha$ and $\beta$ spatial orbitals relax independently, introducing **spin contamination** ($\langle S^2 \rangle > 0.75$). In PHATPSY's `MaskedVB` (`vb_wavefunction: cas`, `spin_unrestricted: false`), a shared set of spin-restricted spatial orbitals is optimized inside declared atomic-orbital domains (`domain_mode: bond_local`) and coupled through an exact spin-adapted active-space CI problem (`CAS(7e, 6o)`, $n_\alpha = 4, n_\beta = 3$, $\binom{6}{4}\binom{6}{3} = 300$ determinants, $2S + 1 = 2$). |
| **Spin-coupling (`valence_config`)** | Rather than leaving orbital occupations implicit in an aufbau filling, `valence_config` declares each atom's valence orbitals (`sigma`, `pi`, `delta`, or `lone_pair`), integer `occupation` (`0`, `1`, or `2`), `spin` (`up`, `down`, or `none`), and optional `connect_to` bonding partner. Opposite-spin singly occupied orbitals pair into covalent bonds, while the unpaired spin establishes the molecular doublet. |
| **Two-center three-electron ($2c\text{-}3e$) $\pi$ bond** | Across $\mathrm{N}\text{–}\mathrm{O}$, the $11$ valence electrons form one $\sigma$ bond ($2e$), one standard $\pi$ bond ($2e$), two outward `inactive` lone pairs ($4e$), and one **three-electron $\pi$ bond** ($3e$, resonating between $:\dot{\mathrm{N}}\text{–}\ddot{\mathrm{O}}:$ and $:\ddot{\mathrm{N}}\text{–}\dot{\mathrm{O}}:$). Because nitrogen is less electronegative than oxygen, the unpaired spin density localizes predominantly on $\mathrm{N}$ (`0.6596` vs. `0.3404` on $\mathrm{O}$ by Löwdin analysis). |
| **Diabatic precursor to $\mathrm{NO}/\mathrm{Ni}(100)$** | A **diabatic state** keeps a fixed localized electronic and spin configuration as nuclei move, whereas an **adiabatic state** is an exact Hamiltonian eigenstate that mixes configurations at avoided crossings. Because `MaskedVB` holds the odd-electron $\mathrm{NO}$ doublet ($X\,{}^2\Pi$) in a declared localized domain, this standalone molecule is the clean diabatic building block that couples with ferromagnetic $\mathrm{Ni}(100)$ $3d$ electrons during chemisorption and crosses onto the dissociated $\mathrm{N}^* + \mathrm{O}^*$ state in Notebooks 07 and 10 (see also [LiF Diabatic Crossing](lif_diabatic_crossing.md) for a textbook two-state avoided crossing). |
| **Natural orbital occupations (NOONs)** | Eigenvalues of the spin-summed active 1-RDM. Occupations close to `2` or `0` are weakly correlated (HF-like), `~1.0` identifies the singly occupied $\pi^*$ radical orbital (`1.0215`), and small fractional weights (`0.0239–0.0702`) measure **static (nondynamical) correlation** across the $\mathrm{N}\text{–}\mathrm{O}$ bond. |

### Explicit Spin Framing: `net_spin` vs. `physical_net_spin`

PHATPSY tracks two related spin fields on a `CalculationDeck`:

| Deck | `net_spin` | `physical_net_spin` | Atom labels (`N1`, `O1`) | Why |
| :--- | :---: | :---: | :--- | :--- |
| `examples/NO_localized_vb.yaml` | **`1`** | **`1`** | `up`, `down` | `MaskedVB` / `LocalizedVB` uses `net_spin` directly as $2S = n_\alpha - n_\beta = 1$ (doublet, $2S + 1 = 2$). |
| `examples/NO.yaml` | `0` | **`1`** | `up`, `down` | Heritage `phatpsy_scf` convention where `net_spin` defaults to the atom-label balance ($n_\uparrow - n_\downarrow = 1 - 1 = 0$), while `physical_net_spin: 1` records the true molecular $2S = \sum_A \mathrm{net\_orbital\_spin}_A = (+1) + (0) = 1$. |

Always set **`net_spin: 1`** (and `physical_net_spin: 1`) when running open-shell doublet $\mathrm{NO}$ with `method: masked_vb` or `localized_vb`.

### Neutral `valence_config` for $\mathrm{NO}$ (`examples/NO_localized_vb.yaml`)

| Atom | $Z$ | Val $e^-$ | Orbital 1 ($\sigma$) | Orbital 2 ($\pi$) | Orbital 3 ($\pi$) | Orbital 4 (outward lone pair) | `net_orbital_spin` |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **`N1`** (`[0, 0, 0]`, `spin: up`) | $7$ | $5$ | `sigma(up, occ=1, ->O1)` | `pi(down, occ=1, ->O1)` | `pi(up, occ=1, ->O1)` | `lone_pair(none, occ=2)` | **$+1$** |
| **`O1`** (`[0, 0, 2.1747]`, `spin: down`) | $8$ | $6$ | `sigma(down, occ=1, ->N1)` | `pi(up, occ=1, ->N1)` | `lone_pair(none, occ=2)` | `lone_pair(none, occ=2)` | **$0$** |

---

## Basis Set & Method Framing

The canonical deck `examples/NO_localized_vb.yaml` runs `method: masked_vb` with `vb_wavefunction: cas`, `domain_mode: bond_local`, `core_embedding: exact_backprojected`, `environment_embedding: none`, `integral_backend: sto_ng` (`sto_ng_primitives: 6`), `spin_unrestricted: false`, and an explicit **`DZP`** basis (`control.default_basis: DZP` and per-atom `basis: DZP`).

| Deck | Role | Method | Basis | Geometry (Bohr) |
| :--- | :--- | :--- | :--- | :--- |
| `examples/NO_localized_vb.yaml` | **Primary (LVB-first)** | `masked_vb` (`cas`, `bond_local`, `STO-6G`, `exact_backprojected`) | **`DZP`** *(explicit)* | `N1` `[0, 0, 0]`, `O1` `[0, 0, 2.1747]` ($R = 2.1747$) |
| `examples/NO.yaml` | Heritage comparison | `phatpsy_scf` (`PhatpsyDriver`) | **`DZP`** *(driver default)* | Same as `NO_localized_vb.yaml` ($R = 2.1747$) |

!!! info "Method Limits, Basis Choice & Dynamic-Correlation Offset"
    - **Explicit `DZP` vs. API default `ADF-TZP`:** `ControlConfig.localized_vb()` defaults to `ADF-TZP` when a basis is omitted. `examples/NO_localized_vb.yaml` sets `DZP` explicitly for direct parity with `data/no_ni100_dissociation/stage1_gas_benchmarks.json`.
    - **Static vs. dynamic correlation ($D_e$ offset):** Bare `MaskedVB` (`CAS(7e, 6o)`) captures **static correlation** across the breaking $\mathrm{N}\text{–}\mathrm{O}$ bond (dissociating smoothly to separated atoms at $R = 8.0\text{ Bohr}$, unlike RHF), but **omits dynamic (short-range) correlation**. Consequently, bare `DZP/STO-6G` yields $D_e = 4.872\text{ eV}$ at optimized $R_e = 2.2216\text{ Bohr}$ ($4.842\text{ eV}$ vertical at $R_{\mathrm{expt}} = 2.1747\text{ Bohr}$) versus experimental $D_e = 6.61\text{ eV}$ (a $-1.74\text{ eV}$ offset), along with $\omega_e = 1842.88\text{ cm}^{-1}$ vs. $1904.2\text{ cm}^{-1}$. To recover dynamic correlation, see [MC-PDFT & OO-MC-PDFT](mc_pdft.md) or [Local Pair-Domain PT2](pair_domain_pt2.md).
    - **Consistent STO-6G isolated-atom reference for $D_e$:** The benchmark dataset computes $D_e$ against STO-6G isolated atoms (`E(N) + E(O) = -129.165953 Ha` in `DZP`). By contrast, `run_localized_vb`'s built-in `separated_atoms_energy` (`-129.202745 Ha`) uses uncontracted STO atoms — mixing the two introduces a $\sim 1.00\text{ eV}$ basis-contraction offset (`3.841 eV` vs. `4.842 eV` at $R = 2.1747\text{ Bohr}$). Always subtract isolated atoms evaluated with the same integral backend.
    - **Equivalent solver settings vs. benchmark script:** `examples/NO_localized_vb.yaml` sets `convergence: 1.0e-8`, `max_cycles: 400`, and explicit `valence_config`, whereas `tools/run_no_ni100_dissociation.py` uses `convergence: 1.0e-7`, `max_cycles: 250`, and auto-constructed active-space specs. Both converge to the same minimum (`-129.34388382 Ha` at $R = 2.1747\text{ Bohr}$; observed difference `4.85e-9 Ha`, i.e. 8-decimal JSON rounding).
    - **Heritage `phatpsy_scf` comparison is non-variational:** The 1978 single-center spherical model-potential engine (`examples/NO.yaml`, `DZP` default) is retained strictly for comparison. Its functional is approximate and non-variational at covalent bond lengths (`E = -129.034409 Ha`, `-V/T = 1.9804`).
    - **Dipole sign convention:** PHATPSY uses the standard physics convention $\boldsymbol{\mu} = \sum_A Z_A \mathbf{R}_A - \sum_i \langle \mathbf{r}_i \rangle$ (pointing from negative to positive charge). With `N1` at $z = 0$ and `O1` at $z = +2.1747\text{ Bohr}$, $\mu_z = +0.10660\text{ a.u.} > 0$ ($\mu = 0.2710\text{ D}$) points from $\mathrm{N}$ toward $\mathrm{O}$, reproducing the experimental $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$ polarity (experiment: $0.159\text{ D}$).

### Headline Computed Quantities (`DZP/STO-6G`, `bond_local`, `THREADS=1`)

**Canonical single point at $R = 2.1747\text{ Bohr}$** (`examples/NO_localized_vb.yaml`, matching `no_pec.DZP` in `stage1_gas_benchmarks.json`):

- **Total energy:** $E = -129.343884\text{ Ha}$ *(exact JSON entry `-129.34388382 Ha`; heritage `phatpsy_scf` `DZP`: $-129.034409\text{ Ha}$)*.
- **Virial ratio:** $-V/T = 1.9941$ ($|-V/T - 2.0| = 0.0059$).
- **Permanent dipole:** $\mu = 0.2710\text{ D}$ ($\mu_z = +0.10660\text{ a.u.}$, $\mathrm{N}^{\delta-}\mathrm{O}^{\delta+}$; expt $0.159\text{ D}$).
- **Spin state & active space:** doublet ($2S + 1 = 2$, `net_spin = 1`, `physical_net_spin = 1`), `CAS(7e, 6o)`, $n_\alpha = 4, n_\beta = 3$, $300$ determinants.
- **Active NOONs:** `[1.9774, 1.9765, 1.9304, 1.0215, 0.0702, 0.0239]` *(sum $= 7.0000$)*.
- **Löwdin atomic spin populations:** `N1 = 0.6596`, `O1 = 0.3404` *(sum $= 1.0000$)*.
- **Vertical binding energy (vs. STO-6G atoms):** $4.842\text{ eV}$ *(dataset `rel_to_atoms_ev = -4.8418 eV`; Mayer bond order `2.1495`)*.
- **Smooth dissociation limit ($R = 8.0\text{ Bohr}$):** $E = -129.165957\text{ Ha}$ vs. separated STO-6G atoms $-129.165953\text{ Ha}$ (Mayer bond order `0.0001`).

**Basis-set ladder (optimized geometries from `data/no_ni100_dissociation/stage1_gas_benchmarks.json`):**

| Calculation | Basis | $R$ (Bohr) | $E_{\text{total}}$ (Ha) | $-V/T$ | $\mu$ (D) | $D_e$ (eV) | $\omega_e$ ($\text{cm}^{-1}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Canonical `MaskedVB` (single point)** | **`DZP`** | $2.1747$ | $-129.343884$ | $1.9941$ | $0.2710$ | $4.842$ | — |
| `MaskedVB` (optimized) | `DZP` | $2.2216$ | $-129.345007$ | $1.9949$ | $0.2329$ | $4.872$ | $1842.88$ |
| `MaskedVB` (optimized) | `SZP` | $2.2964$ | $-128.947571$ | $2.0085$ | $0.4591$ | $4.915$ | $1769.65$ |
| `MaskedVB` (optimized) | `SZ` | $2.4078$ | $-128.894749$ | $2.0067$ | $0.4527$ | $3.479$ | $1632.59$ |
| Heritage `phatpsy_scf` (`examples/NO.yaml`) | `DZP` | $2.1747$ | $-129.034409$ | $1.9804$ | — | — | — |
| Experiment (NIST / Herzberg) | — | $2.1747$ | — | $2.0000$ | $0.159$ | $6.61$ | $1904.2$ |

---

## Numerical Reproducibility & Tolerances

Cross-platform checks in `tests/test_no_open_shell_radical.py` separate exact algebraic checks from live orbital-optimization checks rather than asserting exact floating-point equality (`==`):

| Check | Tolerance | Numerical Mechanism |
| :--- | :--- | :--- |
| **Algebraic invariants** (NOON sum $= 7$, spin-population sum $= 1$, dipole CODATA norm) | $\max(10^{-12},\; 128\,\varepsilon\,\lvert\text{scale}\rvert)$ | Covers 1–2 ULP rounding differences in summation, symmetric orthogonalization, and Euclidean norm across macOS Accelerate and Linux OpenBLAS. |
| **Live single-point energy** (`run_localized_vb` vs. `no_pec.DZP`) | `1e-5 Ha` | Orbital-optimization gradient stopping threshold (`control.convergence = 1e-8`, `max_cycles = 400`, vs. `1e-7` / `250` in the benchmark runner) plus 8-decimal JSON rounding (observed difference `4.85e-9 Ha`). |
| **Virial ratio (`-V/T`)** | `1e-4` | Propagated from orbital-rotation stopping precision onto kinetic and potential energy expectation values ($-V/T$ is sensitive to small orbital rotations). |
| **Dipole moment ($\mu$)** | `1e-4 D` | One-electron expectation values are first-order sensitive to orbital-rotation stopping precision (unlike the variational energy, which is second-order). |
| **Active NOONs & Löwdin spin populations** | `1e-3` | 1-RDM eigenvalues and orthogonalized spin populations against 4-decimal rounded dataset entries; covers small basis-rotation stopping differences across BLAS backends. |
| **Binding energy ($D_e$) vs. dataset** | `1e-3 eV` | Propagated from `1e-5 Ha` energy tolerance ($\approx 2.7 \times 10^{-4}\text{ eV}$) plus 6–8 decimal JSON rounding of `total_energy_ha` and `separated_atoms_ha`. |

Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` (`THREADS=1`) when regenerating locally; the notebook sets these automatically before importing NumPy.

---

## Quick Usage

Run the canonical deck from the command line:

```bash
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/NO_localized_vb.yaml -o no_vb_results.json
```

Or load the canonical deck and inspect the `MaskedVB` result in Python (~5 s at `THREADS=1`):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb

deck = CalculationDeck.from_yaml(
    Path("examples/NO_localized_vb.yaml").read_text(encoding="utf-8")
)
state = run_localized_vb(deck, quiet=True)
print(f"E = {state['total_energy']:.6f} Ha | -V/T = {state['virial_ratio']:.4f}")
print(f"Multiplicity (2S+1) = {state['ispin']} | mu = {state['dipole_moment_debye']:.4f} D")
print(f"Active NOONs = {[round(float(x), 4) for x in state['active_natural_occupations']]}")
```

---

## Check Your Understanding

1. **Why does `examples/NO_localized_vb.yaml` set `net_spin: 1` while the heritage deck `examples/NO.yaml` has `net_spin: 0`?**
   ??? note "Answer"
       `MaskedVB` and `LocalizedVB` read `net_spin` directly as $2S = n_\alpha - n_\beta$, so a doublet radical ($S = 1/2$, $2S + 1 = 2$) requires `net_spin: 1`. In the heritage `phatpsy_scf` convention (`examples/NO.yaml`), `net_spin` defaults to the atom-label balance ($n_\uparrow - n_\downarrow = 1 - 1 = 0$), while `physical_net_spin: 1` records the true molecular $2S = \sum_A \mathrm{net\_orbital\_spin}_A = (+1) + (0) = 1$.

2. **How do we get `CAS(7e, 6o)` and $300$ determinants for a 15-electron molecule?**
   ??? note "Answer"
       Subtract the $4$ frozen $1s^2$ core electrons (`exact_backprojected`) and the $4$ electrons in the two doubly occupied `inactive` outward lone pairs ($15 - 4 - 4 = 7$ active electrons in $6$ active orbitals: $\sigma, \sigma^*, \pi_x, \pi_x^*, \pi_y, \pi_y^*$). With $2S = 1$, $n_\alpha = 4$ and $n_\beta = 3$, giving $\binom{6}{4} \times \binom{6}{3} = 15 \times 20 = 300$ spin-restricted determinants.

3. **Why is `MaskedVB`'s `DZP/STO-6G` dissociation energy ($4.872\text{ eV}$) $1.74\text{ eV}$ below experiment ($6.61\text{ eV}$)?**
   ??? note "Answer"
       Bare `MaskedVB` captures **static correlation** across the valence active space (so $\mathrm{NO}$ dissociates smoothly to separated atoms), but omits **dynamic (short-range) electron correlation** and larger polarization/diffuse shells. Post-VB `OO-MC-PDFT` or `OO-PT2` recovers dynamic correlation.

4. **Why is the standalone $\mathrm{NO}$ doublet called a *diabatic precursor* to $\mathrm{NO}/\mathrm{Ni}(100)$?**
   ??? note "Answer"
       A diabatic state preserves a fixed localized electronic and spin configuration across geometries rather than mixing with other states at avoided crossings. Keeping $\mathrm{NO}$'s unpaired $2c\text{-}3e$ $\pi^*$ electron inside its declared localized domain lets it couple cleanly with ferromagnetic $\mathrm{Ni}(100)$ $3d$ electrons during chemisorption and cross onto the dissociated $\mathrm{N}^* + \mathrm{O}^*$ surface state.
