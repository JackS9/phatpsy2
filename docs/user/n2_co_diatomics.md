# Dinitrogen ($\mathrm{N}_2$) and Carbon Monoxide ($\mathrm{CO}$): Localized VB Triple Bonds

Dinitrogen ($\mathrm{N}_2$, $D_{\infty h}$, experimental $r_e = 2.0744\text{ Bohr}$) and isoelectronic carbon monoxide ($\mathrm{CO}$, $C_{\infty v}$, experimental $r_e = 2.132\text{ Bohr}$) are the closed-shell triple-bond showcase systems in PHATPSY 2.0. Starting from a single science-only YAML deck per molecule, you can step one methodological variable at a time from strictly one-center valence bond (`l0_strict_1c`) through basis-set convergence (`SZ → DZ → DZP → ADF-TZP`), delocalized orbital-optimized CAS (`oo_cas_dzp`), and mutually exclusive dynamic correlation (`mc_pdft_dzp` or `pt2_dzp`) — comparing directly against verified experimental benchmarks and same-basis PySCF references.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **N2 Dinitrogen Triple Bond (Localized VB)** or **CO Carbon Monoxide Dative-π Bond (Localized VB)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, pick a named preset in the **Calculation Level Preset** selector (which displays the exact YAML diff), and click **Run** on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Science-only canonical YAML decks (`DZP` default) | `examples/N2_localized_vb.yaml`, `examples/CO_localized_vb.yaml` |
| Unified showcase ladder datasets (13 rungs each) | `data/showcase/n2_showcase.json`, `data/showcase/co_showcase.json` |
| Standalone showcase dataset generators | `tools/generate_n2_showcase.py`, `tools/generate_co_showcase.py` |
| Sourced experimental benchmarks (schema 2.0) | `data/validation_baselines/experimental_benchmarks.json` |
| Read-first Jupyter notebooks (JupyterLite, no Pyodide) | `notebooks/01_N2_dinitrogen.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=01_N2_dinitrogen.ipynb)<br>`notebooks/02_CO_carbon_monoxide.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=02_CO_carbon_monoxide.ipynb) |
| Automated dataset & console regression tests | `tests/test_diatomic_showcase_datasets.py`, `tests/test_n2_co_diatomics.py`, `tests/test_n2_co_console_registration.py` |

---

## Why Localized VB & Dative-$\pi$ Bonding Work Here

If you are fluent in MO-based quantum chemistry (HF, DFT, CASSCF, NEVPT2, CCSD(T)), the valence-bond (VB) concepts used here map directly onto familiar ideas:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Localized VB (`domain_mode: bond_local`)** | Like **CASSCF with domain-constrained orbitals**: each orbital is expanded only inside a declared set of atomic-orbital centers (`N1`–`N2` or `C1`–`O1` for bonds, single center for cores/lone pairs) and optimized variationally. By comparing `lvb_dzp` (`bond_local`) against unconstrained `oo_cas_dzp` (`delocalized`) in the same basis and active space, you directly **price the energetic cost of localization**. |
| **Spin-adapted active space (`CAS(6e, 6o)`)** | Rather than breaking spin symmetry with UHF or forcing equal covalent/ionic weight in RHF, PHATPSY solves a spin-restricted (`spin_unrestricted: false`, $S = 0$) active-space CI over the three triple-bond pairs ($n_\alpha = 3, n_\beta = 3$, $\binom{6}{3}^2 = 400$ determinants) with shared spatial orbitals inside their declared domains. |
| **`valence_config` (explicit per-orbital occupations)** | Declares each atom's valence orbitals (`sigma`, `pi`, `lone_pair`), integer `occupation` (`0`, `1`, `2`), `spin` (`up`, `down`, `none`), and optional `connect_to` partner. For $\mathrm{N}_2$, each neutral $\mathrm{N}$ ($5$ valence $e^-$) contributes three singly occupied bonding orbitals with alternating spins plus one outward lone pair (`net_spin = 0`). |
| **Neutral dative-$\pi$ bond in $\mathrm{CO}$** | Instead of writing charge-separated $^-\mathrm{C}\equiv\mathrm{O}^+$, PHATPSY keeps both atoms **strictly neutral with zero formal charges** in `valence_config`: $\mathrm{C}$ ($4$ valence $e^-$) provides two covalent orbitals (`sigma`, `pi_x`, `occ=1, spin=up`), one **vacant** `pi_y` acceptor (`occ=0, spin=none, connect_to: O1`), and one outward lone pair (`occ=2`); $\mathrm{O}$ ($6$ valence $e^-$) provides matching covalent `sigma`, `pi_x` (`occ=1, spin=down`), one **dative donor** `lone_pair` (`occ=2, spin=none, connect_to: C1`), and one outward lone pair (`occ=2`). |
| **Dynamic correlation (MC-PDFT vs. Pair-Domain PT2)** | Bare `CAS(6e, 6o)` captures static correlation across the breaking triple bond (fixing the RHF dipole sign error on $\mathrm{CO}$) but omits short-range dynamic correlation. PHATPSY provides two **mutually exclusive** post-VB correlation paths — on-top pair-density functional theory (**MC-PDFT**, `ftPBE`, grid level 4) or **local pair-domain PT2** (`tier_1`) — which are **never summed**. |

---

## See It: Pre-Baked Top Rung vs. Experiment

All numbers below are read directly from `data/showcase/n2_showcase.json`, `data/showcase/co_showcase.json`, and `data/validation_baselines/experimental_benchmarks.json`. Every rung uses all-electron STO-6G integrals and separated ground-state atoms ($\mathrm{N}({}^4S) + \mathrm{N}({}^4S)$ or $\mathrm{C}({}^3P) + \mathrm{O}({}^3P)$) at the identical basis and correlation method.

The **highest defensible converged level** on both diatomics is **`mc_pdft_dzp`** (unrelaxed `ftPBE` MC-PDFT, grid level 4, `DZP/STO-6G`, converged to $\|\mathbf{g}\| < 10^{-8}$), shown alongside its mutually exclusive **`pt2_dzp`** cross-check and sourced experimental benchmarks. Note carefully that $D_0(0\text{ K}) = D_e - \frac{1}{2}\hbar\omega_e$ (harmonic ZPE) is kept strictly distinct from equilibrium $D_e$, and equilibrium $\mu_e$ is kept strictly distinct from vibrationally averaged $\mu(v=0)$.

### Headline Table — $\mathrm{N}_2$ ($X\,{}^1\Sigma_g^+$)

| Observable | Definition | `mc_pdft_dzp` (Top Converged, Grid 4) | `pt2_dzp` (Mutually Exclusive PT2) | Experiment / Reference | Uncertainty & Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| $r_e$ (Bohr) | Equilibrium bond length | $2.0920$ | $2.1089$ | $2.0744$ | No uncertainty in compilation (Huber & Herzberg / NIST WebBook) |
| $\omega_e$ ($\text{cm}^{-1}$) | Harmonic vibrational constant | $2316.14$ | $2265.34$ | $2358.57$ | No uncertainty in compilation (Huber & Herzberg / NIST WebBook) |
| $D_0(0\text{ K})$ (eV) | Ground-state ($v=0$) dissociation to $2\,\mathrm{N}({}^4S)$ | $9.6306$ | $8.4553$ | $9.75429$ | $\pm 0.00049\text{ eV}$ (**verified**, ATcT $941.146 \pm 0.047\text{ kJ/mol}$) |
| $D_e$ (eV) | Equilibrium well depth ($D_0 + G(0)$, distinct from $D_0$) | $9.7742$ | $8.5957$ | $9.91$ | Uncertainty unverified (Huber & Herzberg compilation, ZPE $\approx 0.146\text{ eV}$) |
| $\mu$ (Debye) | Permanent electric dipole moment | $0.0000$ | $0.0000$ | $0.0$ | $\pm 0.0\text{ D}$ (**verified**, exact zero by $D_{\infty h}$ symmetry) |

### Headline Table — $\mathrm{CO}$ ($X\,{}^1\Sigma^+$)

| Observable | Definition | `mc_pdft_dzp` (Top Converged, Grid 4) | `pt2_dzp` (Mutually Exclusive PT2) | Experiment / Reference | Uncertainty & Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| $r_e$ (Bohr) | Equilibrium bond length | $2.1500$ | $2.1593$ | $2.132$ | No uncertainty in compilation (Huber & Herzberg / NIST WebBook) |
| $\omega_e$ ($\text{cm}^{-1}$) | Harmonic vibrational constant | $2128.96$ | $2110.27$ | $2169.81$ | No uncertainty in compilation (Huber & Herzberg / NIST WebBook) |
| $D_0(0\text{ K})$ (eV) | Ground-state ($v=0$) dissociation to $\mathrm{C}({}^3P)+\mathrm{O}({}^3P)$ | $10.8273$ | $10.2929$ | $11.11092$ | $\pm 0.00057\text{ eV}$ (**verified**, ATcT $1072.041 \pm 0.055\text{ kJ/mol}$) |
| $D_e$ (eV) | Equilibrium well depth ($D_0 + G(0)$, distinct from $D_0$) | $10.9593$ | $10.4237$ | $11.23$ | Uncertainty unverified (Huber & Herzberg compilation, ZPE $\approx 0.135\text{ eV}$) |
| $\mu_e$ (Debye) | Equilibrium dipole at $r_e$ ($\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$, distinct from $\mu(v=0)$) | $0.4398$ | $0.4297$ | $0.123$ | No uncertainty in compilation (Meerts et al. via Koput 2024; $\mu(v=0) = 0.10980 \pm 0.00003\text{ D}$, **verified**) |

!!! note "Dipole Sign Convention and $\mu_e \neq \mu(v=0)$"
    PHATPSY uses the physics convention $\boldsymbol{\mu} = \sum_A Z_A \mathbf{R}_A - \sum_i \langle \mathbf{r}_i \rangle$ (pointing from negative to positive charge). With `C1` at $z = 0$ and `O1` at $z = +2.132\text{ Bohr}$, every rung in the $\mathrm{CO}$ ladder yields $\mu_z > 0$, confirming the experimental $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$ polarity. Because $\mathrm{CO}$'s dipole is tiny and strongly basis-sensitive, `lvb_tzp` reduces $\mu_e$ from $0.4409\text{ D}$ (`DZP`) to $0.2963\text{ D}$ (`ADF-TZP`) toward the $0.123\text{ D}$ equilibrium extrapolation ($\sim 12\%$ larger than $\mu(v=0) = 0.10980 \pm 0.00003\text{ D}$).

---

### Full One-Variable-at-a-Time Methodological Ladders

1-hop mask expansion (`oo_mc_pdft_1hop`) is **omitted** from diatomic ladders because no third atom exists (1-hop is identical to `bond_local` on diatomics). Guard-stopped orbital-optimized rungs (`converged = False`) are explicitly labeled with their guard reason and residual gradient norm $\|\mathbf{g}\|$.

#### $\mathrm{N}_2$ Ladder (`data/showcase/n2_showcase.json`)

| Rung | Basis / Method | Status (`stop_reason`) | $r_e$ (Bohr) | $\omega_e$ ($\text{cm}^{-1}$) | $D_e$ (eV) | $D_0$ (eV) | $-V/T$ | Wall Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `l0_strict_1c` | `SZ`, strict 1-center | converged | $2.3023$ | $1969.88$ | $5.3224$ | $5.2003$ | $2.0111$ | $13.9$ |
| `lvb_sz` | `SZ`, `bond_local` | converged | $2.3023$ | $1970.35$ | $5.3224$ | $5.2003$ | $2.0111$ | $9.1$ |
| `lvb_dz` | `DZ`, `bond_local` | converged | $2.1785$ | $1973.43$ | $5.8959$ | $5.7736$ | $2.0002$ | $79.0$ |
| `lvb_dzp` | `DZP`, `bond_local` | converged | $2.1006$ | $2312.19$ | $8.3730$ | $8.2296$ | $2.0003$ | $161.9$ |
| `lvb_tzp` | `ADF-TZP`, `bond_local` | converged | $2.0876$ | $2354.28$ | $8.7026$ | $8.5566$ | $2.0001$ | $304.3$ |
| `oo_cas_dzp` | `DZP`, delocalized OO-CAS | converged | $2.1017$ | $2306.75$ | $8.4020$ | $8.2590$ | $2.0003$ | $161.3$ |
| **`mc_pdft_dzp`** | `DZP`, `ftPBE` (grid 4) | **converged** | **$2.0920$** | **$2316.14$** | **$9.7742$** | **$9.6306$** | **$2.0000$** | **$130.3$** |
| `oo_mc_pdft_strict` | `DZP`, OO-`ftPBE` (grid 4) | **guard-stopped** (`root_flip_guard`, $\|\mathbf{g}\|=0.180$) | $2.0920^*$ | — | $9.9522$ | — | $2.0000$ | $184.8$ |
| `pt2_dzp` | `DZP`, pair-domain PT2 | converged | $2.1089$ | $2265.34$ | $8.5957$ | $8.4553$ | $2.0005$ | $63.0$ |
| `oo_pt2` | `DZP`, OO-PT2 | **guard-stopped** (`energy_increase`, 0 steps) | $2.1089$ | $2266.12$ | $8.2816$ | $8.1411$ | $2.0005$ | $475.6$ |
| `pyscf_casscf_dzp` | `DZP`, PySCF CASSCF(6,6) | reference converged | $2.1017$ | $2306.51$ | $8.4020$ | $8.2591$ | — | $106.0$ |
| `pyscf_nevpt2_dzp` | `DZP`, PySCF SC-NEVPT2 | reference converged | $2.1096$ | $2262.58$ | $8.6127$ | $8.4724$ | — | $117.2$ |
| `pyscf_ccsd_t_dzp` | `DZP`, PySCF CCSD(T) | reference converged | $2.1046$ | $2291.48$ | $8.6756$ | $8.5335$ | — | $13.3$ |

*$^*$ `oo_mc_pdft_strict` is evaluated single-point at the `mc_pdft_dzp` minimum ($r_e = 2.092\text{ Bohr}$) because the orbital loop stopped on `root_flip_guard`; $\omega_e$ and $D_0$ are omitted (`null`).*

#### $\mathrm{CO}$ Ladder (`data/showcase/co_showcase.json`)

| Rung | Basis / Method | Status (`stop_reason`) | $r_e$ (Bohr) | $\omega_e$ ($\text{cm}^{-1}$) | $D_e$ (eV) | $D_0$ (eV) | $\mu_e$ (D) | Wall Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `l0_strict_1c` | `SZ`, strict 1-center | converged | $2.3316$ | $1866.63$ | $8.1767$ | $8.0610$ | $1.0894$ | $16.1$ |
| `lvb_sz` | `SZ`, `bond_local` | converged | $2.3316$ | $1866.97$ | $8.1767$ | $8.0610$ | $1.0894$ | $14.6$ |
| `lvb_dz` | `DZ`, `bond_local` | converged | $2.2260$ | $1892.63$ | $8.4238$ | $8.3065$ | $0.0656$ | $112.5$ |
| `lvb_dzp` | `DZP`, `bond_local` | converged | $2.1490$ | $2174.10$ | $10.7107$ | $10.5759$ | $0.4409$ | $219.4$ |
| `lvb_tzp` | `ADF-TZP`, `bond_local` | converged | $2.1446$ | $2176.64$ | $10.9835$ | $10.8486$ | $0.2963$ | $232.9$ |
| `oo_cas_dzp` | `DZP`, delocalized OO-CAS | converged | $2.1502$ | $2169.84$ | $10.7394$ | $10.6049$ | $0.4248$ | $168.5$ |
| **`mc_pdft_dzp`** | `DZP`, `ftPBE` (grid 4) | **converged** | **$2.1500$** | **$2128.96$** | **$10.9593$** | **$10.8273$** | **$0.4398$** | **$137.1$** |
| `oo_mc_pdft_strict` | `DZP`, OO-`ftPBE` (grid 4) | **guard-stopped** (`interpretability_rotation_guard`, $\|\mathbf{g}\|=0.201$) | $2.1500^*$ | — | $11.3683$ | — | $0.4398$ | $247.2$ |
| `pt2_dzp` | `DZP`, pair-domain PT2 | converged | $2.1593$ | $2110.27$ | $10.4237$ | $10.2929$ | $0.4297$ | $98.8$ |
| `oo_pt2` | `DZP`, OO-PT2 | converged (1 iter, $\|\mathbf{g}\|=0.154$) | $2.1686$ | $2071.14$ | $10.0299$ | $9.9015$ | $0.4195$ | $1926.6$ |
| `pyscf_casscf_dzp` | `DZP`, PySCF CASSCF(6,6) | reference converged | $2.1502$ | $2169.57$ | $10.7394$ | $10.6049$ | $0.4251$ | $66.4$ |
| `pyscf_nevpt2_dzp` | `DZP`, PySCF SC-NEVPT2 | reference converged | $2.1599$ | $2109.65$ | $10.5378$ | $10.4070$ | — | $60.7$ |
| `pyscf_ccsd_t_dzp` | `DZP`, PySCF CCSD(T) | reference converged | $2.1581$ | $2122.28$ | $10.5671$ | $10.4355$ | — | $12.1$ |

*$^*$ `oo_mc_pdft_strict` is evaluated single-point at the `mc_pdft_dzp` minimum ($r_e = 2.150\text{ Bohr}$) after stopping at the $0.50\text{ rad}$ rotation guard (`max_orb_rotation_rad = 0.5000`); $\omega_e$ and $D_0$ are omitted (`null`).*

---

## Try It: Live Compromise Lane (`lvb_sz`)

Running the full `DZP` correlated PES sweep takes $2$–$3$ minutes per rung (see wall times above). For interactive exploration in a terminal, notebook, or the Console, apply the **`lvb_sz`** preset to the science-only canonical deck.

!!! warning "Compromise Card — `lvb_sz` Live Single Point vs. `mc_pdft_dzp` Top Rung"
    - **What is dropped:** Polarized `DZP` basis functions (replaced by minimal `SZ`), post-VB dynamic correlation (`ftPBE` MC-PDFT), and bond-length relaxation (evaluated single-point at $r_{\text{expt}}$).
    - **Expected error direction & size vs. `mc_pdft_dzp`:** Minimal `SZ` underbinds both triple bonds ($D_0$ drops by $-4.43\text{ eV}$ on $\mathrm{N}_2$ and $-2.77\text{ eV}$ on $\mathrm{CO}$), lengthens $r_e$ by $+0.21\text{ Bohr}$ ($\mathrm{N}_2$) / $+0.18\text{ Bohr}$ ($\mathrm{CO}$), softens $\omega_e$ by $-346$ / $-262\text{ cm}^{-1}$, and exaggerates $\mathrm{CO}$'s dipole magnitude ($1.0894\text{ D}$ vs. $0.4398\text{ D}$) while **preserving the right $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$ sign**.
    - **Runtime & memory:** $\sim 1$–$2\text{ s}$ per single point ($\sim 9$–$15\text{ s}$ for a full PES fit), $< 100\text{ MB}$ RAM on 1 CPU thread (`THREADS=1`).
    - **Supported claim:** Verifies the spin-adapted `CAS(6e, 6o)` triple-bond setup, virial theorem ($-V/T \approx 2.01$), qualitative active NOONs, and $\mathrm{CO}$'s $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$ dipole polarity in seconds — **not** quantitative thermochemistry.

### Live Preset Run vs. Pre-Baked & Experiment

| System | Live `lvb_sz` Single Point ($r_{\text{expt}}$, $\sim 1.5\text{ s}$) | Pre-Baked `lvb_sz` (Opt $r_e$) | Pre-Baked `mc_pdft_dzp` (Top Converged) | Experiment |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{N}_2$** | $E = -108.661059\text{ Ha}$, $-V/T = 2.0098$, $\mu = 0.0000\text{ D}$ | $r_e = 2.3023\text{ Bohr}$, $D_0 = 5.2003\text{ eV}$ | $r_e = 2.0920\text{ Bohr}$, $D_0 = 9.6306\text{ eV}$ | $r_e = 2.0744\text{ Bohr}$, $D_0 = 9.75429 \pm 0.00049\text{ eV}$ |
| **$\mathrm{CO}$** | $E = -112.403064\text{ Ha}$, $-V/T = 2.0098$, $\mu = 1.1091\text{ D}$ ($\mathrm{C}^-\mathrm{O}^+$) | $r_e = 2.3316\text{ Bohr}$, $D_0 = 8.0610\text{ eV}$, $\mu_e = 1.0894\text{ D}$ | $r_e = 2.1500\text{ Bohr}$, $D_0 = 10.8273\text{ eV}$, $\mu_e = 0.4398\text{ D}$ | $r_e = 2.132\text{ Bohr}$, $D_0 = 11.11092 \pm 0.00057\text{ eV}$, $\mu_e \approx 0.123\text{ D}$ |

Run the live compromise lane in Python (~1–2 s per molecule at `THREADS=1`):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb
from phatpsy.presets import apply_preset

for name in ("N2_localized_vb.yaml", "CO_localized_vb.yaml"):
    deck = CalculationDeck.from_yaml((Path("examples") / name).read_text(encoding="utf-8"))
    applied = apply_preset(deck, "lvb_sz", extra_overrides={"core_embedding": "all_electron"})
    state = run_localized_vb(applied.deck, quiet=True)
    print(
        f"{name} [lvb_sz]: E = {state['total_energy']:.6f} Ha | "
        f"-V/T = {state['virial_ratio']:.4f} | "
        f"mu = {state['dipole_moment_debye']:.4f} D | "
        f"converged = {state['converged']}"
    )
```

Or run the canonical deck directly from the CLI (uses the default `DZP` basis):

```bash
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/N2_localized_vb.yaml -o n2_vb_results.json
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/CO_localized_vb.yaml -o co_vb_results.json
```

---

## Interpretability: Priced Localization vs. Delocalized CASSCF

Unlike canonical CASSCF, localized VB lets you measure the exact energetic price of keeping core and lone-pair orbitals localized on their parent atoms while retaining identical `CAS(6e, 6o)` active-space accuracy:

| Metric (`DZP/STO-6G`) | $\mathrm{N}_2$ (`lvb_dzp`) | $\mathrm{N}_2$ (`oo_cas_dzp` / PySCF CASSCF) | $\mathrm{CO}$ (`lvb_dzp`) | $\mathrm{CO}$ (`oo_cas_dzp` / PySCF CASSCF) |
| :--- | ---: | ---: | ---: | ---: |
| **Localization price** ($E_{\text{LVB}} - E_{\text{OO-CAS}}$, mHa) | **$+1.0683\text{ mHa}$** ($0.029\text{ eV}$) | $0.0000\text{ mHa}$ (exact match to PySCF) | **$+1.0559\text{ mHa}$** ($0.029\text{ eV}$) | $0.0000\text{ mHa}$ (exact match to PySCF) |
| **Mean own-atom character** (`strict_1c` $= 1.000$) | $0.6374$ | $0.6375$ | $0.6394$ | $0.6396$ |
| **Mayer bond order** | $2.7344$ | $2.7127$ | $2.2054$ | $2.1945$ |
| **Active NOONs** (`CAS(6e, 6o)`, sum $= 6.0000$) | `[1.9816, 1.9407, 1.9407, 0.0592, 0.0592, 0.0186]` | `[1.9814, 1.9406, 1.9406, 0.0593, 0.0593, 0.0188]` | `[1.9823, 1.9605, 1.9605, 0.0395, 0.0395, 0.0178]` | `[1.9821, 1.9605, 1.9605, 0.0395, 0.0395, 0.0180]` |

Across both triple bonds, enforcing bond-local orbital domains costs **barely $1.1\text{ mHa}$** ($< 0.7\text{ kcal/mol}$) relative to fully delocalized `CASSCF(6,6)` in the identical basis, while `oo_cas_dzp` reproduces PySCF `CASSCF(6,6)` to $0.00000\text{ Ha}$ in total energy and $0.0000\text{ Bohr}$ in $r_e$. Similarly, unrelaxed `pt2_dzp` reproduces PySCF `SC-NEVPT2` to within $0.017\text{ eV}$ on $\mathrm{N}_2$ $D_e$ ($8.5957$ vs. $8.6127\text{ eV}$) and $0.114\text{ eV}$ on $\mathrm{CO}$ $D_e$ ($10.4237$ vs. $10.5378\text{ eV}$).

---

## Compromises Stated & Justified

1. **All-electron `STO-6G` across the ladder:** All 13 rungs use `STO-6G` so that every PHATPSY rung and every PySCF reference share the exact same primitive Gaussian expansion (prolate exact STO integrals are 2-center only and cannot run MC-PDFT or PySCF parity).
2. **Separated ground-state atom asymptote (fixes stretched-$R$ bias):** Earlier stretched-$R$ (`R = 5.0 Bohr`) $\mathrm{CO}$ `OO-PT2` calculations converged to an excited state ($+96.2\text{ mHa}$ / $+2.62\text{ eV}$ too high), artificially inflating $D_e$ to $12.9487\text{ eV}$. Evaluating separated ground-state atoms ($\mathrm{C}({}^3P) + \mathrm{O}({}^3P)$) at the identical basis and correlation method removes this bias cleanly ($D_e = 10.0299\text{ eV}$).
3. **Explicit `grid_level: 4` and guard-stopped OO rungs:** All MC-PDFT presets explicitly set `mc_pdft_grid_level: 4` (above the schema default `3`). On diatomics, `oo_mc_pdft_strict` stops on `root_flip_guard` ($\mathrm{N}_2$, $\|\mathbf{g}\| = 0.180$) or `interpretability_rotation_guard` ($\mathrm{CO}$, $0.50\text{ rad}$, $\|\mathbf{g}\| = 0.201$), and $\mathrm{N}_2$ `oo_pt2` rejects step 0 (`energy_increase`). These runs are **never** labeled converged; unrelaxed `mc_pdft_dzp` and `pt2_dzp` are the converged production rungs.
4. **Harmonic ZPE ($G(0) \approx \frac{1}{2}\hbar\omega_e$):** $D_0$ subtracts harmonic $\frac{1}{2}\hbar\omega_e$ from $D_e$ (`zpe_treatment: harmonic_half_omega_e`), omitting anharmonicity ($\sim 0.002\text{ eV}$).

---

## Canonical Science-Only YAML & Visible Preset Diff

The canonical decks (`examples/N2_localized_vb.yaml`, `examples/CO_localized_vb.yaml`) specify **only** the molecule, spin-restricted VB method (`method: masked_vb`, `spin_unrestricted: false`), geometry, hybridization, and `valence_config`. Omitting `default_basis` inherits the authoritative **`DZP`** default.

```yaml
title: Dinitrogen (N2) Localized VB (R=2.0744 Bohr)
control:
  method: masked_vb
  spin_unrestricted: false
geometry:
- element: N
  xyz: [0.0, 0.0, 1.0372]
  id: N1
  spin: up
  hybridization: sp
  valence_config:
  - {orbital_type: sigma, occupation: 1, spin: up, connect_to: N2}
  - {orbital_type: pi, occupation: 1, spin: up, connect_to: N2}
  - {orbital_type: pi, occupation: 1, spin: up, connect_to: N2}
  - {orbital_type: lone_pair, occupation: 2}
- element: N
  xyz: [0.0, 0.0, -1.0372]
  id: N2
  equivalent_to: N1
  symmetry_op: -1
  symmetry_axis: 1
  spin: down
  hybridization: sp
  valence_config:
  - {orbital_type: sigma, occupation: 1, spin: down, connect_to: N1}
  - {orbital_type: pi, occupation: 1, spin: down, connect_to: N1}
  - {orbital_type: pi, occupation: 1, spin: down, connect_to: N1}
  - {orbital_type: lone_pair, occupation: 2}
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

Every showcase dataset embeds cross-BLAS tolerances (`provenance.tolerances`) for macOS Accelerate vs. Linux OpenBLAS reproducibility at `THREADS=1`: energy `1e-5 Ha`, dipole `1e-4 D`, virial ratio `1e-4`, harmonic frequency `1.0 cm^-1`, bond length `1e-4 Bohr`, and dissociation energy `1e-3 eV`. Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` when regenerating locally.

---

## Check Your Understanding

1. **Why is `oo_mc_pdft_1hop` omitted from the $\mathrm{N}_2$ and $\mathrm{CO}$ ladders?**
   ??? note "Answer"
       1-hop mask expansion allows a bonding orbital on atom pair $A\text{–}B$ to borrow basis functions from nearest-neighbor atoms $C$ bonded to $A$ or $B$. On a diatomic, no third atom exists, so 1-hop is identical to `bond_local`.

2. **Why should `mc_pdft_dzp` and `pt2_dzp` never be added together?**
   ??? note "Answer"
       Both `ftPBE` MC-PDFT and pair-domain PT2 capture short-range dynamic correlation atop the same `CAS(6e, 6o)` reference. Summing them would double-count dynamic correlation; PHATPSY enforces their mutual exclusivity in schema validation and preset application.

3. **Why does the headline table report $D_0(0\text{ K})$ separately from $D_e$, and $\mu_e$ separately from $\mu(v=0)$?**
   ??? note "Answer"
       $D_0(0\text{ K})$ is the ground vibrational-state dissociation energy measured in ATcT ($D_0 = D_e - G(0)$), whereas $D_e$ is the Born–Oppenheimer well depth ($\sim 0.14\text{ eV}$ deeper). Likewise, $\mu_e$ is the equilibrium dipole at $r_e$, whereas $\mu(v=0)$ includes zero-point vibrational averaging ($\sim 12\%$ smaller on $\mathrm{CO}$). Comparing like-for-like avoids artificial offsets.

4. **Why is the localization price ($+1.07\text{ mHa}$ on $\mathrm{N}_2$, $+1.06\text{ mHa}$ on $\mathrm{CO}$) a key diagnostic for localized VB?**
   ??? note "Answer"
       Comparing `lvb_dzp` against delocalized `oo_cas_dzp` in the exact same `DZP/STO-6G` basis and `CAS(6e, 6o)` active space directly quantifies the variational energy cost of keeping orbitals chemically localized — here barely $1.1\text{ mHa}$ ($0.029\text{ eV}$).

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/n2.yaml` and `examples/CO.yaml` for historical reference only) is **non-variational** at covalent bond lengths and is excluded from the localized-VB methodological ladder. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
