# Lithium Fluoride ($\mathrm{LiF}$): Ionic–Covalent Diabatic Crossing

Lithium fluoride ($\mathrm{LiF}$, $12$ electrons, $C_{\infty v}$, experimental $r_e = 2.95527 \pm 0.00006\text{ Bohr}$) is the textbook avoided-crossing showcase in PHATPSY 2.0. Near equilibrium the ground state is almost purely **ionic** ($\mathrm{Li}^+\mathrm{F}^-$), while at dissociation it becomes **covalent** ($\mathrm{Li}^\bullet\mathrm{F}^\bullet$) because $\mathrm{IP}(\mathrm{Li}) = 5.3917\text{ eV} > \mathrm{EA}(\mathrm{F}) = 3.4012\text{ eV}$. By optimizing each diabatic sheet inside **strictly one-center** atomic-orbital domains (`domain_mode: strict_1c`) and coupling them through a $2 \times 2$ non-orthogonal configuration interaction (NOCI), PHATPSY separates the smooth crossing diabatic states from the repelling adiabatic states directly.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **LiF Diabatic vs Adiabatic Crossing** under **Diabatic Crossing Examples** to launch the interactive scrubber, or load `LiF_ionic_localized_vb.yaml` / `LiF_covalent_localized_vb.yaml` in **1. Deck Editor** and apply named presets on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Canonical ionic & covalent diabat YAML decks (`ADF-DZ/STO-6G`) | `examples/LiF_ionic_localized_vb.yaml`, `examples/LiF_covalent_localized_vb.yaml` |
| Unified showcase ladder dataset (8 rungs + atomic IP/EA ladder) | `data/showcase/lif_showcase.json` |
| Reconciled 26-point Console diabatic viewer series (`ADF-DZ`) | `data/diagnostics/lif_diabatic_series.json` |
| Standalone showcase & series generators | `tools/generate_lif_showcase.py`, `tools/generate_lif_diabatic_series.py` |
| Sourced experimental benchmarks (schema 2.0) | `data/validation_baselines/experimental_benchmarks.json` |
| Read-first Jupyter notebook (JupyterLite, no Pyodide) | `notebooks/12_LiF_Diabatic_Crossing.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=12_LiF_Diabatic_Crossing.ipynb) |
| Automated dataset, NOCI & console tests | `tests/test_lif_showcase_dataset.py`, `tests/test_lif_diabatic_crossing.py`, `tests/test_lif_console_registration.py` |

---

## Why Strictly One-Center VB (`strict_1c`) Works Here

If you are coming from MO-based methods (SA-CASSCF, MRCI, NEVPT2), two concepts govern the $\mathrm{LiF}$ crossing:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Diabatic sheets via `domain_mode: strict_1c`** | In canonical `SA2-CASSCF(2,2)`, the two ${}^1\Sigma^+$ states are **adiabatic** eigenstates that mix abruptly near the avoided crossing; recovering diabatic curves requires an after-the-fact diabatization rotation. In PHATPSY, restricting every orbital to a single atom (`strict_1c`) prevents charge transfer between $\mathrm{Li}$ and $\mathrm{F}$ during orbital optimization, producing the ionic ($\mathrm{Li}^+\mathrm{F}^-$, $6$ inactive orbitals) and covalent ($\mathrm{Li}^\bullet\mathrm{F}^\bullet$, $5$ inactive + $2$ Heitler–London active orbitals, `vb_wavefunction: pp`) **diabats directly**. |
| **$2 \times 2$ Löwdin NOCI & diagonal MC-PDFT dressing** | Solving the $2 \times 2$ generalized eigenvalue problem $\mathbf{H}\mathbf{c} = E\mathbf{S}\mathbf{c}$ between the two non-orthogonal diabats yields the adiabatic ground ($S_0$) and excited ($S_1$) curves, the symmetric-orthogonalized coupling $\lvert V_{12}\rvert$, and the ionic/covalent weights ($w_{\text{ion}} + w_{\text{cov}} = 1$). Dressing the diagonal diabatic energies with `ftPBE` MC-PDFT (**grid level 4**) recovers the differential $\mathrm{F}^-$ dynamic correlation that moves the character-swap distance $R_c$ outward toward the electrostatic harpoon estimate. |
| **Why diffuse basis (`ADF-DZ`+) MUST precede dynamic correlation** | Standard minimal/double-zeta STO bases (`SZ`, `DZ`) lack diffuse functions on $\mathrm{F}$ and fail to bind $\mathrm{F}^-$ at the Hartree–Fock level ($\mathrm{EA}(\mathrm{F}) < 0$). Because `ADF-DZ` is the smallest STO basis that binds $\mathrm{F}^-$ at HF (`+1.2476 eV`), the canonical $\mathrm{LiF}$ decks set `default_basis: ADF-DZ` explicitly rather than the project default `DZP`. |

---

## See It: Pre-Baked Top Rung vs. Experiment & Derived Harpoon Model

All numbers below are read directly from `data/showcase/lif_showcase.json` and `data/validation_baselines/experimental_benchmarks.json`.

The **highest defensible converged level** is **`lif_mc_pdft_adf_tzp`** (`ADF-TZP`, `strict_1c` BOVB-L + diagonal-dressed `ftPBE` MC-PDFT, **grid level 4**, 2-state Löwdin NOCI, `converged = True`). Note three critical scientific definitions:

1. **$R_c$ is a character-swap diagnostic, NOT an experimental prediction:** $R_c = 12.8923\text{ Bohr}$ is compared against the **derived electrostatic harpoon model** $R_c^{\text{harpoon}} = e^2 / (\mathrm{IP}(\mathrm{Li}) - \mathrm{EA}(\mathrm{F})) = 13.67\text{ Bohr}$ (from NIST ASD $\mathrm{IP}(\mathrm{Li}) = 5.391714996 \pm 0.000000022\text{ eV}$ and Blondel et al. 2001 $\mathrm{EA}(\mathrm{F}) = 3.4011895 \pm 0.0000025\text{ eV}$; Bauschlicher & Langhoff 1988), never presented as a direct experimental observable.
2. **$\mu_e \neq \mu(v=0)$:** Computed equilibrium $\mu_e$ at $r_e$ is compared against extrapolated $\mu_e = 6.2839 \pm 0.001\text{ D}$ (Hebert & Hollowell 1976, **verified**), which is distinct from vibrationally averaged $\mu(v=0) = 6.3248 \pm 0.001\text{ D}$ (**verified**).
3. **$\mathrm{LiF}$ $D_0$ is `null`:** Left `null` in `experimental_benchmarks.json` (`status: reference_unverified`) due to an unresolved literature conflict (`570 kJ/mol` vs. `537 ± 21 kJ/mol`); no dissociation-energy benchmark is invented or cited.

### Headline Table — $\mathrm{LiF}$ ($X\,{}^1\Sigma^+$ / $2\,{}^1\Sigma^+$)

| Observable | Definition | `lif_mc_pdft_adf_tzp` (Top Converged, Grid 4) | `lif_strict_1c_adf_dz` (Live Compromise) | Experiment / Derived Model | Uncertainty & Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| $r_e$ (Bohr) | Equilibrium bond length (${}^7\mathrm{Li}{}^{19}\mathrm{F}$) | $3.0625$ | $3.1017$ | $2.95527$ | $\pm 0.00006\text{ Bohr}$ (**verified**, NIST CCCBDB / Iron, Oren & Martin 2003) |
| $\omega_e$ ($\text{cm}^{-1}$) | Harmonic vibrational constant | $892.34$ | $872.29$ | $910.57$ | Uncertainty unverified (CCCBDB `910.57`, WebBook `910.34`) |
| $\mu_e$ (Debye) | Equilibrium dipole at $r_e$ ($\mathrm{Li}^+\mathrm{F}^-$, distinct from $\mu(v=0)$) | $7.1043$ | $7.7932$ | $6.2839$ | $\pm 0.001\text{ D}$ (**verified**, Hebert & Hollowell 1976; $\mu(v=0) = 6.3248 \pm 0.001\text{ D}$) |
| $R_c$ (Bohr) | Ionic↔covalent **character-swap** crossing (diagnostic) | $12.8923$ | $6.7641$ | $13.67$ *(derived model)* | Derived harpoon $e^2/(\mathrm{IP}-\mathrm{EA})$ (**not** a direct experimental observable) |
| Min gap (Ha) | Minimum adiabatic $S_1 - S_0$ gap (at $R$) | $0.002210$ (`13.0 Bohr`) | $0.036783$ (`8.0 Bohr`) | — | NOCI diagnostic (`|V_12| = 0.001121` vs. `0.022888 Ha`) |
| $D_0(0\text{ K})$ (eV) | Ground-state dissociation energy | `null` | `null` | `null` | **Reference unverified** (literature conflict: `570` vs `537 ± 21 kJ/mol`) |

---

### Traceable Atomic IP($\mathrm{Li}$) / EA($\mathrm{F}$) Basis Justification Ladder

Every number below is computed directly in `data/showcase/lif_showcase.json` (`provenance.atomic_ip_ea_ladder`, STO-6G, `converged = True`), demonstrating why a diffuse basis (`ADF-DZ`+) is mandatory before dynamic correlation:

| Basis | HF $\mathrm{IP}(\mathrm{Li})$ (eV) | HF $\mathrm{EA}(\mathrm{F})$ (eV) | HF $\mathrm{F}^-$ Bound? | HF Harpoon $R_c$ (Bohr) | `ftPBE` (Grid 4) $\mathrm{IP}(\mathrm{Li})$ (eV) | `ftPBE` (Grid 4) $\mathrm{EA}(\mathrm{F})$ (eV) | `ftPBE` Harpoon $R_c$ (Bohr) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `SZ` | $5.3008$ | $-9.9152$ | No | $1.79$ | $5.5350$ | $-8.6554$ | $1.92$ |
| `DZ` | $5.3410$ | $-0.7911$ | No | $4.44$ | $5.5779$ | $+0.4661$ | $5.32$ |
| **`ADF-DZ`** | $5.3101$ | **$+1.2476$** | **Yes** | $6.70$ | $5.5388$ | $+2.7425$ | $9.73$ |
| **`ADF-TZP`** | $5.3412$ | $+1.2609$ | **Yes** | $6.67$ | $5.5773$ | **$+3.4634$** | **$12.87$** |
| *Experiment* | *$5.391715$* | *$+3.401190$* | *Yes* | *$13.67$ (derived)* | *$5.391715$* | *$+3.401190$* | *$13.67$ (derived)* |

At uncorrelated `ADF-DZ` HF, $\mathrm{EA}(\mathrm{F})$ is $1.2476\text{ eV}$ ($\sim 2.15\text{ eV}$ below experimental $3.4012\text{ eV}$), placing the bare crossing at $6.7641\text{ Bohr}$ ($\sim$ half the derived $13.67\text{ Bohr}$). Adding `ftPBE` MC-PDFT (grid level 4) raises $\mathrm{EA}(\mathrm{F})$ to $2.7425\text{ eV}$ (`ADF-DZ`, $R_c = 9.7132\text{ Bohr}$) and $3.4634\text{ eV}$ (`ADF-TZP`, $R_c = 12.8923\text{ Bohr}$).

---

### Full Crossing & Correlation Ladder (`data/showcase/lif_showcase.json`)

1-hop mask expansion is omitted (diatomic). MC-PDFT and pair-domain PT2 are mutually exclusive alternatives and are **never summed**.

| Rung | Basis / Method | Status | $r_e$ (Bohr) | $\omega_e$ ($\text{cm}^{-1}$) | $\mu_e$ (D) | $R_c$ (Bohr) | $\lvert V_{12}\rvert$ (Ha) | Min Gap (Ha @ $R$) | Wall Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lif_strict_1c_adf_dz` | `ADF-DZ`, `strict_1c` NOCI | converged | $3.1017$ | $872.29$ | $7.7932$ | $6.7641$ | $0.022888$ | $0.036783$ @ $8.0$ | $187.8$ |
| `lif_mc_pdft_adf_dz` | `ADF-DZ`, +`ftPBE` (grid 4) | converged | $3.0665$ | $900.19$ | $7.7648$ | $9.7132$ | $0.006555$ | $0.011843$ @ $10.0$ | $203.1$ |
| `lif_strict_1c_adf_tzp` | `ADF-TZP`, `strict_1c` NOCI | converged | $3.0563$ | $884.44$ | $7.0375$ | $6.7694$ | $0.022180$ | $0.035654$ @ $8.0$ | $7364.1$ |
| **`lif_mc_pdft_adf_tzp`** | `ADF-TZP`, +`ftPBE` (grid 4) | **converged** | **$3.0625$** | **$892.34$** | **$7.1043$** | **$12.8923$** | **$0.001121$** | **$0.002210$ @ $13.0$** | **$7375.6$** |
| `pyscf_sa_casscf_adf_dz` | `ADF-DZ`, SA2-CASSCF(2,2) | ref converged | $3.1023$ | $840.41$ | $7.8040$ | — | — | $0.030491$ @ $8.0$ | $4.5$ |
| `pyscf_sa_nevpt2_adf_dz` | `ADF-DZ`, SA2-NEVPT2(2,2) | ref converged | $3.1054$ | $848.51$ | — | — | — | $0.003770$ @ $9.0$ | $3.0$ |
| `pyscf_sa_casscf_adf_tzp` | `ADF-TZP`, SA2-CASSCF(2,2) | ref converged | $2.9661$ | $920.60$ | $6.8277$ | — | — | $0.028674$ @ $8.0$ | $25.3$ |
| `pyscf_sa_nevpt2_adf_tzp` | `ADF-TZP`, SA2-NEVPT2(2,2) | ref converged | $2.9679$ | $925.32$ | — | — | — | $-0.012311^*$ @ $9.0$ | $16.9$ |

*$^*$ Negative unshifted state-averaged NEVPT2 gap (`-0.012311 Ha` at `9.0 Bohr`) reflects single-state perturbative state-order inversion near the crossing; quasi-degenerate QD-NEVPT2 is required to avoid crossing artefacts in perturbative SA-CAS.*

---

## Try It: Live Compromise Lane (`lif_strict_1c_adf_dz`)

The full `ADF-TZP` correlated crossing scan takes $\sim 2\text{ hours}$ locally (`7375.6 s`). For interactive exploration, run the canonical **`ADF-DZ`** `strict_1c` diabat decks directly (single-point ionic + covalent in $\sim 6\text{ s}$; full 26-point NOCI curve in `data/diagnostics/lif_diabatic_series.json`).

!!! warning "Compromise Card — `lif_strict_1c_adf_dz` Live Lane vs. `lif_mc_pdft_adf_tzp` Top Rung"
    - **What is dropped:** Polarized triple-zeta `ADF-TZP` basis (downgraded to `ADF-DZ`) and `ftPBE` MC-PDFT (grid level 4) dynamic correlation dressing.
    - **Expected error direction & size vs. `lif_mc_pdft_adf_tzp`:** Shifts $R_c$ inward by $-6.1282\text{ Bohr}$ (`6.7641` vs. `12.8923 Bohr` — missing $\sim 2.15\text{ eV}$ of $\mathrm{F}^-$ differential correlation), lengthens $r_e$ by $+0.0392\text{ Bohr}$, softens $\omega_e$ by $-20.05\text{ cm}^{-1}$, and increases $\mu_e$ by $+0.6889\text{ D}$.
    - **Runtime & memory:** $\sim 1.0\text{ s}$ (ionic) + $\sim 4.8\text{ s}$ (covalent) at $R = 2.955\text{ Bohr}$; $\sim 25$–$188\text{ s}$ for a full 26-point NOCI scan; $< 150\text{ MB}$ RAM (`THREADS=1`).
    - **Supported claim:** Verifies the complete ionic↔covalent character swap ($w_{\text{ion}}: 0.995 \to 0.000$), exact $2 \times 2$ Löwdin NOCI avoided crossing, and $\mathrm{Li}^+\mathrm{F}^-$ equilibrium stability in seconds — **not** quantitative $R_c$.

Run both canonical `ADF-DZ` diabatic sheets at $R = 2.955\text{ Bohr}$ in Python (~6 s total at `THREADS=1`):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb

for name in ("LiF_ionic_localized_vb.yaml", "LiF_covalent_localized_vb.yaml"):
    deck = CalculationDeck.from_yaml((Path("examples") / name).read_text(encoding="utf-8"))
    state = run_localized_vb(deck, quiet=True)
    print(f"{name}: E = {state['total_energy']:.6f} Ha | converged = {state['converged']}")
```

---

## Interpretability: Complete Diabatic Character Swap

Across every rung in the ladder, the $2 \times 2$ Löwdin NOCI ground state swaps smoothly from $>99.4\%$ ionic at $R = 2.955\text{ Bohr}$ to $>99.98\%$ covalent at $R = 16.0\text{ Bohr}$:

| Rung | $w_{\text{ionic}}$ ($2.955\text{ Bohr}$) | $w_{\text{covalent}}$ ($2.955\text{ Bohr}$) | $w_{\text{ionic}}$ ($16.0\text{ Bohr}$) | $w_{\text{covalent}}$ ($16.0\text{ Bohr}$) | Character Swap Complete? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `lif_strict_1c_adf_dz` | $0.9950$ | $0.0050$ | $0.000012$ | $0.999988$ | Yes |
| `lif_mc_pdft_adf_dz` | $0.9967$ | $0.0033$ | $0.000054$ | $0.999946$ | Yes |
| `lif_strict_1c_adf_tzp` | $0.9941$ | $0.0059$ | $0.000006$ | $0.999994$ | Yes |
| `lif_mc_pdft_adf_tzp` | $0.9968$ | $0.0032$ | $0.000187$ | $0.999813$ | Yes |

---

## Canonical YAML & Visible Preset Diff

Both canonical decks declare their strictly one-center orbital structure (`domain_mode: strict_1c`, `vb_orbital_specs`, and `vb_wavefunction: pp` on the covalent Heitler–London sheet) and pin `default_basis: ADF-DZ` because smaller bases fail to bind $\mathrm{F}^-$. Applying `apply_preset(deck, "l0_strict_1c", basis="ADF-TZP", extra_overrides={"core_embedding": "all_electron"})` visibly upgrades only `default_basis: ADF-DZ -> ADF-TZP` and solver tolerances.

---

## Numerical Reproducibility & Tolerances

`data/showcase/lif_showcase.json` reconciles with `data/diagnostics/lif_diabatic_series.json` to `< 1.0e-6 Ha` on $E_0(R)$ and `< 1.0e-4 Bohr` on $R_c$. Recorded cross-BLAS tolerances (`THREADS=1`): energy `1.0e-5 Ha`, gap `1.0e-5 Ha`, crossing `1.0e-3 Bohr`, IP/EA `1.0e-3 eV`, dipole `1.0e-4 D`, frequency `1.0 cm^-1`, and bond length `1.0e-4 Bohr` (with `1.0e-6` orbital convergence on the finite-difference `pp` covalent sheet).

---

## Check Your Understanding

1. **Why is $R_c = 6.7641\text{ Bohr}$ in `ADF-DZ` bare BOVB-L only half of the $13.67\text{ Bohr}$ harpoon estimate?**
   ??? note "Answer"
       Because the crossing distance scales as $R_c \approx e^2 / (\mathrm{IP}(\mathrm{Li}) - \mathrm{EA}(\mathrm{F}))$, omitting $\sim 2.15\text{ eV}$ of differential dynamic correlation on $\mathrm{F}^-$ doubles the denominator ($\mathrm{IP} - \mathrm{EA} = 4.06\text{ eV}$ vs. $1.99\text{ eV}$) and halves $R_c$. Adding `ftPBE` MC-PDFT (grid level 4) in `ADF-TZP` restores $\mathrm{EA}(\mathrm{F}) = 3.46\text{ eV}$ and moves $R_c$ to $12.8923\text{ Bohr}$.

2. **Why is $R_c$ called a *character-swap diagnostic* rather than a direct experimental prediction?**
   ??? note "Answer"
       $13.67\text{ Bohr}$ is a derived electrostatic harpoon model value from experimental $\mathrm{IP}(\mathrm{Li})$ and $\mathrm{EA}(\mathrm{F})$, not a directly measured spectroscopic observable.

3. **Why is $\mathrm{LiF}$ $D_0$ listed as `null`?**
   ??? note "Answer"
       Because literature compilations conflict (`570 kJ/mol` vs. `537 ± 21 kJ/mol`), `experimental_benchmarks.json` leaves `dissociation_energy_d0_ev` `null` (`reference_unverified`) rather than citing an unverified value.
