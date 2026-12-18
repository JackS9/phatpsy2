# Ethylene Oxide to Acetaldehyde ($\mathrm{EO} \to \mathrm{AA}$) — Stepwise Isomerization

The gas-phase thermal isomerization of **ethylene oxide** (oxirane, $\mathrm{c\text{-}C_2H_4O}$, **EO**) to **acetaldehyde** ($\mathrm{CH_3CHO}$, **AA**) is the **Rung 3 polyatomic reaction-pathway tutorial** in PHATPSY 2.0. It is a classic **two-step diradical rearrangement**: homolytic $\mathrm{C}_1\text{–}\mathrm{O}_1$ ring opening across **TS1** forms an open-shell singlet **1,3-biradical intermediate** (`BIRAD`), followed by a 1,2-hydrogen shift ($\mathrm{H}_3$: $\mathrm{C}_2 \to \mathrm{C}_1$) across **TS2** to yield acetaldehyde.

!!! note "Execution Model"
    The accompanying Jupyter notebook (`notebooks/04_EO_to_AA_isomerization.ipynb`) is **read-first** with committed outputs and embedded interactive 3D viewers. All stationary-point energies, harmonic frequencies, thermochemistry, and CI-NEB coordinates are stored in `data/eo_to_aa_localized_vb/summary.json`. Live execution runs locally via the `phatpsy` CLI, Python API, or local Web Console (`phatpsy serve`) — the Fortran 2018 computational core never runs inside the browser.

---

## Included Files (5 Localized-VB Decks, Dataset & Notebook)

| Role | Repository Path |
| :--- | :--- |
| Reactant: Ethylene oxide (`EO`, minimum) | [`examples/EO_localized_vb.yaml`](https://github.com/JackS9/phatpsy2/blob/master/examples/EO_localized_vb.yaml) |
| Ring-opening saddle point (`TS1`, $N_{\mathrm{imag}} = 1$) | [`examples/EO_to_Biradical_TS1_localized_vb.yaml`](https://github.com/JackS9/phatpsy2/blob/master/examples/EO_to_Biradical_TS1_localized_vb.yaml) |
| Open-shell singlet intermediate (`BIRAD`, minimum) | [`examples/EO_Biradical_localized_vb.yaml`](https://github.com/JackS9/phatpsy2/blob/master/examples/EO_Biradical_localized_vb.yaml) |
| 1,2-H-shift saddle point (`TS2`, $N_{\mathrm{imag}} = 1$) | [`examples/EO_to_AA_TS_localized_vb.yaml`](https://github.com/JackS9/phatpsy2/blob/master/examples/EO_to_AA_TS_localized_vb.yaml) |
| Product: Acetaldehyde (`AA`, minimum) | [`examples/AA_localized_vb.yaml`](https://github.com/JackS9/phatpsy2/blob/master/examples/AA_localized_vb.yaml) |
| Verified pathway dataset (all 5 points, frequencies, RRHO, NEB) | [`data/eo_to_aa_localized_vb/summary.json`](https://github.com/JackS9/phatpsy2/blob/master/data/eo_to_aa_localized_vb/summary.json) |
| Interactive tutorial notebook (Notebook 04) | [`notebooks/04_EO_to_AA_isomerization.ipynb`](https://github.com/JackS9/phatpsy2/blob/master/notebooks/04_EO_to_AA_isomerization.ipynb) |
| Reproduction driver script | [`tools/run_eo_to_aa_localized_vb.py`](https://github.com/JackS9/phatpsy2/blob/master/tools/run_eo_to_aa_localized_vb.py) |
| Dynamic-correlation follow-up (`EO` / `TS1`, `DZ`/`DZP`) | [`notebooks/11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb`](https://github.com/JackS9/phatpsy2/blob/master/notebooks/11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb) |

---

## Concept Anchor (for HF / DFT / CI / PT / CC Readers)

- **Why a multiconfigurational active space is required:** Single-reference RHF or closed-shell KS-DFT fails along homolytic $\mathrm{C}_1\text{–}\mathrm{O}_1$ cleavage because the singlet biradical intermediate `BIRAD` cannot be represented by a single Slater determinant without breaking spin symmetry (UHF/UKS spin contamination). Here, `MaskedVB` solves a spin-adapted **`CAS(4e, 4o)`** active space ($2$ electrons from the breaking $\mathrm{C}_1\text{–}\mathrm{O}_1$ bond + $2$ electrons from the migrating $\mathrm{C}_2\text{–}\mathrm{H}_3$ bond) on a shared spin-restricted orbital set (`spin_unrestricted: false`, `net_spin: 0`).
- **How domain-constrained localized orbitals (`vb_orbital_specs`) work:** Instead of delocalizing the 10 doubly occupied inactive orbitals across the entire molecule as in canonical CASSCF, PHATPSY assigns each orbital an explicit **atomic-orbital (AO) support mask**:
  - **Core & lone pairs (5 inactive orbitals):** `C1` $1s$, `C2` $1s$, `O1` $1s$, and two `O1` lone pairs — each restricted to its own atom.
  - **Spectator $\sigma$ bonds (5 inactive orbitals):** `(C1, H1)`, `(C1, H2)`, `(C2, H4)`, `(C1, C2)`, and `(C2, O1)` — each restricted strictly to its two bonded atoms.
  - **Reactive core (4 active orbitals):** all 4 orbitals span the 4-atom reactive domain `{C1, C2, O1, H3}`, allowing smooth bond breaking and forming without domain switching across the entire reaction path.
- **Natural orbital occupations (NOONs) as a diradicalometer:** Diagonalizing the spin-summed active 1-RDM quantifies multireference character at every stationary point — from nearly closed-shell in `EO` (`[1.976, 1.923, 0.076, 0.024]`) to a textbook singlet biradical in `BIRAD` (`[1.973, 1.000, 1.000, 0.027]`, two exactly half-filled orbitals).
- **Static vs. dynamic correlation:** The `SZ/STO-6G` pathway below captures **static correlation** and yields clean stationary points, harmonic frequencies, and analytical gradients. Adding **dynamic (short-range) correlation** via `OO-MC-PDFT` or `OO-PT2` in larger `DZ`/`DZP` bases is covered in [MC-PDFT & OO-MC-PDFT](mc_pdft.md), [Local Pair-Domain PT2](pair_domain_pt2.md), and Notebook 11.

---

## Stationary-Point Summary (`CAS(4e, 4o)`, `SZ/STO-6G`)

All values below are taken directly from `data/eo_to_aa_localized_vb/summary.json` (`masked_vb`, `vb_wavefunction: cas`, `domain_mode: bond_local`, `core_embedding: all_electron`, `integral_backend: sto_ng`, `default_basis: SZ`, Stewart 1970 STO-6G):

| Point | $E_{\text{total}}$ (Ha) | $\Delta E$ (kcal/mol) | $\Delta G^\circ_{298}$ (kcal/mol) | $-V/T$ | $\mu$ (D) | $N_{\mathrm{imag}}$ ($\text{cm}^{-1}$) | Active NOONs |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`EO`** (reactant) | $-152.295193$ | $0.00$ | $0.00$ | $2.0152$ | $0.961$ | $0$ | `[1.976, 1.923, 0.076, 0.024]` |
| **`TS1`** (ring opening) | $-152.254332$ | $+25.64$ | $+21.26$ | $2.0142$ | $1.034$ | $1$ ($-318.24$) | `[1.974, 1.162, 0.837, 0.026]` |
| **`BIRAD`** (intermediate) | $-152.259448$ | $+22.43$ | $+18.93$ | $2.0141$ | $1.032$ | $0$ | `[1.973, 1.000, 1.000, 0.027]` |
| **`TS2`** (1,2-H shift) | $-152.206136$ | $+55.88$ | $+49.50$ | $2.0132$ | $1.186$ | $1$ ($-2261.53$) | `[1.930, 1.490, 0.511, 0.070]` |
| **`AA`** (product) | $-152.338047$ | $-26.89$ | $-29.23$ | $2.0154$ | $1.285$ | $0$ | `[1.975, 1.805, 0.195, 0.025]` |

### Key Relative Energetics & Geometric Milestones

- **Step 1 — $\mathrm{C}_1\text{–}\mathrm{O}_1$ ring opening (`EO → TS1 → BIRAD`):**
  - Forward barrier: $\Delta E^\ddagger_1 = +25.64\text{ kcal/mol}$ ($\Delta U^\ddagger_0 = +22.56$, $\Delta H^\ddagger_{298} = +23.03$, $\Delta G^\ddagger_{298} = +21.26\text{ kcal/mol}$).
  - $R(\mathrm{C}_1\text{–}\mathrm{O}_1)$ stretches from $1.594\text{ \AA}$ (`EO`) $\to$ $2.468\text{ \AA}$ (`TS1`) $\to$ $2.567\text{ \AA}$ (`BIRAD`), while $\angle(\mathrm{C}_1\mathrm{C}_2\mathrm{O}_1)$ opens from $62.9^\circ \to 105.4^\circ \to 112.1^\circ$.
  - `BIRAD` sits in a shallow singlet well $3.21\text{ kcal/mol}$ below `TS1` ($+22.43\text{ kcal/mol}$ above `EO`), with zero imaginary frequencies and a flat $R(\mathrm{C}_1\text{–}\mathrm{O}_1)$ ring-opened geometry.
- **Step 2 — 1,2-hydrogen shift (`BIRAD → TS2 → AA`):**
  - Step-2 barrier from `BIRAD`: $\Delta E^\ddagger_2 = +33.45\text{ kcal/mol}$ ($\Delta G^\ddagger_{298,2} = +30.57\text{ kcal/mol}$).
  - Overall rate-determining barrier relative to `EO`: $\Delta E^\ddagger_{\text{fwd}} = +55.88\text{ kcal/mol}$ ($\Delta G^\ddagger_{298} = +49.50\text{ kcal/mol}$), comparable in magnitude to the CCSD(T)/CBS stepwise reference ($\sim 53.0\text{ kcal/mol}$, see Notebook 04).
  - `TS2` is dominated by $\mathrm{H}_3$ migration (displacement norm $0.9835$ on the $-2261.53\text{ cm}^{-1}$ mode), with $R(\mathrm{C}_2\text{–}\mathrm{H}_3) = 1.393\text{ \AA}$ and $R(\mathrm{C}_1\text{–}\mathrm{H}_3) = 1.626\text{ \AA}$, while the $\mathrm{C}_2\text{–}\mathrm{O}_1$ carbonyl contracts from $1.514\text{ \AA}$ (`BIRAD`) $\to$ $1.425\text{ \AA}$ (`TS2`) $\to$ $1.345\text{ \AA}$ (`AA`).
- **Overall reaction:** $\Delta E_{\mathrm{rxn}} = -26.89\text{ kcal/mol}$ ($\Delta H^\circ_{298} = -27.28$, $\Delta G^\circ_{298} = -29.23\text{ kcal/mol}$).

!!! info "Framing Honesty: Basis Size & Dynamic Correlation"
    The 5-point optimization and Hessian characterization use the minimal **`SZ/STO-6G`** basis so full CI-NEB, P-RFO saddle refinement, and analytical-gradient frequency calculations stay tractable. Upgrading to `DZ`/`DZP` and adding dynamic correlation shifts the individual `EO → TS1` barrier substantially (see [MC-PDFT & OO-MC-PDFT](mc_pdft.md) and [Local Pair-Domain PT2](pair_domain_pt2.md) for the `DZ`/`DZP` reassessment tables, where `EO → TS1` moves from `17.26`/`33.16 kcal/mol` bare `MaskedVB` to `43.50`/`62.10 kcal/mol` with `OO-PT2` and `46.31`/`60.87 kcal/mol` with strict `OO-MC-PDFT`).

---

## Quick Usage

Run a single point on any of the 5 canonical decks from the CLI:

```bash
PYTHONPATH=. python -m phatpsy vb examples/EO_localized_vb.yaml -o eo_vb.json
PYTHONPATH=. python -m phatpsy vb examples/EO_Biradical_localized_vb.yaml -o birad_vb.json
```

Or inspect the saved pathway dataset directly in Python:

```python
import json
from pathlib import Path

summary = json.loads(Path("data/eo_to_aa_localized_vb/summary.json").read_text(encoding="utf-8"))
for name in ("EO", "TS1", "BIRAD", "TS", "AA"):
    pt = summary["stationary_points"][name]
    print(f"{name:5s}  E={pt['energy_ha']:.6f} Ha  nimag={pt['num_imaginary']}  NOONs={pt['active_natural_occupations']}")
```

For full interactive 3D visualizations, CI-NEB profiles, and the labeled heritage `phatpsy_scf` comparison (`examples/EO.yaml` $\to$ `examples/AA.yaml`), open [`notebooks/04_EO_to_AA_isomerization.ipynb`](https://github.com/JackS9/phatpsy2/blob/master/notebooks/04_EO_to_AA_isomerization.ipynb).
