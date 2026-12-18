# Ethylene Oxide to Acetaldehyde ($\mathrm{EO} \to \mathrm{AA}$): Stepwise Diradical Isomerization

The gas-phase thermal isomerization of **ethylene oxide** (oxirane, $\mathrm{c\text{-}C_2H_4O}$, **EO**, $R(\mathrm{C}_1\text{–}\mathrm{O}_1) = 3.0129\text{ Bohr} = 1.594\text{ \AA}$) to **acetaldehyde** ($\mathrm{CH_3CHO}$, **AA**) is the **Rung 3 polyatomic reaction-pathway tutorial** in PHATPSY 2.0. Rather than a concerted single-step rearrangement, it proceeds as a **two-step diradical mechanism**: homolytic $\mathrm{C}_1\text{–}\mathrm{O}_1$ ring opening across **TS1** forms an open-shell singlet **1,3-biradical intermediate** (`BIRAD`, $R(\mathrm{C}_1\text{–}\mathrm{O}_1) = 4.8506\text{ Bohr} = 2.567\text{ \AA}$), followed by a rate-determining 1,2-hydrogen shift ($\mathrm{H}_3$: $\mathrm{C}_2 \to \mathrm{C}_1$) across **TS2** to yield acetaldehyde.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **EO → AA Stepwise Isomerization (Localized VB CAS(4e,4o))** under **Tutorial Examples** in the **1. Deck Editor** dropdown, and click **Load Example**. The Console loads `examples/EO_localized_vb.yaml` and selects `POST /api/v1/vb` (all five stationary-point decks are selectable in the deck dropdown). Live execution runs locally — the Fortran 2018 computational core never runs inside the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Reactant: Ethylene oxide (`EO`, minimum) | `examples/EO_localized_vb.yaml` |
| Step-1 ring-opening saddle point (`TS1`, $N_{\mathrm{imag}} = 1$, orbital-seeded) | `examples/EO_to_Biradical_TS1_localized_vb.yaml` |
| Open-shell singlet biradical intermediate (`BIRAD`, minimum) | `examples/EO_Biradical_localized_vb.yaml` |
| Step-2 1,2-H-shift saddle point (`TS2`, keyed `"TS"` in JSON, $N_{\mathrm{imag}} = 1$) | `examples/EO_to_AA_TS_localized_vb.yaml` |
| Product: Acetaldehyde (`AA`, minimum) | `examples/AA_localized_vb.yaml` |
| Heritage comparison decks (`phatpsy_scf`, non-variational baseline) | `examples/EO.yaml`, `examples/AA.yaml` |
| Verified pathway dataset (all 5 points, frequencies, RRHO, NEB, cross-checks) | `data/eo_to_aa_localized_vb/summary.json` |
| Bidirectional IRC trajectories (Step 1: 50 pts; Step 2: 58 pts) | `data/eo_to_aa_localized_vb/irc_step1_ring_opening.json`, `data/eo_to_aa_localized_vb/irc_trajectory.json` |
| End-to-end reproduction driver script | `tools/run_eo_to_aa_localized_vb.py` |
| Read-first tutorial notebook (19 cells, committed outputs; >5 MB 3D orbital HTML trimmed in browser preview) | `notebooks/04_EO_to_AA_isomerization.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=04_EO_to_AA_isomerization.ipynb) |
| Post-VB dynamic correlation study (`EO` / `TS1`, `DZ`/`DZP`) | `notebooks/11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb) |
| Automated scientific & live anti-circular regression tests | `tests/test_eo_to_aa_localized_vb.py` |
| Console registration, deck round-trip & surface-parity tests | `tests/test_eo_to_aa_console_registration.py` |

---

## Why Localized VB Works Here

If you are coming from HF, DFT, CASSCF, PT2, or CC, five core concepts govern this polyatomic reaction pathway and translate directly into PHATPSY's localized valence-bond (`MaskedVB`) framework:

| Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Reaction path (`CI-NEB`, `P-RFO`, `IRC`)** | A minimum-energy pathway (MEP) connecting reactant to product on the $3N - 6 = 15$-dimensional potential energy surface. **Climbing-Image Nudged Elastic Band (`CI-NEB`)** relaxes a chain of geometries to bracket the barrier; **Partitioned Rational Function Optimization (`P-RFO`)** converges the peak to a true stationary saddle point ($\|\mathbf{g}\| \to 0$); and the **Intrinsic Reaction Coordinate (`IRC`)** integrates mass-weighted steepest descent forward and backward from the saddle to prove which two minima it connects. |
| **Transition state (`TS`) & singlet biradical (`BIRAD`)** | A **transition state** is a first-order saddle point whose Hessian has exactly one negative eigenvalue ($N_{\mathrm{imag}} = 1$, one imaginary harmonic frequency pointing along the reaction coordinate), whereas a **minimum** has $N_{\mathrm{imag}} = 0$. A **singlet biradical** (`BIRAD`, $\bullet\mathrm{CH}_2\text{–}\mathrm{CH}_2\text{–}\mathrm{O}\bullet$) is an open-shell singlet ($S = 0$, $2S + 1 = 1$) with two unpaired electrons in two nearly degenerate orbitals — a minimum ($N_{\mathrm{imag}} = 0$) that single-determinant RHF/RKS cannot represent qualitatively without artificial spin-symmetry breaking (UHF/UKS spin contamination). |
| **Static vs. dynamic correlation** | **Static (nondynamical) correlation** arises from near-degenerate electronic configurations (bond breaking in `TS1`/`TS2`, diradical pairing in `BIRAD`) and requires a multiconfigurational active space (`CAS(4e, 4o)` here, spin-restricted `spin_unrestricted: false`, `net_spin: 0`). **Dynamic (short-range) correlation** describes instantaneous electron–electron cusp avoidance across all occupied and virtual orbitals; bare `CAS(4e, 4o)` omits it (see [MC-PDFT & OO-MC-PDFT](mc_pdft.md) and [Local Pair-Domain PT2](pair_domain_pt2.md) for post-VB dynamic correlation). |
| **Domain-constrained localized orbitals (`vb_orbital_specs`)** | Unlike canonical CASSCF, which delocalizes inactive orbitals over the whole molecule, PHATPSY assigns each orbital an explicit atomic-orbital (AO) support mask (`domain_mode: bond_local`): **5 atomic core/lone-pair orbitals** (`C1` $1s$, `C2` $1s$, `O1` $1s$, and two `O1` lone pairs), **5 two-center spectator $\sigma$ bonds** (`C1–H1`, `C1–H2`, `C2–H4`, `C1–C2`, `C2–O1`), and **4 active orbitals** spanning the shared 4-atom reactive domain `{C1, C2, O1, H3}` so bonds break and form smoothly without domain switching. |
| **Natural orbital occupations (NOONs)** | Eigenvalues of the spin-summed active 1-RDM (summing to $4.000$). Values near `2` and `0` indicate closed-shell character (`EO`: `[1.976, 1.923, 0.076, 0.024]`), whereas two values near `1.000` (`BIRAD`: `[1.973, 1.000, 1.000, 0.027]`) are the unambiguous signature of a pure singlet biradical. |

---

## Basis Set & Method Framing

All five canonical decks use `method: masked_vb`, `vb_wavefunction: cas` (`CAS(4e, 4o)`), `domain_mode: bond_local`, `core_embedding: all_electron`, `environment_embedding: exact_joint_pk`, `integral_backend: sto_ng` (`sto_ng_primitives: 6`, Stewart 1970), `spin_unrestricted: false`, `net_spin: 0`, `max_cycles: 400`, `convergence: 1.0e-8`, and an explicit **`SZ`** basis (`control.default_basis: SZ` and per-atom `basis: SZ`) with identical atom ordering `['C1', 'C2', 'O1', 'H1', 'H2', 'H3', 'H4']`.

| Deck | Role | Method | Basis | Key Feature |
| :--- | :--- | :--- | :--- | :--- |
| `examples/EO_localized_vb.yaml` | **Primary (reactant)** | `masked_vb` (`CAS(4e,4o)`, `bond_local`, `STO-6G`) | **`SZ`** *(explicit)* | Closed-ring oxirane minimum ($N_{\mathrm{imag}} = 0$) |
| `examples/EO_to_Biradical_TS1_localized_vb.yaml` | **Primary (Step-1 TS)** | `masked_vb` (`CAS(4e,4o)`, `bond_local`, `STO-6G`) | **`SZ`** *(explicit)* | Ring-opening saddle ($N_{\mathrm{imag}} = 1$, explicit orbital `seed:` vectors) |
| `examples/EO_Biradical_localized_vb.yaml` | **Primary (intermediate)** | `masked_vb` (`CAS(4e,4o)`, `bond_local`, `STO-6G`) | **`SZ`** *(explicit)* | Singlet 1,3-biradical minimum ($N_{\mathrm{imag}} = 0$) |
| `examples/EO_to_AA_TS_localized_vb.yaml` | **Primary (Step-2 TS)** | `masked_vb` (`CAS(4e,4o)`, `bond_local`, `STO-6G`) | **`SZ`** *(explicit)* | 1,2-H-shift saddle ($N_{\mathrm{imag}} = 1$, keyed `"TS"` in `summary.json`) |
| `examples/AA_localized_vb.yaml` | **Primary (product)** | `masked_vb` (`CAS(4e,4o)`, `bond_local`, `STO-6G`) | **`SZ`** *(explicit)* | Acetaldehyde minimum ($N_{\mathrm{imag}} = 0$) |
| `examples/EO.yaml`, `examples/AA.yaml` | Heritage comparison | `phatpsy_scf` (`PhatpsyDriver`) | `DZP` *(driver default)* | Non-variational single-center baseline; no verified single TS |

!!! info "Method Limits, Basis Choice & Barrier Framing vs. Experiment"
    - **Explicit `SZ` vs. API default `ADF-TZP`:** `ControlConfig.localized_vb()` defaults to `ADF-TZP` when a basis is omitted. The five EO→AA decks set minimal **`SZ/STO-6G`** explicitly so full 7-image CI-NEB, P-RFO saddle refinement, analytical-gradient central Hessians, and 50/58-point bidirectional IRCs stay tractable end-to-end.
    - **Barrier comparison vs. CCSD(T)/CBS & gas-phase experiment (error-cancellation caveat):** High-level CCSD(T)/CBS benchmarks place the stepwise rate-determining barrier near **$\sim 53.0\text{ kcal/mol}$** (and gas-phase thermal pyrolysis experiments report activation energies in the **$\sim 52\text{–}57\text{ kcal/mol}$** range, with overall $\Delta H^\circ_{\mathrm{rxn}} \approx -27.2\text{ kcal/mol}$ from NIST enthalpies of formation). Bare `CAS(4e, 4o)` in `SZ/STO-6G` yields overall $\Delta E^\ddagger_{\text{fwd}} = +55.88\text{ kcal/mol}$ ($\Delta G^\ddagger_{298} = +49.50\text{ kcal/mol}$) and $\Delta H^\circ_{298} = -27.28\text{ kcal/mol}$. This close numerical agreement benefits from **partial error cancellation** between the minimal `SZ` basis and the omission of dynamic correlation: upgrading to `DZ`/`DZP` and adding dynamic correlation shifts the `EO → TS1` barrier substantially (bare `MaskedVB` `17.26`/`33.16 kcal/mol` $\to$ `OO-PT2` `43.50`/`62.10 kcal/mol`, strict `OO-MC-PDFT` `46.31`/`60.87 kcal/mol`; see [MC-PDFT & OO-MC-PDFT](mc_pdft.md) and [Local Pair-Domain PT2](pair_domain_pt2.md)).
    - **Orbital seeds on `TS1` and JSON key naming:** `examples/EO_to_Biradical_TS1_localized_vb.yaml` includes explicit `seed:` coefficient vectors on its 14 `vb_orbital_specs` entries to lock onto the open-shell ring-opening saddle branch cleanly without cold-start branch jumping. In `data/eo_to_aa_localized_vb/summary.json`, `TS2` is stored under key `"TS"` (matching `examples/EO_to_AA_TS_localized_vb.yaml`).
    - **Heritage `phatpsy_scf` comparison is non-variational:** Part I of Notebook 04 runs the historical single-center `phatpsy_scf` baseline (`-153.916293` $\to$ `-153.942228 Ha`, `-16.27 kcal/mol`) strictly for comparison; it has no verified single transition state.

### Headline Computed Quantities (`CAS(4e, 4o)`, `SZ/STO-6G`, `THREADS=1`)

All values below are taken directly from `data/eo_to_aa_localized_vb/summary.json`:

| Point | $E_{\text{total}}$ (Ha) | $\Delta E$ (kcal/mol) | $\Delta G^\circ_{298}$ (kcal/mol) | $-V/T$ | $\mu$ (D) | $N_{\mathrm{imag}}$ ($\text{cm}^{-1}$) | Active NOONs |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`EO`** (reactant) | $-152.295193$ | $0.00$ | $0.00$ | $2.0152$ | $0.961$ | $0$ | `[1.976, 1.923, 0.076, 0.024]` |
| **`TS1`** (ring opening) | $-152.254332$ | $+25.64$ | $+21.26$ | $2.0142$ | $1.034$ | $1$ ($-318.24$) | `[1.974, 1.162, 0.837, 0.026]` |
| **`BIRAD`** (intermediate) | $-152.259448$ | $+22.43$ | $+18.93$ | $2.0141$ | $1.032$ | $0$ | `[1.973, 1.000, 1.000, 0.027]` |
| **`TS2`** (1,2-H shift) | $-152.206136$ | $+55.88$ | $+49.50$ | $2.0132$ | $1.186$ | $1$ ($-2261.53$) | `[1.930, 1.490, 0.511, 0.070]` |
| **`AA`** (product) | $-152.338047$ | $-26.89$ | $-29.23$ | $2.0154$ | $1.285$ | $0$ | `[1.975, 1.805, 0.195, 0.025]` |

- **Step 1 — $\mathrm{C}_1\text{–}\mathrm{O}_1$ ring opening (`EO → TS1 → BIRAD`):**
  - Forward barrier: $\Delta E^\ddagger_1 = +25.64\text{ kcal/mol}$ ($\Delta U^\ddagger_0 = +22.56$, $\Delta H^\ddagger_{298} = +23.03$, $\Delta G^\ddagger_{298} = +21.26\text{ kcal/mol}$).
  - $R(\mathrm{C}_1\text{–}\mathrm{O}_1)$ stretches from $1.594\text{ \AA}$ ($3.0129\text{ Bohr}$, `EO`) $\to$ $2.468\text{ \AA}$ ($4.6647\text{ Bohr}$, `TS1`) $\to$ $2.567\text{ \AA}$ ($4.8506\text{ Bohr}$, `BIRAD`), while $\angle(\mathrm{C}_1\mathrm{C}_2\mathrm{O}_1)$ opens from $62.91^\circ \to 105.38^\circ \to 112.11^\circ$.
  - `BIRAD` sits in a shallow singlet well $3.21\text{ kcal/mol}$ below `TS1` ($+22.43\text{ kcal/mol}$ above `EO`), with zero imaginary frequencies ($N_{\mathrm{imag}} = 0$) and two exactly half-filled active natural orbitals (`1.000`, `1.000`).
- **Step 2 — 1,2-hydrogen shift (`BIRAD → TS2 → AA`):**
  - Step-2 barrier from `BIRAD`: $\Delta E^\ddagger_2 = +33.45\text{ kcal/mol}$ ($\Delta G^\ddagger_{298,2} = +30.57\text{ kcal/mol}$).
  - Overall rate-determining barrier relative to `EO`: $\Delta E^\ddagger_{\text{fwd}} = +55.88\text{ kcal/mol}$ ($\Delta U^\ddagger_0 = +50.61$, $\Delta H^\ddagger_{298} = +51.02$, $\Delta G^\ddagger_{298} = +49.50\text{ kcal/mol}$).
  - `TS2` is dominated by $\mathrm{H}_3$ migration (displacement norm $0.9835$ on the $-2261.53\text{ cm}^{-1}$ mode), with $R(\mathrm{C}_2\text{–}\mathrm{H}_3) = 1.393\text{ \AA}$ and $R(\mathrm{C}_1\text{–}\mathrm{H}_3) = 1.626\text{ \AA}$, while the $\mathrm{C}_2\text{–}\mathrm{O}_1$ carbonyl contracts from $1.514\text{ \AA}$ (`BIRAD`) $\to$ $1.425\text{ \AA}$ (`TS2`) $\to$ $1.345\text{ \AA}$ (`AA`).
- **Overall reaction:** $\Delta E_{\mathrm{rxn}} = -26.89\text{ kcal/mol}$ ($\Delta U^\circ_0 = -27.83$, $\Delta H^\circ_{298} = -27.28$, $\Delta G^\circ_{298} = -29.23\text{ kcal/mol}$).
- **Basis, quadrature & RHF cross-checks at the `SZ/STO-6G` stationary geometries:**
  - `CAS(4e, 4o) / SZ STO-8G`: `TS1` $+25.60$, `BIRAD` $+22.39$, `TS2` $+55.85$, `AA` $-26.92\text{ kcal/mol}$ ($\le 0.04\text{ kcal/mol}$ contraction shift).
  - `CAS(4e, 4o) / DZ STO-6G`: `TS1` $+17.26$, `BIRAD` $+17.32$, `TS2` $+45.16$, `AA` $-39.92\text{ kcal/mol}$.
  - `RHF / DZ STO-6G`: `TS2` $+68.91\text{ kcal/mol}$, `AA` $-30.80\text{ kcal/mol}$ ($+23.75\text{ kcal/mol}$ static-correlation barrier overestimate vs. `CAS(4e, 4o)` in the same `DZ` basis).

---

## Numerical Reproducibility & Tolerances

Cross-platform verification in `tests/test_eo_to_aa_localized_vb.py` and `tests/test_eo_to_aa_console_registration.py` pairs every check with its numerical mechanism rather than asserting exact floating-point equality (`==`):

| Check | Tolerance | Numerical Mechanism |
| :--- | :--- | :--- |
| **Live single-point energy** (all 5 decks + interior Step-1 IRC point vs. JSON) | `1e-5 Ha` | Orbital-optimization stopping threshold (`convergence = 1e-8`, `max_cycles = 400`), 6-decimal YAML coordinate rounding (`< 5e-7 Bohr`), and cross-BLAS (Accelerate vs. OpenBLAS) rounding. |
| **Stationary-point analytical gradient norm** (`EO`, `TS1`, `BIRAD`, `TS2`, `AA`) | `< 5e-4 Ha/Bohr` | Geometry optimization and P-RFO saddle convergence threshold (observed `2.0e-5` to `2.2e-4 Ha/Bohr`) plus 6-decimal YAML coordinate rounding. |
| **Active NOON electron conservation** ($\sum n_i = 4.0$) | `1e-4` | 1-RDM trace conservation in the `CAS(4e, 4o)` active space across BLAS eigensolvers (every eigenvalue bounded in `[0, 2]` within `1e-6`). |
| **Singlet biradical NOON signature** (`BIRAD` $n_2, n_3$) | `[0.95, 1.05]` | Confirms genuine open-shell singlet diradical character (observed `1.00001`, `0.99963`) against small orbital-rotation differences. |
| **Deck-to-JSON coordinate parity** | `< 1e-6 Bohr` | 6-decimal YAML serialization of full-precision Bohr coordinates stored in `summary.json` (max observed difference `4.94e-7 Bohr`). |
| **IRC saddle peak & monotonicity** (`Step-1 IRC`) | `|s_peak| < 1e-8` | Exact saddle placement at $s = 0$ and strictly increasing mass-weighted arc length $s$ ($\text{Bohr}\cdot\text{amu}^{1/2}$). |

Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` (`THREADS=1`) when regenerating locally.

---

## Quick Usage

Run a single point on any of the 5 canonical decks from the CLI:

```bash
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/EO_localized_vb.yaml -o eo_vb.json
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/EO_Biradical_localized_vb.yaml -o birad_vb.json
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

For full interactive 3D IRC and orbital visualizations and the labeled heritage `phatpsy_scf` comparison (`examples/EO.yaml` $\to$ `examples/AA.yaml`), open [`notebooks/04_EO_to_AA_isomerization.ipynb`](https://github.com/JackS9/phatpsy2/blob/master/notebooks/04_EO_to_AA_isomerization.ipynb).

---

## Check Your Understanding

1. **Why does single-determinant RHF overestimate the `EO → TS2` barrier by `+23.75 kcal/mol` (`68.91` vs. `45.16 kcal/mol` in `DZ/STO-6G`)?**
   ??? note "Answer"
       Along homolytic $\mathrm{C}_1\text{–}\mathrm{O}_1$ cleavage and 1,2-hydrogen migration, the breaking bond acquires strong multiconfigurational (biradicaloid) character. RHF forces all electrons into doubly occupied spatial orbitals, introducing spurious ionic weight at stretched geometries and severely raising the transition-state energy. A `CAS(4e, 4o)` active space recovers this **static correlation** while keeping a pure spin-adapted singlet ($S = 0$).

2. **How do the active natural orbital occupations (NOONs) prove that `BIRAD` is a true singlet biradical intermediate rather than a closed-shell species or a transition state?**
   ??? note "Answer"
       First, harmonic frequency analysis gives $N_{\mathrm{imag}} = 0$ (all 15 vibrational frequencies real, lowest $197.04\text{ cm}^{-1}$), confirming `BIRAD` is a local minimum rather than a saddle point. Second, its active NOONs are `[1.973, 1.000, 1.000, 0.027]` — two orbitals with occupation $1.000$, the textbook signature of two unpaired electrons spin-coupled into an open-shell singlet.

3. **Why does the Step-2 IRC (`TS2`) stop at `BIRAD` on its `s < 0` side instead of returning all the way to closed-ring `EO`?**
   ??? note "Answer"
       An IRC follows steepest descent from a first-order saddle point until it reaches the first local minimum on each side. Because `BIRAD` is a genuine local minimum ($N_{\mathrm{imag}} = 0$, $3.21\text{ kcal/mol}$ below `TS1`) separating `TS1` from `TS2`, the reverse branch of `TS2` terminates in the `BIRAD` basin, while Step 1's IRC from `TS1` connects `BIRAD` back to closed-ring `EO`.

4. **Bare `CAS(4e, 4o)` in `SZ/STO-6G` gives an overall barrier of `+55.88 kcal/mol` ($\Delta G^\ddagger_{298} = +49.50\text{ kcal/mol}$), close to the CCSD(T)/CBS reference (`~53.0 kcal/mol`). Does that mean dynamic correlation is negligible here?**
   ??? note "Answer"
       No — the agreement benefits from **partial error cancellation** between the minimal `SZ` basis and missing dynamic correlation. When the basis is expanded to `DZ`/`DZP`, the bare `MaskedVB` `EO → TS1` barrier drops to `17.26`/`33.16 kcal/mol`, and adding orbital-optimized dynamic correlation (`OO-PT2` or `OO-MC-PDFT`) shifts it upward by `26–29 kcal/mol` (`43.50`/`62.10` and `46.31`/`60.87 kcal/mol`).
