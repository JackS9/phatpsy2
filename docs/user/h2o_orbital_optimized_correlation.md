# Water ($\mathrm{H}_2\mathrm{O}$): Orbital-Optimized Dynamic Correlation (`OO-MC-PDFT` & `OO-PT2`)

Bent gas-phase water ($\mathrm{H}_2\mathrm{O}$, $C_{2v}$ symmetry, canonical `yz`-plane geometry $R_{\mathrm{OH}} = 1.810\text{ Bohr} = 0.9578\text{ \AA}$, $\theta_{\mathrm{HOH}} = 104.48^\circ$) is the **Rung 4 orbital-optimized dynamic correlation tutorial** in PHATPSY 2.0. Starting from an exact-integral, bond-local `MaskedVB` `CAS(4e, 4o)` reference (`examples/H2O_localized_vb.yaml`, `DZ/STO-6G`), it demonstrates how to add dynamic electron correlation while preserving chemically interpretable localized orbitals via two **mutually exclusive** post-VB routes: **orbital-optimized MC-PDFT (`OO-MC-PDFT`)** and **orbital-optimized local pair-domain PT2 (`OO-PT2`)**.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **H2O Orbital-Optimized Dynamic Correlation (OO-MC-PDFT / OO-PT2)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, and click **Load Example**. The Console loads `examples/H2O_localized_vb.yaml` and selects `POST /api/v1/vb`. **Console OO controls are YAML-configured:** enable `OO-MC-PDFT` (`mc_pdft_functional: ftpbe`, `mc_pdft_optimize_orbitals: true`) **or** `OO-PT2` (`pt2_method: pair_domain_pt2`, `pt2_orbital_feedback: true`) directly in the YAML Deck Editor — never both at once. Live execution runs locally; the Fortran 2018 computational core never runs inside the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Canonical localized-VB deck (`DZ/STO-6G`, `yz`-plane, `bond_local`, `CAS(4e, 4o)`) | `examples/H2O_localized_vb.yaml` |
| Heritage comparison deck (`phatpsy_scf`, `DZP`, `yz`-plane, non-variational baseline) | `examples/H2O.yaml` |
| Pre-baked notebook demonstration stash (`artifact_role: "notebook_demonstration_stash"`) | `data/diagnostics/notebook_03_h2o_prestash.json` |
| Read-first tutorial notebook (23 cells, committed outputs; §8–§11 cover `MaskedVB` & OO) | `notebooks/03_H2O_water.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=03_H2O_water.ipynb) |
| Companion polyatomic OO study (`EO` / `TS1`, `DZ`/`DZP`, 1-hop localization-price reduction) | `notebooks/11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb) |
| Method reference: MC-PDFT & OO-MC-PDFT | [MC-PDFT & OO-MC-PDFT](mc_pdft.md) |
| Method reference: Local Pair-Domain PT2 & OO-PT2 | [Local Pair-Domain PT2](pair_domain_pt2.md) |
| Automated scientific, C1 guardrail & live regeneration tests | `tests/test_h2o_oo_tutorial.py` |
| Console registration, deck round-trip & surface-parity tests | `tests/test_h2o_console_registration.py` |

---

## Why Orbital-Optimized Localized VB Works Here

If you are coming from HF, DFT, CASSCF, NEVPT2/CASPT2, or CC, five core concepts govern post-VB dynamic correlation and explain why PHATPSY optimizes orbitals **inside localized atomic-orbital masks** rather than letting them delocalize freely:

| Concept | Plain-Language Meaning (HF/DFT/CI/PT Comparison) |
| :--- | :--- |
| **Orbital optimization interpretability** | In canonical CASSCF or orbital-optimized DFT/MP2, unconstrained orbital rotations freely mix bonds and lone pairs into canonical delocalized molecular orbitals. PHATPSY optimizes orbitals inside explicit **atomic-orbital support masks** (`domain_mode: bond_local`, keeping `O1` core/lone pairs on `{O1}` and each $\mathrm{O}\text{–}\mathrm{H}$ bond pair on `{O1, H_i}`), enforcing **`mask_leakage = 0.0`**. Diagnostics (`max_orb_rotation_rad`, Löwdin neighbor tail weights in 1-hop `OO-MC-PDFT`, and $\Delta E_{\mathrm{ref}}$ in `OO-PT2`) report directly how much the localized orbitals relaxed without losing their chemical identity. |
| **Static vs. dynamic correlation** | **Static (nondynamical) correlation** arises from near-degenerate electronic configurations — left–right correlation inside the two covalent $\mathrm{O}\text{–}\mathrm{H}$ bonds (and dominates during bond stretching or in diradicals such as $\mathrm{EO} \to \mathrm{AA}$). Bare `MaskedVB` (`CAS(4e, 4o)`) captures this static correlation directly. **Dynamic (short-range) correlation** describes instantaneous electron–electron Coulomb cusp avoidance across the outer virtual space; a compact valence CAS omits it, leaving total energies too high and underestimating bond energies. |
| **On-top pair density $\Pi(\mathbf{r})$ & ratio $R(\mathbf{r})$** | Familiar Kohn–Sham DFT functionals depend on spin densities $(\rho_\alpha(\mathbf{r}), \rho_\beta(\mathbf{r}))$, which cannot distinguish a spin-pure open-shell singlet from a closed shell without breaking spin symmetry. The **on-top pair density** $\Pi(\mathbf{r})$ is the probability density of finding two opposite-spin electrons at the same spatial point $\mathbf{r}$, computed directly from the multiconfigurational 2-RDM. Its dimensionless ratio $R(\mathbf{r}) = 4\Pi(\mathbf{r}) / \rho(\mathbf{r})^2$ approaches **`1`** in closed-shell doubly occupied regions and **`0`** in unpaired or diradicaloid regions. `ftPBE` smoothly translates $(\rho, \Pi)$ into effective spin densities to evaluate $E_{\mathrm{ot}}[\rho, \Pi]$ with zero double counting of exchange-correlation. |
| **Natural orbitals & NOONs** | **Natural orbitals** are the eigenvectors of the spin-summed active one-particle reduced density matrix (1-RDM), and their eigenvalues are the **natural orbital occupation numbers (NOONs)** (summing to the active electron count, $4.000$ here). Occupations near `2` and `0` (`[1.977, 1.975, 0.024, 0.024]` for equilibrium $\mathrm{H}_2\mathrm{O}$) confirm closed-shell covalent $\mathrm{O}\text{–}\mathrm{H}$ bonds with modest static left–right correlation — contrasting with `[1.973, 1.000, 1.000, 0.027]` in a pure singlet biradical. |
| **`OO-MC-PDFT` vs. `OO-PT2` (C1 contract — never summed)** | PHATPSY provides two **mutually exclusive** post-VB dynamic-correlation methods (the **C1 combination contract**): **`OO-MC-PDFT`** (`mc_pdft_functional: ftpbe`, `mc_pdft_optimize_orbitals: true`) replaces wavefunction exchange-correlation with a real-space on-top pair-density functional (yielding **spatial** $R(\mathbf{r})$ and $\rho\varepsilon_{\mathrm{ot}}$ diagnostics, default `mask_hops = 1` with Löwdin tail-weight budget $\le 0.15$); **`OO-PT2`** (`pt2_method: pair_domain_pt2`, `pt2_orbital_feedback: true`) adds a Dyall-type second-order perturbation correction across `tier_1` local projected-atomic-orbital (PAO) virtual domains (yielding **per-pair** Nesbet-compatible correlation energies, strictly `mask_hops = 0` with anti-collapse reference-rise guard `pt2_max_ref_rise_ha: 0.05 Ha`). **Never sum them:** both target dynamic correlation, and enabling both raises `ValueError` (HTTP `400` `C1_COMBINATION_CONFLICT`). |

---

## Basis Set & Method Framing

The canonical Rung 4 deck (`examples/H2O_localized_vb.yaml`) uses `method: masked_vb`, `vb_wavefunction: cas` (`CAS(4e, 4o)`), `domain_mode: bond_local`, `core_embedding: all_electron`, `environment_embedding: none`, `integral_backend: sto_ng` (`sto_ng_primitives: 6`), `spin_unrestricted: false`, `net_spin: 0`, `physical_net_spin: 0`, `max_cycles: 400`, `convergence: 1.0e-8`, and an explicit **`DZ`** basis (`control.default_basis: DZ` and per-atom `basis: DZ`) on the standardized **`yz`-plane** geometry (`O1` at `[0, 0, 0]`, `H1`/`H2` at `[0, ±1.430955, 1.108363] Bohr`, matching `examples/H2O.yaml`).

| Deck | Role | Method | Basis | Geometry & Spin Framing |
| :--- | :--- | :--- | :--- | :--- |
| `examples/H2O_localized_vb.yaml` | **Primary (Rung 4)** | `masked_vb` (`CAS(4e, 4o)`, `bond_local`, `STO-6G`) + opt-in `OO-MC-PDFT` or `OO-PT2` | **`DZ`** *(explicit)* | `yz`-plane ($1.810\text{ Bohr}$, $104.48^\circ$), explicit singlet (`net_spin: 0`, `physical_net_spin: 0`) |
| `examples/H2O.yaml` | Heritage comparison | `phatpsy_scf` (`PhatpsyDriver`) | `DZP` *(driver default)* | `yz`-plane ($1.810\text{ Bohr}$, $104.48^\circ$), atom-label `net_spin: -1` (non-variational baseline) |

!!! info "Method Limits, Basis Choice & Dynamic-Correlation Framing"
    - **Explicit `DZ` vs. API default `ADF-TZP`:** `ControlConfig.localized_vb()` defaults to `ADF-TZP` when a basis is omitted. `examples/H2O_localized_vb.yaml` sets **`DZ/STO-6G`** explicitly to match `examples/N2_localized_vb.yaml`, `examples/CO_localized_vb.yaml`, and the polyatomic `EO` dynamic-correlation study (Notebook 11).
    - **Basis-set & exact-energy offset:** Exact non-relativistic water sits near $E_{\mathrm{exact}} \approx -76.438\text{ Ha}$ (HF/CBS $\approx -76.068\text{ Ha}$, experimental dipole $\mu = 1.855\text{ D}$). Bare `MaskedVB` `CAS(4e, 4o)` in unpolarized `DZ/STO-6G` gives $E = -75.959079\text{ Ha}$ ($-V/T = 1.9984$) and $\mu = 2.166\text{ D}$ (the $+0.31\text{ D}$ dipole overestimate reflects missing $d$/$p$ polarization functions and dynamic correlation). `OO-MC-PDFT` (`ftPBE`, `-76.253350 Ha` strict / `-76.253345 Ha` 1-hop) and `OO-PT2` (`tier_1`, `-76.084186 Ha`) recover dynamic correlation within `DZ`, with the remaining offset vs. $-76.438\text{ Ha}$ dominated by the unpolarized `DZ/STO-6G` basis.
    - **Why strict (`mask_hops=0`) and 1-hop (`mask_hops=1`) `OO-MC-PDFT` nearly coincide on $\mathrm{H}_2\mathrm{O}$:** Because both $\mathrm{O}\text{–}\mathrm{H}$ bonds already share atom `O1` and `H1`/`H2` are terminal atoms, expanding the mask by 1 bonded hop adds only small $\mathrm{H}_1 \leftrightarrow \mathrm{H}_2$ and lone-pair-to-$\mathrm{H}$ tails (`mean_tail_weight_active = 0.0071`, `mean_tail_weight_valence = 0.0191`, budget $\le 0.15$). Strict and 1-hop energies therefore differ by only `0.005 mHa` at `max_iter = 60`. In larger polyatomics with non-bonded neighbors (such as `EO` in Notebook 11), 1-hop cuts the `OO-CAS` localization price by `103.3%` while staying well below the `0.15` locality budget.
    - **Why `OO-PT2` stays strictly `mask_hops=0` with `ref_rise_guard`:** Non-variational second-order perturbation energy can artificially lower $E_{\mathrm{tot}}$ by distorting the reference wavefunction (`delta_e_ref_mha > 0`). PHATPSY therefore enforces `pt2_max_ref_rise_ha = 0.05 Ha` (`50 mHa`) — halting $\mathrm{H}_2\mathrm{O}$ cleanly at iteration 6 ($\Delta E_{\mathrm{ref}} = +49.96\text{ mHa}$, `max_orb_rotation_rad = 0.0766`) — and rejects `mask_hops: 1` paired with `pt2_orbital_feedback: true` (`ValueError` / HTTP `400` `MASK_HOPS_PT2_CONFLICT`).
    - **Console OO remains YAML-configured:** Dedicated form widgets for `OO-MC-PDFT`, `OO-PT2`, and `mask_hops` are intentionally omitted from the Web Console form; edit the YAML block in the Deck Editor or pass flags via the CLI / Python API.

### Headline Computed Quantities (`DZ/STO-6G`, `yz`-plane, `CAS(4e, 4o)`, `THREADS=1`)

All values below match `data/diagnostics/notebook_03_h2o_prestash.json` (cell 19) to every displayed decimal place:

| Method | `mask_hops` | $E_{\mathrm{total}}$ (Ha) | $\Delta E_{\mathrm{OO}}$ (mHa) | Max Rot (rad) | Stop / Diagnostics |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **Bare `MaskedVB` (`bond_local`)** | `0` | $-75.959079$ | — | `0.0000` | converged (`-V/T = 1.9984`, $\mu = 2.166\text{ D}$) |
| **Bare `CAS(4e, 4o)` (`delocalized`)** | — | $-75.959480$ | — | `0.0000` | $\Delta E_{\mathrm{loc}} = +0.402\text{ mHa}$ (localization price) |
| **Unrelaxed `MC-PDFT` (`ftPBE`, `grid_level=4`)** | `0` | $-76.240363$ | — | `0.0000` | $E_{\mathrm{ot}} = -9.2550\text{ Ha}$ ($\Delta E = -281.284\text{ mHa}$ vs. bare) |
| **`OO-MC-PDFT` strict (`ftPBE`, `grid_level=4`)** | `0` | $-76.253350$ | $-12.987$ | `0.4614` | `max_iter` (60 iters, `mask_leakage = 0.0`) |
| **`OO-MC-PDFT` 1-hop (`ftPBE`, auto default)** | `1` | $-76.253345$ | $-12.712$ | `0.4666` | `max_iter` (60 iters, `mask_leakage = 0.0`, `mean_act = 0.0071`) |
| **Unrelaxed `PT2` (`tier_1`)** | `0` | $-76.051717$ | — | `0.0000` | $\Delta E_{\mathrm{corr}} = -92.639\text{ mHa}$ (iter-0 reference) |
| **`OO-PT2` (`tier_1`, strict)** | `0` | $-76.084186$ | $-32.468$ | `0.0766` | `ref_rise_guard` (6 iters, $\Delta E_{\mathrm{ref}} = +49.96\text{ mHa}$, `mask_leakage = 0.0`) |

- **Active natural orbital occupations (bare `MaskedVB`):** `[1.977054, 1.975120, 0.024213, 0.023613]` (sum $= 4.000000$).
- **Variational domain ordering:** `strict_1c` ($-75.950468\text{ Ha}$) $>$ `bond_local` ($-75.959079\text{ Ha}$) $>$ `delocalized` ($-75.959480\text{ Ha}$), with a tiny `+0.402 mHa` localization price.
- **1-hop `OO-MC-PDFT` Löwdin neighbor tail weights:** `mean_tail_weight_active = 0.0071`, `max_tail_weight_active = 0.0138`, `mean_tail_weight_valence = 0.0191`, `max_tail_weight_valence = 0.0864` (all well within the `0.15` locality budget; `conjugated_pi_delocalization_warning = false`).

---

## Numerical Reproducibility & Tolerances

Cross-platform verification in `tests/test_h2o_oo_tutorial.py` and `tests/test_h2o_console_registration.py` pairs every check with its numerical mechanism rather than asserting exact floating-point equality (`==`):

| Check | Tolerance | Numerical Mechanism |
| :--- | :--- | :--- |
| **Live single-point energy** (bare `MaskedVB`, unrelaxed `MC-PDFT`, `OO-PT2` vs. stash) | `1e-5 Ha` | Iterative orbital-optimization stopping precision (`convergence = 1e-8`, gauge-invariant spectral block-Fock preconditioner) and cross-BLAS (Accelerate vs. OpenBLAS) floating-point rounding at `THREADS=1`. |
| **Virial ratio `-V/T` & dipole moment $\mu$** | `1e-4` / `1e-4 D` | Propagated orbital-rotation convergence tolerance (`1e-8` energy $\implies \mathcal{O}(10^{-4})$ orbital-coefficient/expectation-value sensitivity) across BLAS eigensolvers. |
| **Active NOON trace conservation** ($\sum n_i = 4.0$) & individual NOONs | `1e-10` (trace) / `1e-4` (per-NOON) | Exact 1-RDM trace conservation (magnitude-scaled ULP floor $\max(10^{-12}, 128\,\varepsilon\,\lvert 4\rvert)$) and cross-BLAS eigensolver rounding on active 1-RDM eigenvalues. |
| **Orbital rotation norm (`max_orb_rotation_rad`)** | `1e-4 rad` | Optimizer step stopping precision across BLAS backends at `THREADS=1`. |
| **Mask integrity (`mask_leakage`)** | `0.0` (exact) | Structural zero enforced by AO-mask projection on every Riemannian / L-BFGS orbital step. |
| **Deck-to-heritage geometry parity** (`examples/H2O_localized_vb.yaml` vs. `examples/H2O.yaml`) | `< 1e-6 Bohr` | 6-decimal YAML coordinate serialization on the canonical `yz`-plane geometry. |

Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` (`THREADS=1`) when regenerating locally.

---

## Quick Usage

Run the canonical bare `MaskedVB` deck, or select **one** opt-in dynamic-correlation alternative (`OO-MC-PDFT` **or** `OO-PT2`, never both) from the CLI:

```bash
# 1. Bare localized VB reference (CAS(4e,4o), DZ/STO-6G)
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/H2O_localized_vb.yaml -o h2o_vb.json

# 2a. Alternative A: OO-MC-PDFT (ftPBE, auto 1-hop mask_hops=1)
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/H2O_localized_vb.yaml \
  --mc-pdft ftpbe --mc-pdft-optimize-orbitals --mc-pdft-grid-level 4 -o h2o_oo_mcpdft.json

# 2b. Alternative B: OO-PT2 (tier_1, strict mask_hops=0, anti-collapse ref_rise_guard=0.05 Ha)
PYTHONPATH=. .venv/bin/python -m phatpsy vb examples/H2O_localized_vb.yaml \
  --pt2 pair_domain_pt2 --pt2-orbital-feedback -o h2o_oo_pt2.json
```

Or inspect the pre-baked Rung 4 comparison stash directly in Python:

```python
import json
from pathlib import Path

stash = json.loads(Path("data/diagnostics/notebook_03_h2o_prestash.json").read_text(encoding="utf-8"))
c19 = stash["cells"]["19"]
print("Bare MaskedVB:", f"{c19['bare_masked_vb']['energy_ha']:.6f} Ha", "NOONs:", c19["bare_masked_vb"]["active_noons"])
print("OO-MC-PDFT strict:", f"{c19['oo_mc_pdft_strict']['energy_ha']:.6f} Ha", f"dE_OO={c19['oo_mc_pdft_strict']['delta_e_oo_mha']:+.3f} mHa")
print("OO-MC-PDFT 1-hop :", f"{c19['oo_mc_pdft_one_hop']['energy_ha']:.6f} Ha", f"mean_act={c19['oo_mc_pdft_one_hop']['tail_weights']['mean_tail_weight_active']:.4f}")
print("OO-PT2 (tier_1)  :", f"{c19['oo_pt2_tier1']['e_tot_ha']:.6f} Ha", f"stop={c19['oo_pt2_tier1']['stop_reason']}")
```

For the full walkthrough — including the labeled heritage `phatpsy_scf` comparison (`examples/H2O.yaml`, `DZP`), CPHF vibrations, BFGS optimization, exact `MaskedVB` regime ordering, and interactive exercises — open [`notebooks/03_H2O_water.ipynb`](https://github.com/JackS9/phatpsy2/blob/master/notebooks/03_H2O_water.ipynb).

---

## Check Your Understanding

1. **Why does PHATPSY enforce the C1 combination contract (forbidding `mc_pdft_functional` and `pt2_method` in the same calculation)?**
   ??? note "Answer"
       Both `OO-MC-PDFT` and `OO-PT2` target **short-range dynamic electron correlation** missing from the bare `CAS(4e, 4o)` reference. Summing a density-functional on-top correlation energy with a second-order perturbation energy would **double-count** dynamic correlation and break physical interpretability. Choose `OO-MC-PDFT` for real-space on-top density diagnostics or `OO-PT2` for per-pair wavefunction perturbation diagnostics — never both.

2. **What do the active NOONs `[1.977, 1.975, 0.024, 0.024]` tell you about equilibrium $\mathrm{H}_2\mathrm{O}$ compared with a diradical like `BIRAD` (`[1.973, 1.000, 1.000, 0.027]`), and how does that show up in the on-top ratio $R(\mathbf{r})$?**
   ??? note "Answer"
       Occupations close to `2` and `0` (`1.977`, `1.975` and `0.024`, `0.024`) show that equilibrium water is predominantly closed-shell with only modest left–right static correlation in its two covalent $\mathrm{O}\text{–}\mathrm{H}$ bonds (whereas two occupations of `1.000` diagnose two unpaired electrons in a singlet biradical). Correspondingly, the on-top pair-density ratio $R(\mathbf{r}) = 4\Pi(\mathbf{r}) / \rho(\mathbf{r})^2$ stays close to **`1`** across the paired bonding and lone-pair regions of water, rather than dropping toward **`0`** as it does on radical centers.

3. **How do `mask_leakage = 0.0`, 1-hop tail weights (`mean_tail_weight_active = 0.0071`), and `ref_rise_guard` (`+49.96 mHa`) protect orbital-optimization interpretability?**
   ??? note "Answer"
       Enforcing `mask_leakage = 0.0` guarantees that every orbital stays strictly within its assigned atomic-orbital support mask during optimization, preventing canonical delocalization across the molecule. When 1-hop relaxation is enabled for `OO-MC-PDFT`, Löwdin neighbor tail weights measure the exact delocalization into bonded neighbors (`0.0071` active mean, far below the `0.15` budget). For non-variational `OO-PT2`, `pt2_max_ref_rise_ha = 0.05 Ha` stops optimization at iteration 6 (`+49.96 mHa`) before reference distortion can cause perturbative collapse.

4. **Even after adding `OO-MC-PDFT` (`-76.253350 Ha`) or `OO-PT2` (`-76.084186 Ha`), the total energy sits above exact non-relativistic water (`-76.438 Ha`). Why?**
   ??? note "Answer"
       The canonical tutorial deck uses an explicit unpolarized **`DZ/STO-6G`** basis (no $d$ functions on O or $p$ functions on H, and a compact 6-Gaussian contraction of Slater functions). Reaching the complete-basis-set (CBS) limit requires polarized/triple-zeta bases (`DZP`, `ADF-TZP`, `ADF-TZ2P`) in addition to dynamic correlation.
