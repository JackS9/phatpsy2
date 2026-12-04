# Model Potentials: Theory and Constrained Fitting (Heritage & Non-Bonded Environment)

!!! note "Heritage & Non-Bonded Environment Role"
    In PHATPSY 2.0's Localized Valence-Bond (LVB) architecture, bonded interactions use exact one-, two-, and multi-center STO integrals ([Localized Valence-Bond Methodology](methodology_overview.md)). Single-center spherical model potentials documented here survive strictly for optional far-field non-bonded spectator environments (`environment_embedding: model_potential`) and the heritage `method: phatpsy_scf` engine — see [Heritage Overview](heritage/index.md) and Section 10 below for the Stage 3 non-variational finding.

> **Source:** Jack A. Smith, *A Projected Hamiltonian Approach to Polyatomic Systems* (1978), Chapter 4: *A Model Approximation to the Effective One-Electron Interatomic Coulomb Potential*.  
> **Implementation:** [`src/analys.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/analys.f90) (Modern LAPACK `dgels`) | Legacy: `src/analys.f`

---

## 1. Physical Principle

In all-electron polyatomic calculations, evaluating the interatomic Coulomb potential involves computing two-center charge distribution potentials over non-spherical overlap densities.

In the **Projected Hamiltonian Approach**, the electrostatic potential field produced by an atomic center $B$ on electrons centered around another atom $A$ is approximated by a **spherically symmetric model potential**:
$$V_B^{\text{model}}(r_B) = -\frac{Z_B^*}{r_B} + \sum_{k=1}^{K_B} c_k^B e^{-\zeta_k^B r_B}$$
where:
- $r_B = |\mathbf{r} - \mathbf{R}_B|$ is the radial distance from nucleus $B$.
- $Z_B^*$ is the effective nuclear charge (nuclear charge minus core electrons if core-projected).
- $\{\zeta_k^B\}$ are fixed radial screening exponents.
- $\{c_k^B\}$ are expansion coefficients determined dynamically by linear least-squares fitting at every SCF cycle.

---

## 2. Boundary Constraints & Weighting Scheme

The fitting must reproduce both short-range nuclear physics and long-range electrostatic asymptotics. PHATPSY enforces these through five weighted conditions (`WGT0` through `WGT2` in namelist `&CTLINP`):

1. **Nuclear Cusp Condition (`WGT0`):**
   As $r_B \to 0$, the potential must approach $-Z_B/r_B$:
   $$\lim_{r_B \to 0} \left( V_B^{\text{model}}(r_B) + \frac{Z_B^*}{r_B} \right) = \sum_{k=1}^{K_B} c_k^B = -Z_B + Z_B^*$$
   This ensures the nuclear potential cusp is exact at the nucleus.

2. **Poisson Total Charge Conservation (`WGT1`):**
   Integrating the Laplacian of the model potential over all space must yield the exact net electronic charge $Q_B$ on center $B$:
   $$\int \nabla^2 V_B^{\text{model}} d^3r = 4\pi \sum_{k=1}^{K_B} \frac{c_k^B}{(\zeta_k^B)^2} = 4\pi Q_B$$

3. **Core Shell Potential Matching (`WGTC`):**
   Matches the model potential against the exact Hartree-Fock potential within the core orbital radii.

4. **Valence Shell Potential Matching (`WGTV`):**
   Matches the potential in the bonding/valence region where chemical overlap occurs.

5. **External Field Matching (`WGT2`):**
   Matches the asymptotic decaying potential in the outer tail of the atomic density.

---

## 3. Modernized Fitting Implementation via LAPACK SVD (`DGELSD`)

In the legacy code (`src/analys.f`), the constrained linear system was solved using custom matrix inversion and heuristic pivots.

In **PHATPSY 2.0** ([`src/analys.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/analys.f90)), the fitting is solved as a rank-deficient or ill-conditioned linear least-squares problem using standard LAPACK singular value decomposition (SVD):
```fortran
call DGELSD(nfit, nfit, 1, a_full, nfit, rhs, nfit, s_svd, 1.0d-10, &
            rank, work, lwork, iwork, info)
```
- **Stability:** Minimum-norm SVD solution avoids the severe numerical instability of near-singular overlap matrices for diffuse STO bases.
- **Analytical Cusp Constraints:** Enforces exact nuclear cusp ($Z_p(0) = Z - N_{\text{core}}$) and derivative slope ($(dZ_p/dr)_{r=0} = -2 Z (Z - N_{\text{core}})$).
- **Dynamic STO Exponent Optimization:** Screening exponents $\{\zeta_k^B\}$ are refined via gradient optimization, retiring fixed tables.
- **In-Memory Storage:** The fitting grid and matrices are allocated dynamically in heap memory (`mol_ws`), removing all scratch disk files.

---

## 4. Spherically Symmetric DFT Exchange Kernels

In addition to Hartree-Fock exchange fitting, PHATPSY 2.0 incorporates modern density functional exchange kernels in [`src/exchange_dft.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/exchange_dft.f90) and [`phatpsy/exchange_dft.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/exchange_dft.py):
- **Local Slater Exchange:** $V_X^{\text{LDA}}(\rho) = -\alpha \frac{3}{2} \left(\frac{3}{\pi} \rho(r)\right)^{1/3}$
- **Becke 1988 (B88) Gradient Correction:** $F_x^{\text{B88}}(s) = 1 + \frac{\beta s^2}{1 + 6\beta s \sinh^{-1}(s)}$
- **Perdew-Burke-Ernzerhof (PBE) GGA:** $F_x^{\text{PBE}}(s) = 1 + \kappa - \frac{\kappa}{1 + \mu s^2 / \kappa}$

Radial integrals over STO basis functions are evaluated using Gauss-Legendre quadrature ($N=64$ nodes on $[0, \infty)$) with $< 10^{-11}\text{ Ha}$ analytical precision. Exposed via `ControlConfig(exchange_kernel="slater"|"becke88"|"pbe")`.

---

## 5. Default Grid-Based Screening Fit (`use_grid_fit`)

!!! note "Status & Author Approval"
    Enabled by default (`use_grid_fit: true`, `QGRDFT = .true.`, approved 2026-11-09). Implemented in `fit_screening_simplex` and `nnls_small` in `src/analys.f90`; exercised by `tests/test_grid_fit.py` and differentiated analytically in `phatpsy/cphf.py`. Passing `use_grid_fit: false` reverts to the orbital-expectation linear fit of Section 2.

### 5.1 Motivation

The orbital-expectation fit of Section 2 (`use_grid_fit: false`) determines all coefficients $\{c_k\}$ of Section 1 from the Coulomb expectation values of the atom's few orbitals. Measured on $\text{CO}$/DZ with the default exponents, that fit matrix is close to rank-deficient: after unit-diagonal scaling its four eigenvalues span $\sim 10^{-7}$ to $4$, and from the second SCF cycle (when the external-field term is switched on) its smallest eigenvalue is negative. The solved coefficients reach $|c_k| \approx 6$ with $\sum_k c_k$ fixed near $-N$, i.e. they cancel heavily, and small changes in the density swing the potential. Because the same fit is repeated every SCF cycle, this noise is fed back into the iteration.

By fitting the screening function directly on a radial grid under non-negativity and sum-to-one constraints (`use_grid_fit: true`), both charge conservation and the nuclear cusp condition hold by construction and coefficient cancellation is eliminated.

### 5.2 Formulation

Write the electronic part of the model potential as a screening function:

$$V_{\text{el}}(r) = \frac{N}{r}\left[1 - \sum_{k} w_k\, e^{-\zeta_k r}\right], \qquad w_k \ge 0, \quad \sum_k w_k = 1$$

This is the form of Section 1 with $c_k = -N w_k$. The far field $N/r$ (charge conservation) and a finite potential at $r=0$ (the nuclear cusp sum rule) then hold exactly, and every weight lies in $[0, 1]$, so no cancellation is possible. The weights are fitted to the screening function $S(r) = 1 - r V_{\text{el}}(r)/N$ computed from the current density on a logarithmic radial grid (400 points, $10^{-4}$ to $40$ bohr):

1. The spherically averaged density comes from `eval_atomic_rho` (`src/exchange_dft.f90`).
2. $V_{\text{el}} = Q(r)/r + U(r)$ with $Q(r) = \int_0^r 4\pi r'^2\rho\, dr'$ and $U(r) = \int_r^\infty 4\pi r'\rho\, dr'$ (trapezoid rule in $\ln r$).
3. A weighted non-negative least-squares fit (Lawson-Hanson) with grid weights $h\, r\, e^{-r/10}$, a heavily weighted sum-to-one row, and a tiny ridge toward a uniform mixture so that the solution is unique when exponentials are nearly collinear. The weights are renormalized to sum to exactly 1.

The exponents $\{\zeta_k\}$ are unchanged (the element's existing table, scaled by $Z^{1/3}$); the choice of exponent set is separate from this change. The fit weighting and grid are first choices and have not been tuned.

### 5.3 What was and was not verified

- Verified by `tests/test_grid_fit.py`: weights in $[0,1]$, $\sum w_k = 1$ and $\sum_k c_k = -c_1$ to $10^{-10}$, electron-count conservation, honest convergence, and bit-for-bit reproducibility, for closed-shell $\text{HF}$ (`_co_deck`, name kept for history) with `atomic_smearing = 1.0e-3`.
- Observed but not asserted: with both options on, $\text{CO}$ converged to two different states ($\approx -112.50$ and $\approx -112.61\text{ Ha}$, later invalidated as high-spin starts) depending on the damping history, and unseeded $\text{N}_2$ still shows a slow residual oscillation (see `ROADMAP.md`).

---

## 6. Smeared & Annealed Atomic Occupations (`atomic_smearing`)

!!! note "Status"
    Default `atomic_smearing: 0.0`. Implemented in `smear_atomic_occupations` and `effective_atomic_smearing` in `src/scf.f90`. At `0.0`, unseeded UHF atoms (`QNWVEC=F, QOPEN=T, QGFERM=F`) use automatic early-cycle annealing, a HOMO–LUMO gap floor, and a cycle-5 integer snap, while seeded (`QNWVEC=T`) and RHF decks use pure `MAXOVL` overlap-tracking; final default semantics are pending Decision 3 in `docs/development/scf-convergence-plan.md`.

In the default atomic SCF, occupation numbers belong to orbital slots and are re-assigned after every iteration by maximum-overlap matching of the new eigenvectors with the previous ones (`MAXOVL`/`NEWORD` in `src/scf.f90` and `src/linalg.f90`). When orbitals are nearly degenerate or cross during the iteration, this assignment flips on eigensolver noise of order $10^{-14}$, and identical inputs then give different SCF trajectories from the second cycle onward.

With `atomic_smearing` $= 0.0$ (default, or `"auto"`), unseeded UHF atoms run automatic early-cycle annealing + HOMO–LUMO gap floor + cycle-5 integer snap (`effective_atomic_smearing` in `src/scf.f90`), while seeded (`QNWVEC=T`), RHF, and `QGFERM` decks use pure `MAXOVL` overlap-tracking (**Decision 3 Option 3A**, ratified 2026-11-30). Setting `atomic_smearing` to `"off"` or `"maxovl"` emits `SMEARW=-1.000000` to explicitly opt out to pure `MAXOVL` everywhere. With `atomic_smearing` $= w > 0$ (Hartree), each spin channel instead uses fixed Fermi-Dirac occupations $f_i = [1 + e^{(\varepsilon_i - \mu)/w}]^{-1}$ with $\mu$ chosen by bisection so that the channel keeps its electron count. Occupations are then smooth functions of the eigenvalues, and the overlap-based reordering is skipped. This is a finite-width approximation to aufbau filling: it changes the atomic reference occupations by an amount that grows with $w$, so the width should be reported with any result that uses it.

---

## 7. Known Inconsistency: the `WGT1` Condition

Section 2 lists a Poisson total-charge condition weighted by `WGT1`. In the code, `WGT1` is read from the namelist and printed (`src/contrl.f90`, `src/state.f90`) but is not used in either the modern `src/analys.f90` or the legacy `legacy/analys.f` (where the corresponding terms are commented out). Total charge is enforced in the default fit only through the leading $1/r$ coefficient, and exactly in the grid fit of Section 5.

---

## 8. Selecting the Exponent Set

The exponents $\{\zeta_k\}$ of Section 1 are a per-element input. By default each element uses the built-in set (`TFEXP` in `src/state.f90`, scaled by $1.12956\,Z^{1/3}$, plus one extra exponential read from the deck). A deck can replace it with `elements.<symbol>.potential_exponents`, optionally with `potential_exponent_scale` (see `docs/user/yaml/overview.md`). The deck writer then emits `QTFPOT=F` and all model-potential terms for that element, and `RSCALE` when a scale is given (`phatpsy/schema.py`, `src/atomic.f90`).

### 8.1 Reproducible Stage 4 Exponent Study (Measurement Only — Defaults Unchanged)

Stage 4 of the [SCF Convergence Robustness Plan](../development/scf-convergence-plan.md) placed the exponent comparison under version control in `tools/run_exponent_study.py` and `data/diagnostics/exponent_study.json` (bit-reproducible across consecutive `THREADS=1` runs, `max_numeric_diff = 0.000e+00`). Across elements **H, C, N, O, F** (`DZ`) and molecules **$\text{H}_2$, $\text{HF}$, $\text{H}_2\text{O}$, $\text{N}_2$, $\text{CO}$, $\text{NO}$** (`DZ` and `DZP`, unseeded and seeded, `use_grid_fit=True`, `convergence=1e-6`, `max_cycles=300`, no extension):

| Candidate Set | `H` $S(r)$ RMS | Max Heavy $S(r)$ RMS | Max Bonded $|J_{\text{model}} - J_{\text{exact}}|$ (Ha) | Max Non-Bonded $R \ge 4\text{ Bohr}$ $|J_{\text{model}} - J_{\text{exact}}|$ (Ha) | Converged (`all` / `CO,N2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `default_tf` (`TFEXP` + `0.150`) | `0.03785` | `0.02501` (`O`) | `1.0657` (`NO`) | `2.299e-1` (`NO` $R=4$) | `20/24` / `6/8` |
| `et_beta_1.8` ($0.45\,\text{rscale}\cdot 1.8^k$) | `0.01443` | `0.00628` (`C`) | `0.1614` | `3.437e-2` | `20/24` / `6/8` |
| `et_beta_2.0` ($0.45\,\text{rscale}\cdot 2.0^k$) | `0.01582` | `0.00692` (`C`) | `0.1859` | `4.311e-2` | `20/24` / `6/8` |
| `et_beta_2.2` ($0.45\,\text{rscale}\cdot 2.2^k$) | `0.01488` | `0.00795` (`C`) | `0.2415` | `5.668e-2` | `20/24` / `6/8` |
| `free_2exp` (internal isolated-atom fit) | `0.01021` | `0.00421` (`C`) | `0.1276` | `1.796e-2` | `20/24` / `6/8` |
| `free_3exp` (internal isolated-atom fit) | `0.01021` | `0.00422` (`C`) | `0.1276` | `1.744e-2` | `20/24` / `6/8` |

Key findings informing **Decision 2** (**Option 2C approved and amended by Option D3 on 2026-12-01**, now live in `phatpsy/schema.py::load_default_potential_exponents()`):

1. **Core + valence structure:** Free 3-exponential fits collapse onto the 2-exponential solution (`free_2exp` optimal exponents in units of $\text{rscale}$: `C` `[0.69, 6.28]`, `N` `[0.78, 8.15]`, `O` `[0.85, 10.12]`, `F` `[0.92, 12.70]`; `H` collapses to a single exponential $\zeta \approx 1.30\text{ Bohr}^{-1}$), confirming that the default `TFEXP` ceiling ($3.52\,\text{rscale}$) misses the sharp $1s$ core of C–F.
2. **Non-bonded spectator Coulomb accuracy ($R = 4, 6, 8\text{ Bohr}$):** On `N2`/`CO`/`NO`, `default_tf` incurs `0.222–0.230 Ha` error at $R = 4\text{ Bohr}$ and `0.035–0.037 Ha` at $R = 6\text{ Bohr}$; `et_beta_2.0` reduces these by $5\times$–$8\times$ (`0.031–0.043 Ha` at $R=4$, `0.0045–0.0062 Ha` at $R=6$), and `free_2exp` reduces them by $12\times$–$18\times$ (`0.013–0.018 Ha` at $R=4$, `0.0018–0.0021 Ha` at $R=6$). On $\text{H}_2$ at $R = 8\text{ Bohr}$, error drops from `1.14e-3 Ha` (`default_tf`) to `3.96e-5 Ha` (`et_beta_2.0`) and `9.37e-6 Ha` (`free_2exp`).
3. **SCF convergence & non-variational gap:** With Stage 2's `qhom_open` fix in place, all 6 candidate sets achieve identical convergence (`20/24` total, `6/8` on `CO`/`N2`; only unseeded `CO` and `NO` fail across all sets). Across converged `DZ` diatomics, atomic $S(r)$ RMS correlates strongly with $|E_{\text{PHATPSY}} - E_{\text{det}}|$ on heavy-atom systems (Pearson $r = +0.9915$ on $\text{N}_2$, where the gap drops from `1.628 Ha` under `default_tf` to `1.002 Ha` under `et_beta_2.0` and `0.965 Ha` under `free_2exp`; $r = +0.9649$ on seeded $\text{HF}$), while shifting total energies by $+0.07$ to $+0.62\text{ Ha}$ relative to `default_tf`.
4. **Stage 5 & D4 Application (Decision 2C amended by D3 & D4, 2026-12-01):**
   - **Adopted `free_2exp` (`NVTERM=3`, `RSCALE=1.000000`, `QTFPOT=F`):** Heavy atoms `{C, N, O, F}` default to `free_2exp` loaded directly from `data/diagnostics/exponent_study.json`.
   - **Hydrogen (`H`, D3):** Remains on built-in `TFEXP` (`QTFPOT=T`, `NVTERM=5`) because single-exponential `NVTERM=2` (`1.298163`, `vcoef=[1.0, -1.0]`) raised the orbital-relaxation component of the unrelaxed `H2O` analytical gradient from `~0.17` to `~0.82 Ha/Bohr`, whereas `O=free_2exp, H=TFEXP` preserves both unrelaxed `H2O` gradient checks (`0.1490 < 0.20`, `0.0219 < 0.05`) and 7/7 CPHF parity (`6.76e-8 Ha/Bohr`).
   - **Universal `et_beta_2.0` fallback (D4):** All other elements without an adopted fitted entry default to $\zeta_k = 0.45\,\text{rscale}(Z)\cdot 2^k$ ($K=5$, `NVTERM=6`, `QTFPOT=F`, `RSCALE=1.000000`, $\text{rscale}(Z) = 1.12956\,Z^{1/3}$). Extending `tools/run_exponent_study.py` to `Li`, `Ni`, and `Ag` (`H/C/N/O/F` bit-identical, `max_diff = 0.0`) showed all three remain on `et_beta_2.0` under the strict adoption rule (`Li` `free_2exp` beats RMS `0.005394` vs `0.009134` but loses non-bonded Coulomb at $R = 4, 6, 8\text{ Bohr}$; `Ni` `0.004474` vs `0.003236` and `Ag` `0.001425` vs `0.001387` fail RMS; `Ag` `free_3exp` `0.001104` is recorded for [Periodic Table Exponent Fits Plan](../development/periodic-table-exponent-fits-plan.md)).
   - Known consequence: removing `TFEXP` over-binding lengthens the legacy `N2 DZP` equilibrium bond length from `~2.11` to $R_e \approx 2.35\text{ Bohr}$ ($E = -108.9287\text{ Ha}$, $-V/T = 1.9802$; the canonical `examples/n2.yaml` input geometry `2.0744 Bohr` is unchanged).

---

## 9. Polarized Basis (`DZP`) Potential Energy Surfaces & Phillips-Kleinman Regularization

!!! note "Diagnostic Script & Verification"
    Executable diagnostic script: `tools/diagnose_dzp_pes.py`. Exercised by `tests/test_basis_polarized.py` (`test_dzp_pes_and_geometry_optimization_bound_minima`) and `tests/test_cphf.py` (`test_cphf_dzp_polarization_separation_and_gradient_parity`).

### 9.1 Phase 1 Root-Cause Diagnosis

When polarization shells ($3d$ on $\text{B}\text{--}\text{Ne}$, $2p$ on $\text{H}\text{--}\text{He}$) are added to form the default `DZP` basis, three coupled effects occur if the two-center operators and Phillips-Kleinman (PK) projectors are applied uniformly across the full $M_{\text{STO}}$ basis:

1. **Two-Center Polarization Delocalization (`src/bloop.f90`, `src/scf.f90`, `phatpsy/cphf.py`):**
   Unoccupied polarization functions ($l > l_{\max,\text{val}}$, i.e. $3d$ on first-row atoms and $2p$ on $\text{H}$) have diffuse radial tails that overlap strongly with neighboring cores. Allowing two-center nuclear attraction (`zpot2a`), model-potential screening (`cpot2a`), and two-center exchange/Coulomb residuals (`pkpot(:, 6)`) to couple directly into the polarization shell ($i > n_{\text{act,sto}}$) causes unphysical charge delocalization into the neighbor's core. Restricting two-center attraction/screening and `pkpot(:, 6)` to the active core+valence STO subspace ($1 \dots n_{\text{act,sto}}$, while retaining full $M_{\text{STO}} \times M_{\text{STO}}$ intra-atomic Fock diagonalization in `solve_orthonormal_fock`) preserves physical intra-atomic $s\text{--}p\text{--}d$ polarization while eliminating inter-atomic basis-set superposition over-attraction. For Hydrogen ($Z \le 1.5$), $2p$ polarization two-center attraction is retained only in homonuclear $\text{H}_2$ ($Z_A \le 1.5$ and $Z_B \le 1.5$), where it provides the $\sigma_g$ polarization lowering required for $R_e(\text{H}_2) \approx 1.401\text{ Bohr}$.
2. **Phillips-Kleinman Pseudometric Regularization (`src/scf.f90:regularize_pk_projector`, `phatpsy/cphf.py`):**
   In multi-bonded diatomics ($\text{N}_2$, $\text{CO}$) at short internuclear distances ($R < 2.2\text{ Bohr}$), the raw environment overlap projector $P_{1,A}^{\text{raw}} = \sum_{B \ne A} S_{AB} D_{4,B} S_{BA}$ develops generalized eigenvalues $\lambda_{\max}(S_A^{-1/2} P_{1,A}^{\text{raw}} S_A^{-1/2}) \in [0.60, 0.96]$. Because the PK pseudometric $\tilde{S}_A = S_A - P_{1,A}$ enters as $\tilde{S}_A^{-1/2}$, an unregularized eigenvalue approaching $1$ amplifies short-range Pauli repulsion as $(1 - \lambda)^{-1}$ and creates a false barrier or repulsive wall. Smooth $C^1$ cubic Hermite capping at $\lambda_{\max} = 1 - \delta_{\text{reg}} = 0.58$ ($\delta_{\text{reg}} = 0.42$ when `QNWVEC` is active) bounds the pseudometric condition number while preserving continuous analytical CPHF derivatives.
3. **Seeded Hydrogen PK Rules (`src/bloop.f90`, `src/scf.f90`, `phatpsy/cphf.py`, `phatpsy/schema.py`):**
   - *Heteronuclear $\text{H}\text{--}\text{X}$ exemption — PHATPSY 2.0 implementation rule (motivated by the PK construction in Thesis Chapter III):* Hydrogen has no inner core shell, and in a covalent $\text{X}\text{--}\text{H}$ bond ($\text{O}\text{--}\text{H}$, $\text{N}\text{--}\text{H}$, $\text{C}\text{--}\text{H}$) the localized $\text{H}$ $1s$ orbital overlaps the heavy-atom lone pairs ($S \sim 0.4\text{--}0.5$). Applying PK projection between $\text{H}$ and $\text{X}$ unphysically projects out the $\text{X}\text{--}\text{H}$ $\sigma$ bond, so heteronuclear $\text{H}\text{--}\text{X}$ PK transfer is zero.
   - *Homonuclear $\text{H}\text{--}\text{H}$ Pauli repulsion under `QNWVEC` (empirically calibrated $w_{\text{HH}} = 0.40$):* When explicit spin-paired `valence_config` seeds are used in bent polyatomics such as $\text{H}_2\text{O}$ ($\text{O}$ $\alpha$ bonded to $\text{H}_1(\beta)$ and $\text{H}_2(\beta)$), the two non-bonded Hydrogen atoms carry parallel spins ($\beta, \beta$). Without homonuclear $\text{H}\text{--}\text{H}$ PK projection ($w_{\text{HH}} = 0$), $\text{H}_1(\beta)$ and $\text{H}_2(\beta)$ experience zero Pauli repulsion and the $\text{H}\text{--}\text{O}\text{--}\text{H}$ bond angle collapses toward $\le 90^\circ$. Scaling homonuclear $\text{H}\text{--}\text{H}$ PK transfer by $w_{\text{HH}} = 0.40$ when `QNWVEC` is active is an **empirical calibration** chosen to restore the $\text{H}_2\text{O}$ equilibrium bond angle ($\theta_e = 105.45^\circ$ in `DZP`); accordingly, the $\text{H}_2\text{O}$ bond angle in Section 9.2 is a calibration target rather than an independent validation. At $(R_{\text{OH}} = 1.810\text{ Bohr}, \theta = 104.48^\circ)$, the non-bonded $\text{H}\cdots\text{H}$ overlap is $S_{\text{HH}} \approx 0.298$ and the pseudometric eigenvalue $\lambda_{\max}(S_{\text{H}}^{-1/2} P_{1,\text{H}} S_{\text{H}}^{-1/2})$ scales linearly as $0.2950\,w_{\text{HH}}$ ($0.0885$ at $w_{\text{HH}} = 0.30$, $0.1180$ at $w_{\text{HH}} = 0.40$, $0.1475$ at $w_{\text{HH}} = 0.50$; `tools/diagnose_dzp_pes.py` Section 3). Full SCF re-optimization across $w_{\text{HH}} \ne 0.40$ requires recompiling `src/bloop.f90:312` and is not swept at runtime. *(Flagged for Chapter III author adjudication.)*

### 9.2 Verified `DZP` Benchmark Summary and Open Items

All rows below are reproduced under the current D3 exponent defaults (`C, N, O, F` on `free_2exp`; `H` on `TFEXP`) by `PYTHONPATH=. .venv/bin/python tools/diagnose_dzp_pes.py` and match the refreshed benchmark notebooks (`notebooks/01_N2_dinitrogen.ipynb`, `notebooks/02_CO_carbon_monoxide.ipynb`, `notebooks/03_H2O_water.ipynb`):

| Molecule | Basis | $R_e$ (Bohr) | Expt $R_e$ (Bohr) | $E(R_e)$ (Ha) | $-V/T$ | $\lambda_{\max}(P_1)$ at $R_{\text{disp}}$ | $\max \|g_{\text{CPHF}} - g_{\text{FD}}\|$ (Ha/Bohr) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\text{H}_2$ | `DZP` | $1.6034$ | $1.401$ | $-1.072591$ | $2.0640$ | $0.3551$ ($R=1.45$) | $2.68 \times 10^{-9}$ |
| $\text{N}_2$ | `DZP` | $2.3286$ | $2.0744$ | $-108.929078$ | $1.9796$ | $0.7757$ ($R=2.15$) | $1.00 \times 10^{-8}$ |
| $\text{CO}$ | `DZP` | $3.2553$ | $2.1322$ | $-112.307970$ | $1.9976$ | $0.7084$ ($R=2.25$) | $8.33 \times 10^{-10}$ |
| $\text{H}_2\text{O}$ | `DZP` | $1.7878$ ($\theta_e = 107.81^\circ$*) | $1.809$ ($104.5^\circ$) | $-76.202103$ | $2.0059$ | $0.1111$ ($R=1.85$) | $1.42 \times 10^{-9}$ |

*\*Note:* Under the pre-D3 `TFEXP` defaults, the empirical homonuclear $\text{H}\text{--}\text{H}$ PK weight $w_{\text{HH}} = 0.40$ (Section 9.1 item 3) was calibrated to $\theta_e(\text{H}_2\text{O}) = 105.45^\circ$ (not an independent validation). Historical pre-D3 (`TFEXP`) `DZP` values were: $\text{N}_2$ $R_e = 2.1129\text{ Bohr}$ ($E = -109.530037\text{ Ha}$), $\text{CO}$ $R_e = 2.4495\text{ Bohr}$ ($E = -112.652935\text{ Ha}$), and $\text{H}_2\text{O}$ $R_e = 1.7685\text{ Bohr}, \theta_e = 105.45^\circ$ ($E = -76.336507\text{ Ha}$); $\text{H}_2$ stays on `TFEXP` per Decision D3 and is unchanged.

- **Provenance & Settings (`tools/diagnose_dzp_pes.py`):**
  - **CPHF Gradient Parity (Section 1 of `tools/diagnose_dzp_pes.py`, `tests/test_cphf.py::test_cphf_dzp_polarization_separation_and_gradient_parity`):** Evaluated with `convergence=1e-10`, `max_cycles=200`, `use_grid_fit=True`, central finite-difference step `step_size=1e-4` Bohr at displaced geometries $\text{H}_2$ ($R=1.45\text{ Bohr}$), $\text{N}_2$ ($R=2.15\text{ Bohr}$), $\text{CO}$ ($R=2.25\text{ Bohr}$), and $\text{H}_2\text{O}$ ($R_{\text{OH}}=1.85\text{ Bohr}, \theta=104.5^\circ$).
  - **BFGS Geometry Optimization (Section 2 of `tools/diagnose_dzp_pes.py`, matching `notebooks/01_N2_dinitrogen.ipynb`, `02_CO_carbon_monoxide.ipynb`, `03_H2O_water.ipynb`):** Evaluated with `optimize_geometry(deck, max_steps=20, grad_tol=1e-3, finite_diff_step=0.005, warm_restart=True)` using `convergence=1e-6`, `max_cycles=200`:
    - $\text{H}_2$: `build_diatomic("H", "H", bond_length=1.401, basis="DZP", hybridization="s", spins=["up", "down"], valence_configs=[...], net_spin=0, physical_net_spin=0)` (converges in 3 BFGS steps to $R_e = 1.6034\text{ Bohr}$, $E = -1.072591\text{ Ha}$, $-V/T = 2.0640$).
    - $\text{N}_2$: `build_diatomic("N", "N", bond_length=2.0744, basis="DZP", hybridization="sp", spins=["up", "down"], valence_configs=[...], net_spin=0, physical_net_spin=0)` (converges in 4 BFGS steps to $R_e = 2.3286\text{ Bohr}$, $E = -108.929078\text{ Ha}$, $-V/T = 1.9796$; pre-D3 `TFEXP`: 3 steps, $R_e = 2.1129\text{ Bohr}$, $E = -109.530037\text{ Ha}$).
    - $\text{CO}$: `build_diatomic("C", "O", bond_length=2.132, basis="DZP", hybridization="sp", spins=["up", "down"], valence_configs=[...], net_spin=0, physical_net_spin=0)` with dative-$\pi$ fractional occupation sharing (converges in 9 BFGS steps to $R_e = 3.2553\text{ Bohr}$, $E = -112.307970\text{ Ha}$, $-V/T = 1.9976$; at $R_{\text{expt}} = 2.132\text{ Bohr}$, $E = -112.054746\text{ Ha}$; pre-D3 `TFEXP`: 6 steps, $R_e = 2.4495\text{ Bohr}$, $E = -112.652935\text{ Ha}$).
    - $\text{H}_2\text{O}$: `build_molecule([("O", ...), ("H", ...), ("H", ...)], basis="DZP", spins=["up", "down", "down"], hybridization=["sp3", "s", "s"], valence_configs=[...], net_spin=-1, physical_net_spin=0)` starting from $R_0 = 1.810\text{ Bohr}, \theta_0 = 104.48^\circ$ ($E_0 = -76.201751\text{ Ha}$, $-V/T = 2.0060$, $\mu = 0.875\text{ D}$; converges in 5 BFGS steps to $R_e = 1.7878\text{ Bohr}, \theta_e = 107.81^\circ$, $E = -76.202103\text{ Ha}$, $-V/T = 2.0059$; pre-D3 `TFEXP`: 3 steps, $R_e = 1.7685\text{ Bohr}, \theta_e = 105.45^\circ$, $E = -76.336507\text{ Ha}$). The unseeded `DZP` single-point energy asserted by the test suite (`tests/test_grid_fit.py:137`) is $-76.023642\text{ Ha}$ (shifted from $-76.038907\text{ Ha}$ under `TFEXP`).
- **Known Open Item — Seeded `valence_config` $\text{H}_2\text{O}$ (`DZP`) Dipole Moment:**
  On unseeded default-orbital $\text{H}_2\text{O}$ (`DZP`), the molecular dipole moment is $1.633\text{ D}$ (`tests/test_basis_polarized.py::test_h2o_dzp_convergence_and_dipole`, within $[1.0, 4.50]\text{ D}$ vs experimental $1.855\text{ D}$). On seeded `valence_configs` $\text{H}_2\text{O}$ (`DZP`), restricting $\text{H}$ $2p$ two-center nuclear/Coulomb attraction toward Oxygen (`znucb > 1.5d0`, required to prevent $\text{O}\text{--}\text{H}$ bond-length collapse to $1.55\text{ Bohr}$) reduces the intra-atomic $\text{H}$ $1s\text{--}2p$ polarization dipole contribution, yielding $\mu = 0.876\text{ D}$. Reconciling $\text{H}$ $2p$ two-center polarization with the $\text{O}\text{--}\text{H}$ short-range repulsion in seeded `valence_config` $\text{H}_2\text{O}$ is tracked under "Open Model Items" in `ROADMAP.md` (Part II) and the Quantitative Parity Summary table.
- **Known Open Item — Homonuclear $\text{H}_2$ (`ncore = 0`) Equilibrium Bond Length ($R_e = 1.6034\text{ Bohr}$ in `DZP` vs $1.401\text{ Bohr}$ Expt):**
  Because Hydrogen has no inner core shell (`ncore = 0`) and each atom in spin-paired singlet $\text{H}_2$ ($\text{H}_1^\alpha, \text{H}_2^\beta$) carries a single occupied electron in opposite spin channels, three structural properties of the embedded-atom expansion govern the $\text{H}_2$ potential energy curve:
  1. **Zero Occupied-Channel PK & Two-Center Exchange Projection:** Both the Phillips-Kleinman pseudopotential projectors (`pkpot(:, 4:5, isp)`) and the two-center exchange / Coulomb-fit residual projector (`pkpot(:, 6, isp)`) are diagonal in spin (`src/analys.f90:530-565`, `src/bloop.f90:330-358`). For $\text{H}_1^\alpha$ (`occ_alpha = [1, 0]`) interacting with $\text{H}_2^\beta$ (`occ_alpha = [0, 0]`), the neighbor's $\alpha$-spin density is identically zero ($P_{1,\text{H}_1}^\alpha = 0$, $P_{2,\text{H}_1}^\alpha = 0$, $X_{2,\text{H}_1}^\alpha = 0$). The $\lambda_{\max}(P_1) = 0.3551$ entry in the table above resides in the *unoccupied* minority-spin ($\beta$) channel of $\text{H}_1$, so the empirical homonuclear $\text{H}\text{--}\text{H}$ PK scale $w_{\text{HH}} = 0.40$ has zero effect on the occupied orbitals or total energy of singlet $\text{H}_2$.
  2. **Single-Center Hartree-Product Energy Functional (Missing Two-Center Heitler-London Resonance $J_{\text{HL}}(R)$):** In the embedded-atom ansatz (Thesis Chapter II, p. 305; Chapter VIII, p. 936), each occupied orbital $\phi_A^\alpha$ is expanded purely in the single-center STO basis on atom $A$, and intra-atomic self-interaction cancels exactly for a one-electron shell ($J^{AA} - K^{AA} = 0$). Consequently, the total energy in `src/analys.f90` reduces to the single-center Hartree product expectation value $E_{\text{PHATPSY}}(R) = 2\langle\phi_A|-\tfrac{1}{2}\nabla^2 - r_A^{-1}|\phi_A\rangle + 2\langle\phi_A|-r_B^{-1}|\phi_A\rangle + \langle\phi_A|V_B^{\text{model}}(r_B)|\phi_A\rangle + R^{-1} = 2E_A^{(1)} + Q(R)$. In true covalent $\text{H}_2$, $\sim 85\%$ of the binding energy at $R_e = 1.401\text{ Bohr}$ comes from the two-center Heitler-London interference/exchange integral $J_{\text{HL}}(R) \approx -0.163\text{ Ha}$ (electron kinetic-energy lowering in the internuclear region), whereas the classical Sugiura electrostatic penetration integral $Q(R)$ alone has a shallow minimum near $R \approx 1.97\text{ Bohr}$ ($E = -1.033\text{ Ha}$ in `SZ`/`DZ`, $D_e \approx 0.033\text{ Ha}$). Adding the $2p_z(\zeta=1.25)$ polarization shell in `DZP` permits one-center dipolar distortion toward the neighbor ($\phi_A = 0.990|1s_A\rangle + 0.138|2p_{z,A}\rangle$), recovering $\sim 0.068\text{ Ha}$ of electrostatic stabilization and contracting $R_e$ from $1.97\text{ Bohr} \to 1.6034\text{ Bohr}$ ($E = -1.072591\text{ Ha}$), but a single-center $l \le 1$ expansion on $A$ cannot form the nuclear cusp at $B$ or capture the two-center interference term $J_{\text{HL}}(R)$.
  3. **Single-Zeta $1s(\zeta=1.0)$ Fallback in Hydrogen `"DZ"` / `"DZP"` (Missing Radial Contraction):** Because the Clementi-Roetti (1974) double-zeta tables begin at Helium ($Z = 2$), `get_element_basis("H", "DZ")` (`phatpsy/basis.py:581`) falls back to `get_thakkar_basis("H")`, which contains only a single $1s$ STO with $\zeta = 1.0$. Thus `"SZ"` and `"DZ"` are identical for Hydrogen (`msto = 1`), and `"DZP"` is $1s(\zeta=1.0) + 2p(\zeta=1.25)$ (`SZP`) with no split radial $1s, 1s'$ freedom. Without a tight $1s'$ component, Hydrogen's $1s$ shell cannot radially contract toward the Wang (1928) optimal exponent $\zeta \approx 1.17$ at $R_e = 1.401\text{ Bohr}$: the kinetic energy remains frozen near $T \approx 1.008\text{--}1.011\text{ Ha}$ across $R \in [1.40, 1.60]\text{ Bohr}$, yielding $-V/T = 2.0640$ at $R_e = 1.6034\text{ Bohr}$. Switching to the split-valence `ADF-TZP` basis ($1s$ exponents $0.69, 0.92, 1.58$ plus $2p(\zeta=1.25)$) restores radial contraction ($T = 1.103\text{ Ha}$ at $R=1.401\text{ Bohr}$, $-V/T = 2.0036$ at minimum, $R_e = 1.576\text{ Bohr}$). Tracked under "Open Model Items" in `ROADMAP.md`.

---

## 10. Scope Boundary: Relegation to Non-Bonded Spectator Environments (Phase 17)

Exact determinant energy diagnostics (`phatpsy/vb_correction.py::interatomic_decomposition`, tracked in `ROADMAP.md` under *Open Model Items*) demonstrate that the legacy single-center spherical model potential $V_B^{\text{model}}(r_B)$ combined with the regularized two-center Phillips-Kleinman projector is **non-variational** at covalent bond lengths:

- Evaluating the exact multi-center energy $E_{\text{exact}}[\Psi_{\text{PHATPSY}}]$ of PHATPSY's converged localized determinant reveals systematic over-binding of $-0.68\text{ eV}$ ($\text{H}_2$ `DZP`), $-1.1\text{ eV}$ ($\text{LiH}$), $-14\text{ eV}$ ($\text{HF}$), $-38\text{ eV}$ ($\text{CO}$), $-44\text{ eV}$ ($\text{N}_2$ `DZ`), and $-75\text{ eV}$ ($\text{N}_2$ `DZP`, where total energies drop below the Hartree-Fock limit), vanishing in the $R \to \infty$ dissociation limit (`ROADMAP.md`, Stage 3 finding).
- Option A (adding a perturbative two-center correction atop the model potential) was rejected due to double-counting, and Option C (recalibrating screening exponents) was rejected under the anti-circularity principle.

Consequently, **Phase 17** (`ROADMAP.md`, `Phase 17`) establishes a strict architectural boundary for the fitted spherical model potential and `pk_scale` regularization:

1. **Bonded Active Region (`control.method: localized_vb` / `masked_vb`, `AtomConfig.active=True`):** Uses exact two- and multi-center STO integrals (`phatpsy/two_center_integrals.py`, `phatpsy/multicenter_integrals.py`), variational `LocalizedVBModel` / `MaskedVB` optimization (`phatpsy/localized_vb.py`), and parameter-free (`pk_scale = 1.0`) joint-metric $(S_{\mathcal{B}\mathcal{B}})^{-1}$ Huzinaga/PK embedding (`phatpsy/embedding.py`).
2. **Non-Bonded Spectator Environment & Heritage Engine Only:** The fitted single-center model potential and regularized PK pseudopotential are relegated strictly to far-field / non-bonded fixed-state spectator atoms (`control.environment_embedding: model_potential`, `AtomConfig.active=False`) and the heritage single-center SCF engine (`control.method: phatpsy_scf`).

---

## 11. Causal Diagnosis of Unseeded $\text{N}_2$ Residual Oscillation (SCF Convergence Plan Stage 1)

Stage 1 of the [SCF Convergence Robustness Plan](../development/scf-convergence-plan.md) tested the hypothesis that residual SCF oscillation on unseeded (`QNWVEC=F`) antiparallel $\text{N}_2$ ($R = 2.0744\text{ Bohr}$, `DZ` and `DZP`, `use_grid_fit=True`, `ScfExtensionPolicy(enabled=False)`, `max_cycles=1000`) was driven by feedback through the energy-weighted Phillips-Kleinman projector (`pkpot(:,5)` $\to$ `pkpot(:,2)`). Five controlled ablations were executed via `tools/diagnose_scf_diatomics.py --ablation-n2` and committed in `data/diagnostics/n2_oscillation_ablation.json` (63 rows, all preserving $\mu = 0.000\text{ D}$; for sweeps A3/B/C, `1e-8` was run only when `1e-6` converged):

| Mechanism / Ablation | `DZ` (`1e-6` / `1e-8`) | `DZ` $-V/T$ | `DZP` (`1e-6` / `1e-8`) | `DZP` $-V/T$ | Verdict |
| :--- | :--- | :---: | :--- | :---: | :--- |
| Baseline unseeded (`CDAMP=0.5`, `VDAMP=0.5`) | `False` / `False` (`spread20 = 1.59e-3 Ha`) | `1.9476` | `True (970)` / `False` (`2.11e-5 Ha`) | `1.9368` | Fails `1e-8` and virial bound |
| Seeded reference (`hybridization="sp"`, `QNWVEC=T`) | `True (73)` / `True (91)` (`E = -109.3873 Ha`) | `1.9775` | `True (51)` / `True (71)` (`E = -109.5277 Ha`) | `1.9688` | Honest convergence + virial compliant |
| **A1:** `w_pk5 = occ * eval` | `False` / `False` (`1.57e-3 Ha`) | `1.9480` | `False` / `False` (`2.06e-3 Ha`) | `1.9339` | **Falsified** (worsens `DZP` 100×) |
| **A2:** Freeze `pkpot(:,2)` after cycle 20 | `False` / `False` (`1.06e-3 Ha`) | `1.9512` | `False` / `False` (`3.88e-3 Ha`) | `1.9418` | **Falsified** (oscillation persists without `P2` updates) |
| **A3:** Independent `VDAMP_PK2`, uniform `VDAMP`, `AdaptiveDamping` | Only `uniform_0.9` `True (892)` at `1e-6`, `False` at `1e-8`; others `False` at `1e-6` (`1e-8` not run) | `1.9439`–`1.9476` | `pk2_0.5`/`0.95`, `uniform_0.5`, `adaptive` `True` at `1e-6` / `False` at `1e-8`; others `False` at `1e-6` (`1e-8` not run) | `1.9366`–`1.9385` | **Falsified** (no `1e-8` convergence) |
| **B:** Pseudometric cap $\delta_{\text{reg}} \in \{10^{-3}, 0.10, 0.25, 0.42\}$ | All 4 `False` at `1e-6` (`1e-8` not run; rows `B_reg_delta_*`) | `1.9474`–`1.9476` | $\delta=10^{-3}, 0.10, 0.42$: `True (970, 970, 904)` at `1e-6` / `False` at `1e-8`; $\delta=0.25$: `False` at `1e-6` (`1e-8` not run) | `1.9368`–`1.9517` | **Falsified** (0/4 on `DZ` at `1e-6`; 0/3 run on `DZP` at `1e-8`) |
| **C:** BLOOP occupation damping `CDAMP = 1.0` | **`True (314)` / `True (448)`** (`E = -109.8518 Ha`) | **`1.9605`** | **`True (666)` / `True (973)`** (`E = -109.3208 Ha`) | **`1.9547`** | **Causal driver isolated** (honest `1e-6` + `1e-8` + virial compliant; 4×–14× slower than `sp`) |
| **D:** Partitioned back-projection orthonormalization | `True (678)` / `False` (`3.44e-4 Ha`) | `1.9537` | `False` / `False` (`2.17e-1 Ha`) | `1.9518` | **Falsified** (destabilizes `DZP`) |

!!! note "Causal Attribution & Scope of Ablation E (cycles 100–300)"
    The late-cycle mode spectrum (`late_cycle_spectrum_100_300` in `data/diagnostics/n2_oscillation_ablation.json`) was measured on the two `baseline_unseeded` (`1e-6`) rows (`DZ` and `DZP`). Both exhibit a single slow, weakly damped collective mode (`emp_mu = 0.9933` on `DZ`, `0.9704` on `DZP`; window energy spread `3.54e-2 Ha` on `DZ`, `2.36e-1 Ha` on `DZP`, FFT peak at the 201-cycle window length) in which the EWMO-to-atomic occupation update (`src/scf.f90:430-437`, `||Δocc||_2` RMS `6.78e-4` on `DZ`, `2.20e-3` on `DZP`, correlation `0.72` / `0.91` with `|ΔE|`) drives downstream `||ΔP1||_F`, `||ΔP2||_F`, and `||Δvcoef||_2` in lockstep. Comparing the convergence rows across ablations (inference from convergence outcomes rather than measured spectra on A2/C), freezing `pkpot(:,2)` alone (A2) fails to remove the oscillation whereas setting `CDAMP = 1.0` (C) decouples atomic `occ` from `mol_ws%popul` and restores honest `1e-6`/`1e-8` convergence.

    **Why `C_cdamp_1` alone shifted energy relative to `ref_seeded_sp` (`DZ` `-109.8518` vs `-109.3873 Ha`; `DZP` `-109.3208` vs `-109.5277 Ha`):** Both land in the **exact same atomic occupation pattern** (`1s, 2s, 2p_z, 2p_x, 2p_y` occupied in $\alpha$, `1s, 2s` in $\beta$, all `3d` virtuals `0.000` on `DZP`). The energy difference and `DZ`/`DZP` sign flip arise purely from the operator differences gated by `QNWVEC`: `C_cdamp_1` (`QNWVEC=F`) still included unoccupied virtual orbitals in `w_pk5 = eval` (deepening `DZ` PK over-binding while adding repulsive positive-eigenvalue `3d` contamination on `DZP`), left $\delta_{\text{reg}} = 10^{-3}$ uncapped, and used unpartitioned `run_lowdin` back-projection.

---

## 12. Stage 2 Targeted $\text{N}_2$ Fix & Antiparallel $\text{CO}$ Attractor Survey

### 12.1 Targeted Homonuclear Open-Shell Heavy-Atom Fix (`qhom_open`)

By inversion symmetry, net interatomic charge transfer in a split-valence or polarized homonuclear open-shell heavy-atom molecule (`NELEM == 1 .and. NATOM > 1 .and. QOPEN .and. QGRDFT .and. .not. QGFERM .and. MSTO > NORB .and. Z > 1.5`, e.g. unseeded antiparallel $\text{N}_2$ `DZ`/`DZP`) is identically zero; blending molecular EWMO gross populations (`mol_ws%popul`) back into atomic `occ` via `CDAMP < 1.0` (`src/scf.f90:430-437`) only injects fractional valence/virtual occupation noise. Extending the existing homonuclear symmetry exemption (`H2` at `src/scf.f90:417, 430`) via `qhom_open` in `src/scf.f90`, `src/atomic.f90`, and `src/bloop.f90` applies the same occupied-weighted PK projector (`w_pk5 = occ * eval`), $\delta_{\text{reg}} = 0.42$ pseudometric cap, partitioned `orthonormalize_projected_orbitals`, active core+valence `nact_sto` polarization separation, and fixed integer atomic occupations already used on seeded (`QNWVEC=T`) decks (leaving heteronuclear molecules `HF`, `LiH`, `H2O`, `CO`, minimal-basis `SZ`, global-Fermi `QGFERM=T` decks, `H2`, isolated atoms, and localized VB untouched):

- **Unseeded $\text{N}_2$ `DZ` ($R = 2.0744\text{ Bohr}$):** Honest convergence in **65 cycles (`1e-6`) / 84 cycles (`1e-8`)** (down from 314 / 448 under `C_cdamp_1` alone), $E = -109.387334\text{ Ha}$ (matching `ref_seeded_sp` to `1e-6 Ha`), $-V/T = 1.9775$, $\mu = 0.000\text{ D}$, CPHF relaxed gradient parity **`3.78e-8 Ha/Bohr`**.
- **Unseeded $\text{N}_2$ `DZP` ($R = 2.0744\text{ Bohr}$):** Honest convergence in **47 cycles (`1e-6`) / 68 cycles (`1e-8`)** (down from 666 / 973 under `C_cdamp_1` alone), $E = -109.527715\text{ Ha}$ (matching `ref_seeded_sp` to `1e-6 Ha`), $-V/T = 1.9688$, $\mu = 0.000\text{ D}$, CPHF relaxed gradient parity **`1.22e-8 Ha/Bohr`** (at $R = 2.15\text{ Bohr}$).

### 12.2 Systematic Antiparallel $\text{CO}$ Attractor Survey (Evidence for Decisions 1 & 3)

A 60-case sweep (`tools/diagnose_scf_diatomics.py --co-survey`, committed in `data/diagnostics/co_attractor_survey.json`) mapped antiparallel $\text{CO}$ ($R = 2.132\text{ Bohr}$, `DZ` and `DZP`, `unseeded` and `hybridization="sp"`, `VDAMP` $\in \{0.5, 0.7, 0.85, 0.92\}$ plus `AdaptiveDamping`, and occupation modes `auto`, `smear_1e-3`, `pure_maxovl` at `max_cycles=300`, `convergence=1e-6`):

- **Unseeded antiparallel $\text{CO}$ (`DZ` & `DZP`):** **0 / 30** runs converged across all damping and smearing modes (`max_cycles=300`), directly supporting **Decision 1 Option 1C** (seeded `hybridization="sp"` / `valence_config` as the canonical legacy-SCF path for heteronuclear multiple bonds).
- **Seeded `hybridization="sp"` antiparallel $\text{CO}$ (`DZ` & `DZP`):**
  - `auto` and `pure_maxovl` are identical on `QNWVEC=T` and converge uniquely across `VDAMP = 0.5, 0.7, 0.85`, and `AdaptiveDamping`: `DZ` $E = -112.703665\text{ Ha}$ (`72` cyc at `VDAMP=0.5`, $-V/T = 1.9874$, $\mu = 3.593\text{ D}$ `C-O+`, `frac = 0.50` dative-$\pi$, CPHF `5.16e-8 Ha/Bohr`); `DZP` $E = -112.576316\text{ Ha}$ (`60` cyc, $-V/T = 1.9775$, $\mu = 0.318\text{ D}$ `C+O-`, `frac = 0.50`, CPHF `1.42e-9 Ha/Bohr`).
  - `smear_1e-3` collapses dative-$\pi$ sharing onto integer occupations (`frac ~ 1e-13`), shifting energy by `-0.135 Ha` on `DZ` ($E = -112.838605\text{ Ha}$, $E_{\text{det}} = -111.676515\text{ Ha}$, gap `-1.162 Ha`, $\mu = 2.479\text{ D}$ `C-O+`, CPHF `1.42e-7 Ha/Bohr`) and `-0.168 Ha` on `DZP` ($E = -112.744118\text{ Ha}$, $E_{\text{det}} = -111.058156\text{ Ha}$, gap `-1.686 Ha`, $\mu = 1.589\text{ D}$ `C+O-`, CPHF `2.59e-10 Ha/Bohr`), providing direct evidence against **Decision 3 Option 3C**.
- **Author Rulings (2026-11-30):** Approved **Decision 1 Option 1C** (seeded `hybridization="sp"` / `valence_config` is the canonical legacy-SCF path for heteronuclear multiple bonds) and **Decision 3 Option 3A** (ratify automatic early-cycle annealing + explicit `MAXOVL` opt-out). **Decision 1 Option 1B** (lowest exact $E_{\text{det}}$ selection rule) remains **open** for fractional-occupation states because `data/diagnostics/co_attractor_survey.json` confirms $E_{\text{det}}$ is undefined on the fractional dative-$\pi$ state (`ValueError: fractional occupation 0.5 on atom 2 spin 0` on every `auto`/`pure_maxovl` row). **Decision 2** (default exponent set) remains open for Stages 4–5.

---

## 13. Stage 3 Audit & Explicit Deferral of the Unseeded Heteronuclear Hydrogen `stevec = 0` Defect

Stage 3 of the [SCF Convergence Robustness Plan](../development/scf-convergence-plan.md) audited the unseeded heteronuclear Hydrogen wipeout in `src/scf.f90` (re-derived line numbers at `master 518bcc7`):

- **Wipeout:** `src/scf.f90:680-682` (`else if (NELEM > 1) then stevec(:, 1:NORB, isp) = 0.0d0`), paired with the `TRISQ` exemption at `src/scf.f90:465-472`.
- **Related CPHF & test sites:** `phatpsy/cphf.py:77-198` (`_compute_grid_fit_dvcoef`), `phatpsy/cphf.py:534-539` (`atom_uses_grid_fit`), `tests/test_grid_fit.py:84-87` (one-electron convexity exemption) and `:133` (unseeded `H2O DZP` energy assertion), and `tests/test_basis_polarized.py:136-180` (`test_h2o_dzp_convergence_and_dipole`).
- **True Scope:** Affects **all** unseeded (`QNWVEC=F`) heteronuclear hydrides (`NELEM > 1`, all bases `SZ`, `DZ`, `DZP`, `ADF-DZ`) in the legacy `phatpsy_scf` engine. **Unaffected:** seeded decks (`QNWVEC=T`), homonuclear $\text{H}_2$ (`NELEM == 1`), and `control.method: localized_vb`.

### 13.1 Numerical-Deviation Report (OLD with Wipeout vs. NEW Wipeout Removed)

Removing `src/scf.f90:680-682` restored convex H screening weights (`convex=True`) on all 11 tested unseeded hydrides, but **simultaneously triggered all four Stage 3 deferral stop conditions** (pinned `THREADS=1`):

| System | OLD Conv (Cyc) | NEW Conv (Cyc) | OLD $E$ (Ha) | NEW $E$ (Ha) | OLD $-V/T$ | NEW $-V/T$ | OLD $\mu$ (D) | NEW $\mu$ (D) | OLD CPHF (Ha/Bohr) | NEW CPHF (Ha/Bohr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HF` `SZ` | `True` (25) | `True` (312) | `-99.574422` | `-100.291254` | `2.0064` | `2.0301` | `3.784` | `3.598` | `5.41e-8` | `2.02e-1` |
| `HF` `DZ` | `True` (25) | `True` (172) | `-99.881064` | `-100.432547` | `1.9998` | `2.0171` | `3.563` | `3.119` | `9.52e-9` | `4.73e-2` |
| `HF` `DZP` | `True` (25) | **`False`** (255) | `-100.227303` | **`-101.939138`** | `2.0040` | `2.0346` | `2.112` | `1.555` | `6.52e-1` | `9.98e-1` |
| `LiH` `SZ` | `True` (22) | `True` (82) | `-7.583944` | `-7.813762` | `2.0206` | `1.9852` | `5.099` | **`1.303`** | `1.05e-8` | `9.71e-3` |
| `LiH` `DZ` | `True` (21) | `True` (51) | `-7.602073` | `-7.830610` | `2.0138` | `1.9865` | `5.215` | **`1.241`** | `8.91e-8` | `9.66e-3` |
| `H2O` `SZ` (ap) | `True` (26) | **`False`** (200) | `-75.724047` | `-76.939967` | `2.0170` | **`2.0560`** | `3.257` | `4.297` | `1.29e-10` | `1.63e-1` |
| `H2O` `DZ` (ap) | `True` (25) | **`False`** (200) | `-75.677207` | `-76.732453` | `1.9987` | `2.0432` | `3.034` | `3.821` | `4.76e-8` | `1.66e-1` |
| `H2O` `DZP` (ap) | `True` (25) | **`False`** (200) | `-76.038912` | **`-77.219664`** | `2.0038` | `2.0470` | `1.656` | **`0.799`** | `1.95e-1` | `6.17e-1` |
| `H2O` `ADF-DZ` (ap) | `True` (24) | **`False`** (200) | `-75.583750` | `-76.592368` | `1.9937` | `2.0363` | `3.154` | `3.086` | `1.86e-1` | `1.46e-1` |
| `H2O` `DZ` (fm) | `True` (25) | **`False`** (200) | `-75.742644` | `-77.140792` | `1.9996` | `2.0385` | `3.014` | `2.744` | `3.35e-8` | `2.92e-2` |
| `H2O` `DZP` (fm) | `True` (25) | **`False`** (302) | `-76.054049` | **`-77.278332`** | `2.0041` | `2.0473` | `1.633` | **`0.873`** | `1.93e-1` | `1.75e-1` |

Additionally, `pytest tests/test_cphf.py` regressed from all passing to **`3 failed, 4 passed`** (`test_cphf_hf_relaxed_gradient`, `test_cphf_lih_relaxed_gradient`, and `test_cphf_h2o_c2v_relaxed_gradient` all failed with `converged=False`).

### 13.2 Explicit Deferral Decision

Per the Stage 3 Stop Condition (`docs/development/scf-convergence-plan.md`), fixing unseeded heteronuclear H is **explicitly deferred** rather than introducing new empirical H–X workarounds into the heritage single-center engine:

- `src/scf.f90:680-682` is retained functionally untouched with a clarifying scope comment.
- `tests/test_grid_fit.py:84-87` retains its one-electron convexity exemption with a clarifying scope comment.
- Legacy CPHF parity (`tests/test_cphf.py`), hydride convergence (`tests/test_grid_fit.py`, `tests/test_basis_polarized.py`), and Stage 2 $\text{N}_2$ convergence (`tests/test_scf_convergence.py`) remain completely unperturbed.
- Users requiring variational, non-zeroed Hydrogen orbitals in heteronuclear hydrides should use seeded decks (`QNWVEC=T`, e.g., `seed_hybrids=True`) or the primary `control.method: localized_vb` engine (`ROADMAP.md`).

---

## 14. Exact-Integral Non-Bonded Environment Model & Demotion Boundary Contract

To quantify and extend the accurate range of non-bonded spectator environments without empirical fitting (`ROADMAP.md`, *Environment (non-bonded) model potential and PK terms derived from the exact two-center integrals*; `docs/development/env-model-exact-integrals-plan.md`), PHATPSY 2.0 replaces all heuristic spectator shortcuts in `phatpsy/embedding.py` and `phatpsy/vb_driver.py` with exact analytical one-/two-center constructions while leaving legacy `phatpsy_scf` Fortran formulas (`src/scf.f90`, `src/bloop.f90`, `src/analys.f90`) untouched:

1. **Channel-Resolved Model-vs-Exact Diagnostics (`phatpsy/env_diagnostics.py`, `tools/diagnose_env_terms_vs_exact.py`, `data/diagnostics/env_terms_vs_exact.json`):**
   Evaluated on identical frozen isolated-atom spin-orbitals across the strict Calibration Set ($\text{He}_2, \text{Ne}_2, \text{LiH}, \text{HF}, \text{N}_2, \text{CO}$ in `DZ`/`DZP`, $R \in [1.8, 12.0]\text{ Bohr}$, 132 points; max channel sum-rule residual $1.14 \times 10^{-13}\text{ Ha}$, max exact Rayleigh-Ritz back-projection residual $1.71 \times 10^{-13}\text{ Ha}$):
   - Legacy `TFEXP` screening (`err_tfexp_vs_L0`) remains above $1.0\text{ mHa}$ out to $7.70\text{--}11.48\text{ Bohr}$ ($9.39\text{ to }>12.0\text{ Bohr}$ at $0.2\text{ mHa}$).
   - Omitted $L \ge 1$ multipolar Coulomb vanishes for spherical atoms ($\le 1.8\text{ Bohr}$) but persists to $6.82\text{--}>12.0\text{ Bohr}$ for anisotropic open-shell atoms ($\text{H--F}$, $\text{C--O}$).
   - Legacy overlap-projected exchange (`xpot2`) crosses $1.0\text{ mHa}$ at $3.04\text{--}6.42\text{ Bohr}$, and legacy `_apply_model_potential_spectators` (`0.50 * P_reg`, `0.90` clamp, zero exchange) crosses $1.0\text{ mHa}$ at $3.15\text{--}8.47\text{ Bohr}$.

2. **Exact Closed-Form Two-Center Analytical Kernels (`phatpsy/exact_2c_potentials.py`, `tests/test_exact_2c_potentials.py`):**
   - `analytical_two_center_overlap`: exact 3D STO overlaps $\mathbf{S}_{AB}$ via Fortran `compute_gensab` + `compute_rotsab` ($< 10^{-12}$ parity vs `ProlateGrid` on off-axis $s/p/d$ shells).
   - `exact_l0_poisson_expansion` & `analytical_l0_electrostatic_matrix`: maps the exact one-center $L = 0$ Poisson potential $-Z_E/r_E + V_{\text{Coul}, L=0}^E(r_E)$ into a finite analytical Slater-Yukawa sum evaluated directly via Fortran `compute_genvab` (`lv = 0..N-1`, zero quadrature, zero fitting, $< 10^{-12}$ parity vs `ProlateGrid`), with live `ROOTPI` calibration (`_live_rootpi_scale`) ensuring order-independent 64-bit accuracy.

3. **General 3D ERI-Free Joint-PK & Quadrature-Free `model_potential` (`phatpsy/embedding.py`, `phatpsy/vb_driver.py`):**
   - `embed_polyatomic_in_environment` (`environment_embedding="exact_joint_pk"`): generalizes 3D ERI-free Level E3 embedding to arbitrary $N_{\mathcal{A}} \ge 1$ geometries with exact all-multipole `one_center_coulomb_potential`, true joint $(\mathbf{S}_{\mathcal{B}\mathcal{B}}^{\text{orb}})^{-1}$ across all overlapping environment pairs $(E_i, E_j)$ at unit scaling (`pk_scale = 1.0`), unified `occ_weights` ($w_k \in [0, 1]$, $2 w_k$ electrons/orbital), and charge-conserving active ERI renormalization (`_renormalize_active_eri`). Matches Level E2 (`unprojected_eri`) to $0.0000\text{ mHa}$ ($\text{LiH}$), $0.0050\text{ mHa}$ ($\text{N}_2$), and $0.0841\text{ mHa}$ (3D $\text{H}_2\text{O} + \text{He}$, `tests/test_polyatomic_embedding.py`).
   - `embed_model_potential_spectators` (`environment_embedding="model_potential"`): permanently retires `_apply_model_potential_spectators`, the `0.90` clamp, and the `0.50 Ha` hardcoded PK literal (pinned by AST audit in `tests/test_stage3_model_potential.py`). Combines zero-quadrature `compute_gensab` / `compute_genvab` electrostatics + $L = 1, 2$ multipole asymptotics, exact joint $(\mathbf{S}_{\mathcal{B}\mathcal{B}}^{\text{orb}})^{-1}$ back-projection, and **zero-parameter symmetric Mulliken 2c-RI short-range exchange**:
     $$\mathbf{K}_{AA}^{(E,\text{2c-RI})} = \frac{1}{4}\mathbf{M}_{AE}\mathbf{K}_{EE}\mathbf{M}_{AE}^T + \frac{1}{4}\mathbf{K}_{AA}(\mathbf{M}_{EA}^T \mathbf{D}_{\text{half},E}\mathbf{M}_{EA}) + \frac{1}{2 R_{AE}}\mathbf{S}_{AE}\mathbf{D}_{\text{half},E}\mathbf{S}_{EA}$$
     matching `exact_joint_pk` within $0.22\text{--}0.81\text{ mHa}$ across the non-bonded Calibration Set.
   - **Opt-In $Z = 1\dots 36$ Internal Screening Exponents (`phatpsy/screening_fit.py`, `tools/fit_internal_screening_exponents.py`, `data/diagnostics/internal_screening_exponents.json`):** Compact $K = 5$ ($Z \le 18$) and $K = 6$ ($Z = 19\dots 36$, including $\text{Ni}$) screening exponent sets fitted strictly to exact two-center $L = 0$ STO integrals under simplex NNLS constraints (zero experimental constants; max error $\ge 3\text{ Bohr} = 2.25\text{ mHa}$ across all 36 elements, $\text{Ni} = 0.767\text{ mHa}$). Exposed strictly opt-in via `get_internal_screening_exponents` (`potential_exponent_scale = 1.0`).

4. **Held-Out Validation & Demotion Boundary Contract (`tools/validate_env_boundary_curves.py`, `data/diagnostics/env_boundary_validation.json`, `tests/test_env_boundary_validation.py`):**
   Evaluated on the locked 7-system Held-Out Validation Set with operative gate $|\Delta E_{\text{env}}(R)| \le 1.0\text{ mHa}$ on interaction energies $\Delta E_{\text{int}}(R) = E(R) - E(R_{\max})$:

| Held-Out System | Family | Basis | Ref | $R_{\text{demote}}(1.0\text{ mHa})$ MP vs E3 (Bohr) | $R_{\text{demote}}(0.2\text{ mHa})$ MP vs E3 (Bohr) | $\min \lambda_{\min}(\tilde{\mathbf{S}}_{\text{eff}})$ |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| $\text{H}_2 \cdots \text{He}$ | Rare-gas | `DZ` | E1 | `5.33` | `6.33` | `0.2471` |
| $\text{H}_2 \cdots \text{Ne}$ | Rare-gas | `DZ` | E1 | `5.38` | `6.29` | `0.2401` |
| $\text{Ar} \cdots \text{HF}$ | Rare-gas | `SZ` | E1 | `7.45` | `8.23` | `0.3250` |
| $(\text{H}_2\text{O})_2$ | H-bond | `SZ` | E1 / 2-mon | `8.67` | `8.73` | `0.2956` |
| $(\text{HF})_2$ | H-bond | `SZ` | E1 / 2-mon | `8.63` | `8.70` | `0.3698` |
| $\text{CO}/\text{Ni}(100)$ | Adsorbate–surface | `SZ` | E3 | `7.52` (Ni preset: `7.65`) | `7.57` (`7.69`) | `0.1880` |
| $\text{NO}/\text{Ni}_4\text{Ni}_9(100)$ | Adsorbate–surface | `SZ` | E3 | `7.56` (Ni preset: `7.66`) | `7.60` (`7.70`) | `0.2484` |

!!! note "Nickel Transfer Verification & Differentiability Contract"
    Nickel was strictly excluded from the Calibration Set and appeared **only** in the Held-Out Set; the Stage 3.2 $\text{Ni}$ screening preset (`Z = 28, K = 6`, fitted solely to isolated $\text{Ni}$ atomic STO integrals) reproduces exact $L = 0$ demotion radii within $+0.10\text{--}0.13\text{ Bohr}$ on both $\text{CO}/\text{Ni}(100)$ and $\text{NO}/\text{Ni}_4\text{Ni}_9(100)$ with strictly positive pseudometric eigenvalues everywhere. Every operator in `phatpsy/exact_2c_potentials.py` and `embed_model_potential_spectators` remains closed-form in nuclear coordinates via `compute_gensab` / `compute_genvab`, preserving direct differentiability for the follow-on analytical spectator-gradient commission (`docs/development/env-model-exact-integrals-plan.md` §6).

    **Virial ratio check (`tools/measure_env_virial_ni.py`, `data/diagnostics/env_virial_ni_systems.json`):** Using the full-embedded virial ratio $-V_{\text{total}}/T_{\text{total}}$ (combining active and frozen-spectator kinetic energies, since `vb_driver.py` reports active-only $T_{\text{active}}$), $\text{CO}/\text{Ni}(100)$ at its bracketed minimum $z_{\text{eq}} = 3.80\text{ Bohr}$ gives $-V/T = 1.9943$ (`model_potential`, active-subsystem $2.0048$) and $1.9937$ (`exact_joint_pk`, active-subsystem $1.9711$); $\text{NO}/\text{Ni}_4\text{Ni}_9(100)$ does not bracket a minimum by $z = 2.50\text{ Bohr}$ in the Stage 4 outer-ring spectator cluster and at the inward scan edge $z = 2.50\text{ Bohr}$ gives $-V/T = 1.9939$ (`model_potential`, active-subsystem $1.9730$) and $1.9928$ (`exact_joint_pk`, active-subsystem $1.8611$). Both `model_potential` ratios satisfy $|-V/T - 2.0| \le 0.05$ (`tests/test_env_virial_ni.py`).

    **Total-energy decomposition (`phatpsy/energy_decomposition.py`, `tools/decompose_total_energy.py`):** On-demand term-by-term decomposition ($E_{1e}$, $E_J$, $E_K$, $E_\mathrm{core}(B)$, and geometry-exact $V_{nn}(A\text{--}A / A\text{--}B / B\text{--}B)$ summing to $E_\mathrm{tot}$ within $< 10^{-10}\text{ Ha}$, with dual TeX/ASCII rendering and Stage 4/5 cross-method offset analysis) is committed for both Held-Out Ni systems in `data/diagnostics/co_ni100_energy_decomposition.json` (`.md`) and `data/diagnostics/no_ni100_energy_decomposition.json` (`.md`), verified by `tests/test_energy_decomposition.py`.






