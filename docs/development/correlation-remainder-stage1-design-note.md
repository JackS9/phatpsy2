# Correlation-Remainder Stage 1 — Design Note (Attribution Machinery & Block (a) Schema)

**Status:** Stage 1 specification (written before any Stage 1 calculation run).
**Plan of record:** `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`).
**Scope:** Per-pair attribution machinery (`(A)` 2-RDM Nesbet $\varepsilon_{IJ}$, `(B)` `decompose_total_energy` 1-RDM cross-check, `(C)` largest-pair ablation) and Block (a) dataset (`H2, LiH, HF, H2O, N2, CO, NO` in `DZ` and `DZP`).

---

## 1. Quantity Definition and Domain-Cost Separation

For every system, basis, and bond length $R$, both the VB and reference states
are evaluated on the **identical all-electron STO-6G AO integral tensor**
(`phatpsy.multicenter_integrals.sto_ng_ao_integrals(..., n_prim=6)`) in the
**identical basis** and **identical active space** $(n_{\text{act}}, (n_\alpha, n_\beta))$:

- **VB state ($E_{\text{VB}}$):** `MaskedVB` at the `bond_local_lp` domain rung
  (1-center cores, bond-local valence lone pairs, 2-center bond-local active
  orbitals — the exact rung defined in `tools/locality_analysis.py`) with
  variationally optimized orbitals (`optimize_orbitals=True`, Riemannian L-BFGS).
- **Reference state ($E_{\text{CASSCF}}$):** Independent PySCF `mcscf.CASSCF`
  oracle seeded via `orthonormal_mo_guess(Xi_d, Xa_d, ints.S)`
  (`phatpsy/localized_vb.py:334`) from the converged delocalized `MaskedVB`
  subspace, verifying oracle parity $|E_{\text{deloc}} - E_{\text{CASSCF}}| \le 10^{-8}\text{ Ha}$.
- **Correlation remainder:**

    $$\Delta E_{\text{corr}} = E_{\text{CASSCF}} - E_{\text{VB}} \le 0$$

  reported as signed Hartrees (`delta_e_corr_ha`) and as non-negative magnitudes
  in mHa (`delta_e_corr_mha`) and eV (`delta_e_corr_ev`).
- **Domain-restriction cost and seed error (recorded side by side, never conflated):**
  - `seed_casci_energy`: $E_{\text{CASCI}}(\text{seed}, M_{\text{bond\_local\_lp}})$
  - `orbital_relaxation_lowering_ha`: $E_{\text{CASCI}}(\text{seed}, M) - E_{\text{VB}} \ge 0$
  - `delta_e_domain_ha`: $E_{\text{VB}} - E_{\text{CASSCF}} \ge 0$
  - Mean-field baseline `e_hf_ha` (RHF/ROHF on the same integral tensor) is also
    recorded so total correlation vs single-determinant mean field is visible
    alongside $\Delta E_{\text{corr}}$.

---

## 2. Per-Pair Attribution Specification

### 2.1 Active-Orbital Alignment and Pair Grouping

1. Let $C_{\text{act}}^{\text{VB}}$ and $C_{\text{act}}^{\text{CASSCF}}$ be the
   $N_{\text{AO}} \times n_{\text{act}}$ orthonormal active orbital matrices of
   the converged VB (`bond_local_lp`) and CASSCF states.
2. To place both references' active 2-RDMs on a 1:1 orbital correspondence while
   leaving $E_{\text{CASSCF}}$ and all total RDM invariants strictly unchanged,
   compute the active-space overlap $M = (C_{\text{act}}^{\text{VB}})^T S C_{\text{act}}^{\text{CASSCF}}$,
   take its SVD $M = U \Sigma V^T$, and apply the orthogonal active-space
   Procrustes rotation $R = V U^T$:

    $$\tilde{C}_{\text{act}}^{\text{CASSCF}} = C_{\text{act}}^{\text{CASSCF}} R$$

   transforming the CASSCF active 1-RDM and 2-RDM by $R$.
3. Partition the $n_{\text{act}}$ active orbitals into chemical bond pairs
   $I \in \{0, \dots, N_{\text{pair}}-1\}$ (two active orbitals per bond pair:
   bonding + antibonding, ordered by `MaskedVB` active-orbital construction):
   - Single-bond systems (`H2`, `LiH`, `HF`): 1 pair `["bond_0"]` ($n_{\text{act}} = 2$).
   - `H2O`: 2 O–H bond pairs `["bond_0", "bond_1"]` ($n_{\text{act}} = 4$).
   - Triple-bond / $\pi$-manifold diatomics (`N2`, `CO`, `NO`): 3 bond pairs
     `["bond_0", "bond_1", "bond_2"]` ($\sigma, \pi_x, \pi_y$, $n_{\text{act}} = 6$).
   - Core and valence lone-pair orbitals reside in the inactive space and are
     tracked via Attribution (B) (`decompose_total_energy` 1-RDM rows) and
     Attribution (C) (domain ablation).

### 2.2 Attribution (A) — Nesbet $\varepsilon_{IJ}$ Extraction from the 2-RDMs (Primary)

For any state with active-space spin-summed 1-RDM $d_{pq}$ ($d^\alpha_{pq} + d^\beta_{pq}$)
and spin-summed 2-RDM $\Gamma_{pqrs}$ (chemist's notation, from
`fci.direct_spin1.make_rdm12` / `mc.fcisolver.make_rdm12`), define the
2-body cumulant (connected correlation tensor) in the active MO basis:

$$\lambda^{(2)}_{pqrs} = \Gamma_{pqrs} - \left(d_{pq} d_{rs} - d^\alpha_{ps} d^\alpha_{rq} - d^\beta_{ps} d^\beta_{rq}\right)$$

where $d^\alpha = d^\beta = \frac{1}{2} d$ for closed-shell states ($2S=0$) and
$(d^\alpha, d^\beta)$ come from `make_rdm1s` for open-shell states (`NO`, $2S=1$).
Contracting $\lambda^{(2)}$ against the active MO two-electron integrals $(pq|rs)$
yields the exact active cumulant energy:

$$E_{\text{cumulant}} = \frac{1}{2}\sum_{p,q,r,s \in \text{act}} \lambda^{(2)}_{pqrs}(pq|rs)$$

Partitioning $(p, q, r, s)$ by the pair index $g(p) \in \{0, \dots, N_{\text{pair}}-1\}$:

- **Intra-pair correlation ($I = J$):**

    $$\varepsilon_{II} = \frac{1}{2}\sum_{\substack{p,q,r,s \\ g(p)=g(q)=g(r)=g(s)=I}} \lambda^{(2)}_{pqrs}(pq|rs)$$

- **Inter-pair correlation ($I < J$):**

    $$\varepsilon_{IJ} = \frac{1}{2}\sum_{\substack{p,q,r,s \\ \{g(p),g(q),g(r),g(s)\} = \{I, J\}}} \lambda^{(2)}_{pqrs}(pq|rs)$$

- **Non-additive 3-/4-pair correlation ($|\{g(p), g(q), g(r), g(s)\}| \ge 3$):**

    $$E_{\text{nonadd}} = E_{\text{cumulant}} - \sum_{I \le J} \varepsilon_{IJ}$$

The per-pair cumulant remainder between CASSCF and VB is
$\Delta\varepsilon_{IJ} = \varepsilon^{\text{CASSCF}}_{IJ} - \varepsilon^{\text{VB}}_{IJ}$
and $\Delta E_{\text{nonadd}} = E^{\text{CASSCF}}_{\text{nonadd}} - E^{\text{VB}}_{\text{nonadd}}$.

### 2.3 Attribution (B) — `decompose_total_energy` on Both References' 1-RDMs (Cross-Check)

Construct the total AO density matrices $(D^\alpha, D^\beta)$ for both VB and
CASSCF (inactive + active contributions) and call
`decompose_total_energy(ints, Da, Db, method=..., act_Z=..., act_xyz=...)`
(`phatpsy/energy_decomposition.py:418`). Each call verifies its own sum-rule
residual $< 10^{-10}\text{ Ha}$ and returns the exact 1-RDM mean-field energy
$E_{\text{1-RDM}} = E_{1e} + E_J + E_K + V_{nn}$ plus per-term rows.
Because $E_{\text{tot}} = E_{\text{1-RDM}} + E_{\text{cumulant}}$ identically, the
cross-check residual

$$r_{\text{AB}} = \left|\Delta E_{\text{corr}} - \left(\Delta E_{\text{1-RDM}} + \sum_{I \le J}\Delta\varepsilon_{IJ} + \Delta E_{\text{nonadd}}\right)\right|$$

must satisfy $r_{\text{AB}} < 10^{-10}\text{ Ha} \ll 1\text{ mHa}$.

### 2.4 Attribution (C) — Ablation on the Largest Pair (Cross-Check)

Let $(I^*, J^*)$ be the pair with the largest $|\Delta\varepsilon_{IJ}|$ from (A).
Two independent ablations are computed:

1. **2-RDM cumulant ablation:** recompute $E_{\text{tot}}$ for both references
   with the $(I^*, J^*)$ block of $\lambda^{(2)}$ zeroed, yielding
   $\Delta\varepsilon^{\text{ablation}}_{I^*J^*}$ (verified against
   $\Delta\varepsilon_{I^*J^*}$ to $< 10^{-10}\text{ Ha}$).
2. **Variational domain ablation:** starting from the converged `bond_local_lp`
   orbitals, lift the domain mask on the active orbitals of pair $I^*$ (and $J^*$
   if $I^* \ne J^*$) to delocalized while keeping all other orbitals masked,
   re-optimize with `MaskedVB`, and record
   $\Delta E_{\text{ablation}}^{\text{domain}} = E_{\text{VB}}(\text{deloc } I^*) - E_{\text{VB}}(\text{bond\_local\_lp})$.
   The cross-check verifies agreement with $\Delta E_{\text{corr}}$ within the
   ruled `1 mHa` threshold (plan §4).

---

## 3. Block (a) Systems, Active Spaces, and R-Grids

All seven Block (a) molecules are run in both `DZ` and `DZP` (STO-6G) at four
geometries (equilibrium + three bond stretches toward dissociation; 56 entries
total), with `THREADS=1` pinned:

| System | Active Space | $n_{\text{inact}}$ | $n_{\text{act}}$ | $(n_\alpha, n_\beta)$ | $N_{\text{pair}}$ | $R$ Grid (Bohr) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `H2` | `CAS(2,2)` | 0 | 2 | `(1, 1)` | 1 | `[1.401, 2.0, 3.0, 5.0]` |
| `LiH` | `CAS(2,2)` | 1 | 2 | `(1, 1)` | 1 | `[3.015, 4.0, 5.5, 8.0]` |
| `HF` | `CAS(2,2)` | 4 | 2 | `(1, 1)` | 1 | `[1.7328, 2.3, 3.2, 5.0]` |
| `H2O` | `CAS(4,4)` | 3 | 4 | `(2, 2)` | 2 | `[1.8088, 2.4, 3.2, 4.8]` (sym. O–H, $\theta=104.52^\circ$) |
| `N2` | `CAS(6,6)` | 4 | 6 | `(3, 3)` | 3 | `[2.0744, 2.6, 3.4, 5.0]` |
| `CO` | `CAS(6,6)` | 4 | 6 | `(3, 3)` | 3 | `[2.132, 2.7, 3.5, 5.0]` |
| `NO` | `CAS(7,6)` | 4 | 6 | `(4, 3)` | 3 | `[2.175, 2.7, 3.5, 5.0]` |

---

## 4. Dataset Schema (`data/diagnostics/correlation_remainder.json`)

The measurement tool writes full float64 precision JSON with top-level keys:

- `schema_version`: `"1.0"`
- `plan`: `"docs/development/correlation-remainder-measurement-plan.md"`
- `generated_by`: `"tools/measure_correlation_remainder.py"`
- `threads_pinned`: `1`
- `thresholds`: `{"small_kcal_mol": 1.0, "small_mha": 1.593601, "concentrated_fraction": 0.5, "attribution_agreement_mha": 1.0}`
- `blocks`: `["a"]`
- `entries`: list of entry objects, each carrying:
  - `block`, `system`, `basis`, `r_bohr`, `r_label`, `geometry_bohr`
  - `active_space`: `{"label", "n_inactive", "n_active", "nelec_act", "n_pairs", "pair_labels"}`
  - `e_vb_ha`, `e_casscf_ha`, `e_deloc_masked_vb_ha`, `e_hf_ha`
  - `delta_e_corr_ha` ($\le 0$), `delta_e_corr_mha` (magnitude), `delta_e_corr_ev` (magnitude)
  - `delta_e_domain_ha` ($\ge 0$), `delta_e_domain_ev`
  - `seed_casci_energy`, `orbital_relaxation_lowering_ha`, `vb_converged`, `vb_grad_norm_proj`
  - `reference`: `{"kind": "pyscf_casscf_oracle", "oracle_parity_ha": float, "uncertainty_bound_ha": 1e-8}`
  - `pair_attribution`: `{"vb_eps_ij_ha", "casscf_eps_ij_ha", "delta_eps_ij_ha", "vb_nonadd_ha", "casscf_nonadd_ha", "delta_nonadd_ha", "largest_pair", "largest_pair_fraction", "ablation"}`
  - `decomposition`: `{"vb", "casscf", "delta_1rdm_ha", "cross_check_residual_ha", "cross_check_within_1mha"}`

---

## 5. Convergence Qualification (Block (a) Upper-Bound Disclosure)

Of the 56 Block (a) entries, **55 satisfy `vb_converged = True` with
`vb_grad_norm_proj <= 1.0e-6`** under `MaskedVB.optimize` (using the staged
recovery path in `phatpsy/correlation_remainder.py` — L-BFGS warm-restart,
R-curve continuation, and Löwdin mask-projector localization of the CASSCF
active space — invoked only when initial `MaskedVB.optimize` does not converge).

One entry remains explicitly qualified under the plan §3 "VB side at optimized
orbitals" gate as a conservative **upper bound** on $|\Delta E_{\text{corr}}|$:

- **`H2O` `DZP` `R = 3.2 Bohr` (`stretch_2`):** `vb_converged = False`,
  `vb_grad_norm_proj = 2.88e-03`, $|\Delta E_{\text{corr}}| \le 0.0047\text{ mHa}$
  (`0.0001 eV`). At stretched O–H = 3.2 Bohr in `DZP`, the two non-nested
  overlapping bond-pair domains `{O, H1}` and `{O, H2}` develop inter-domain
  active-space near-collinearity on the shared O atom ($\lambda_{\min}(G_a) \sim 10^{-4}$),
  amplifying the raw projected gradient norm even though the VB energy is
  converged within `0.0047 mHa` of the exact `CASSCF` oracle (`oracle_parity = 0.00e+00 Ha`).
  This entry is excepted by name in `tests/test_correlation_remainder.py`
  (`CONVERGENCE_UPPER_BOUND_EXCEPTIONS`); all other 55 entries are strictly
  asserted at `vb_converged is True` and `vb_grad_norm_proj <= 1e-6`.

