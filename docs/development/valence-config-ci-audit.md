# Audit Report: Bulk Ni Fractional Magnetic Moment & Multi-`valence_config` CI Mixing

**Date:** December 29, 2026
**Status:** Approved for staged implementation — **Jack ruled `R1`–`R12` all Option A** (Dec 29, 2026; 4-stage PR sequence, starting with Stage 1).
**Scope:** Codebase and methodology audit of multi-`valence_config` CI mixing and emergent fractional magnetic moments on Bulk FCC Ni against `origin/master` commit `c18240feb49099b3904b095c465be288e53b31ab` (following super-cycle PRs `#147`–`#151` and spectator-library PRs `#153`–`#156`). Saved here as the plan-of-record document (not listed in `mkdocs.yml` `nav`).

!!! note "Approval Record (Dec 29, 2026)"
    Jack approved **`R1`–`R12` all Option A**, to be implemented in 4 staged PRs (one PR per stage, stopping after each for review of pushed bytes and CI; no auto-merge):

    1. **Stage 1 — Foundation** (`R2`, `R3`, `R7`, `R9`, `R12`): `ValenceConfigSpec` / `AtomConfig.valence_configs` / `ControlConfig` CI & spin-sector scan schema, core-projected valence Löwdin shell spin partitioning, spin-complete restricted multi-config CI subspace solver (exact 1-/2-RDMs & Hellmann–Feynman OO gradients), local atomic configuration weight extractor, `Ni2` `CAS(20e, 12o)` PySCF exact-oracle parity, and variational `spin_sector_scan`.
    2. **Stage 2 — Entangled Bath, Continuous-Projector Super-Cycle & Library Integration** (`R1`, `R4`, `R5`): `Ni1 + 6-orbital O_h` entangled neighbor bath inside `Ni1/Ni12`, smooth occupation-weighted projector continuity (eliminating the `occ_tol = 0.95` rank jump), cubic degenerate-multiplet state-averaging, neutrality guard, and spectator-library provenance/Gate-7/fractional-spin matching extensions.
    3. **Stage 3 — First-Principles QDPT-SOC & Diagnostic `DZ` L-BOVB Leg** (`R6`, `R8`): Exact one-center Breit–Pauli/SOMF SOC + angular momentum $\langle \hat{\mathbf{L}} \rangle$ state-interaction over spin-free CI roots to compute $\mu_L$, unlocking the total $0.61 \pm 0.01\,\mu_B/\text{atom}$ gate, plus the diagnostic `DZ` L-BOVB breathing-leg measurement via `phatpsy/bovb_breathing_leg.py`.
    4. **Stage 4 — Showcase, Docs & CI Gates** (`R10`, `R11`, `R12`): Additive multi-config Bulk Ni showcase rungs in `data/showcase/bulk_ni_showcase.json` preserving all frozen and single-config ($2.0\,\mu_B$) baselines, Contract C1 post-VB unrelaxed spin-resolved `MC-PDFT` (`ftPBE`, grid 4), user docs, and cross-backend CI gates.

---

## Fixed Experimental Benchmark Contract (Unrelabeled)

| Quantity | Value ($\mu_B/\text{atom}$) | Role in Validation |
| :--- | :---: | :--- |
| **Total saturation moment** | **$0.61 \pm 0.01$** | **Acceptance gate (gated on sum)** *(note: `data/validation_baselines/experimental_benchmarks.json` currently lists Danan et al. 1968 `0.616 ± 0.002`, spin `~0.56`, orbital `~0.05`; this audit locks the stated `0.61 ± 0.01` benchmark without relabeling)* |
| $3d$ spin component | $+0.656$ | Reported separately |
| Orbital component ($\mu_L$) | $+0.055$ | Reported separately |
| Conduction / diffuse spin component | $-0.105$ | Reported separately |
| *Component sum* | *$+0.606$ (spin-only sum $+0.551$)* | *Spin-only sum misses total gate by $0.059\,\mu_B$ ($> 5\sigma$)* |
| Jo & Sawatzky $d^8/d^9/d^{10}$ weights | Model-derived | Diagnostic comparison only — **not measured**, never a gate or calibration target |
| **Current PHATPSY** | **$2.000$ (integer)** | **Prescribed** by single-config $3d^8 4s^2$ (`net_spin: 2`, 1 det), **not predicted** |

---

## 1. Current `valence_config` / CI Machinery & Multi-Config Requirements

### 1.1 Concrete Codebase Findings

1. **`AtomConfig.valence_config` is single-config and unread by `LocalizedVBDriver`:**
   - `phatpsy/schema.py` defines `AtomConfig.valence_config: Optional[List[ValenceOrbital]]` with strictly integer `occupation ∈ {0, 1, 2}`, `spin ∈ {'up', 'down', 'none'}`, and integer `valence_net_spin`.
   - `valence_config` is consumed only by the heritage `phatpsy_scf` / hybrid seeder (`phatpsy/hybrids.py`), `phatpsy/cphf.py`, and spectator-library provenance metadata (`phatpsy/spectator_library.py`).
   - `phatpsy/vb_driver.py` contained zero references to `AtomConfig.valence_config`, building the active space solely from `ControlConfig.vb_orbital_specs` (spatial masks only: `{'role': 'inactive'|'active', 'atoms': [...]}`) plus a single global integer `spin_override`.
2. **Current Bulk Ni decks hard-lock `Ni1` to a 1-determinant $3d^8 4s^2$ triplet:**
   - Both `examples/Ni13_bulk_localized_vb.yaml` and `examples/Ni13_bulk_super_cycle_localized_vb.yaml` declare `net_spin: 2`, 4 `inactive` orbitals ($8e$), and 2 `active` orbitals ($2e$, `nelec_act = (2, 0)` $\to$ 1 determinant). Even on `Ni2` (`CAS(4,4)`) and `Ni4/Ni9` (`CAS(8,8)`), `build_surface_plaquette_vb_specs` locks 4 orbitals/Ni as doubly occupied `inactive`, mathematically forbidding $d^8 \leftrightarrow d^9 \leftrightarrow d^{10}$ fluctuations.
3. **CI / OO / spin-coupling engine status and gaps:**
   - `MaskedVB` (`phatpsy/localized_vb.py`) previously supported `wavefunction="cas"` only (full FCI in active space, fixed `(na_act, nb_act)` sector, shared spatial orbitals).
   - Spin-split Level S1 spectator embedding ($h_\alpha \neq h_\beta$) is already wired into `cas_energy`, `cas_rdm1_and_natural_orbitals`, and `cas_energy_and_gradient` via PySCF `fci.direct_uhf`.
   - Downstream gaps: `src/fci_kernel.f90` supports spin-symmetric `h_eff` and dense full-CAS `(n_a, n_b)` only (no spin-split `(h_a, h_b)` and no restricted/selected determinant list); `cas_nuclear_gradient_intermediates` and `phatpsy/pair_domain_pt2.py` ignore `h_alpha`/`h_beta`; `OO-MC-PDFT` raises `NotImplementedError` on spin-resolved spectators (`phatpsy/vb_driver.py`), whereas post-VB unrelaxed `MC-PDFT` (`phatpsy/mc_pdft.py`) already works with spin-resolved spectators.

### 1.2 Requirements for Multi-Config Mixing ($d^8\,(S=1)$, $d^9\,(S=1/2)$, $d^{10}\,(S=0)$)

- **Schema:** Per-atom multi-configuration manifold (`ValenceConfigSpec`, `AtomConfig.valence_configs`) plus local hole/charge-transfer bounds and variational `ControlConfig.spin_sector_scan` selecting $2S_z^* = \arg\min E(2S_z)$ rather than prescribing integer $2k$.
- **Driver / CI:** Place all 6 valence orbitals ($3d \times 5 + 4s \times 1$) into the active/entangled space; support both exact full-CAS (for compact spaces) and spin-complete restricted-config CI filtering spatial configurations by local atom-occupation manifold.
- **OO:** Analytical 1-/2-RDM orbital gradient in `cas_energy_and_gradient` generalizes directly to any variational CI subspace via the Hellmann–Feynman theorem whenever $\mathbf{c}_{\text{CI}}$ is stationary inside the subspace.
- **Super-cycle extraction:** `extract_active_atom_frozen_env` (`phatpsy/super_cycle.py`) already consumes continuous spin-resolved 1-RDMs (`dm1_act_a`, `dm1_act_b`), subject to the projector and library hazards cataloged in Section 2.

---

## 2. Fractional Moment Emergence, Super-Cycle Copy & Library Admission

### 2.1 Exact $(N_\alpha, N_\beta)$ Conservation Proof on Single `Ni1`

Because the embedded Hamiltonian $\hat{H}_{\text{emb}}$ (both spin-symmetric and Level S1 spin-split $h_\alpha \neq h_\beta$) commutes exactly with $\hat{N}_\alpha$ and $\hat{N}_\beta$, any pure-state CI eigenstate in sector $(N_\alpha, N_\beta)$ satisfies:

$$\mathrm{Tr}_A\!\left[(\mathbf{D}_\alpha - \mathbf{D}_\beta)\mathbf{S}_{\text{eff}}\right] = N_\alpha - N_\beta \in \mathbb{Z}.$$

For a single active neutral Ni atom (`Ni1` alone, $N_{\text{val}} = 10$, 12 spectators):

- In $M_S = +1$ (`(6, 4)` in `CAS(10e, 6o)`): total spin is identically $2.000\,\mu_B$; $3d^{10} 4s^0$ ($S=0$) does not exist in this sector, and $3d^9 4s^1$ ($^3D$) polarizes $4s$ positively ($+1\,\mu_B$), not negatively.
- In $M_S = 0$ (`(5, 5)`): total spin is identically $0.000\,\mu_B$ (even if Level S1 spectator exchange induces $\mu_{3d} > 0$, exact $S_z$ conservation forces $\mu_{4s} = -\mu_{3d}$ so $\mu_{\text{tot}} \equiv 0$).
- Mixing across different $(N, M_S)$ sectors on `Ni1` alone has zero off-diagonal Hamiltonian coupling.

Genuine variational emergence of fractional $\mu_S(\text{Ni}_1) \in (0, 2)$ and local $d^8/d^9/d^{10}$ weights from a pure, $(N, S_z)$-conserving CI wavefunction therefore requires electron and spin fluctuation with an active electronic reservoir:

1. **Path A — Single active `Ni1` + symmetry-adapted entangled neighbor bath (DMET-style `Ni1 + 6 bath` inside `Ni1/Ni12`):** 6 $O_h$-symmetry-adapted bath orbitals from `Ni2..Ni13` yield `CAS(20e, 12o)` ($\le 4{,}356$ dets) with continuously fractional $\mu_S(\text{Ni}_1)$ and exact $O_h$ FCC coordination, feeding directly into the `Ni2..Ni13` super-cycle.
2. **Path B — Multi-active clusters (`Ni_k`, $k \ge 2$):** `Ni2` (`CAS(20e, 12o)`, $\le 4{,}356$ dets) serves as a fast exact-FCI oracle; `Ni4/Ni9` or symmetry-inequivalent central-atom `Ni5/Ni8` cross-check explicit multi-active partitioning.

### 2.2 Concrete Super-Cycle Copy & Spectator-Library Hazards

| Hazard | Location | Concrete Failure Mode on Mixed $3d^{9.35} 4s^{0.65}$ Ni |
| :--- | :--- | :--- |
| **1. Discontinuous projector rank jump (`occ_tol = 0.95`)** | `phatpsy/embedding.py` (`closed_projector_orbitals`) | Mean $3d$ occupation in $3d^{9.35}$ is $0.935$ ($t_{2g} \approx 0.96$, $e_g \approx 0.90$), straddling `0.95`. Oscillation across `0.95` jumps $\mathbf{L}$ rank by 2–3 orbitals, causing $\delta P_B \sim O(1)$ and failing Gate 3 (`final_delta_p_b <= 1e-5`). |
| **2. Uncompensated charge drift on multi-active copy** | `phatpsy/super_cycle.py` (`extract_active_atom_frozen_env`) | Copying slightly charged central `Ni1` ($n_{\text{tot}} = 28.05$) onto 12 spectators injects a $-0.60e$ monopole and fails Gate 10 (`electron_conservation`, $\lvert n_{\text{tot}} - Z \rvert \le 10^{-3}$). |
| **3. Cubic $O_h$ multiplet symmetry breaking** | `phatpsy/localized_vb.py` (`_fci_ground_state_spin_split`) | $d^9$ ($^2E_g$, $^2T_{2g}$) is degenerate in $O_h$; a single CI root picks an arbitrary anisotropic component, breaking cubic symmetry upon translation onto `Ni2..Ni13`. |
| **4. Library Gate 7 (`own_atom_character >= 0.95`, hard `< 0.85`)** | `phatpsy/spectator_library.py` | Conduction $4s$ hybridization pushes $4s$ `own_atom_character` below `0.95` (and potentially `< 0.85`), quarantining or hard-rejecting physically valid metallic states. |
| **5. Rigid `1e-3` spin matching & single-config provenance** | `phatpsy/spectator_library_match.py`, `phatpsy/spectator_library.py` | Exact lookup requires `abs(r_s - q_s) <= 1e-3`, unusable when fractional `net_spin` is emergent; provenance records single `valence_config` only, missing variational `(w_d8, w_d9, w_d10)` and shell moments. |

Lossless v2 `spin_channels`, Pauli N-representability Gate 10, and `1e-8` reload parity Gate 11 in `phatpsy/spectator_library.py` already handle arbitrary fractional `(w_a, w_b)` down to `1e-8` natively.

---

## 3. Orbital Moment ($\mu_L = +0.055\,\mu_B$) & Spin-Orbit Coupling (SOC)

- **Codebase status — absent:** Zero angular momentum integrals $\langle \chi_\mu | \hat{\mathbf{L}} | \chi_\nu \rangle$, zero Breit–Pauli / SOMF / ZORA / DKH SOC operators, and strictly real `float64` CI vectors across `src/` and `phatpsy/`. For any real non-relativistic eigenstate, $\langle \Psi | \hat{L}_z | \Psi \rangle \equiv 0$.
- **Honest gate accounting:** Experimental spin-only sum is $+0.656 - 0.105 = +0.551\,\mu_B/\text{atom}$, which lies $0.059\,\mu_B$ below the fixed total gate $0.61 \pm 0.01\,\mu_B/\text{atom}$. Hardcoding a $+0.055\,\mu_B$ offset violates `AGENTS.md` §1.6 (Computed, Never Stored). Spin-only runs must therefore report `mu_orbital = 0.0`, `orbital_moment_model = "absent_no_soc"`, and `total_moment_gate_status = "blocked_on_soc"`.
- **Stage 3 minimal rigorous path (QDPT-SOC):** Because Ni's $3d$ SOC constant ($\xi_{3d} \approx 75\text{–}85\text{ meV}$) is perturbative relative to $d$-band splittings ($\sim 2\text{–}4\text{ eV}$), first-principles state-interaction / QDPT-SOC over the lowest $N_{\text{roots}}$ spin-free CI eigenstates computes $\mu_L = -\langle \Psi_{\text{SO}}^{(0)} | \hat{L}_z | \Psi_{\text{SO}}^{(0)} \rangle$ from exact analytic 1c Breit–Pauli/SOMF SOC and $\langle \hat{\mathbf{L}} \rangle$ integrals without rewriting FCI in complex 2-component form.

---

## 4. Conduction Negative Term ($-0.105\,\mu_B$): $4s$ Polarization & Shell Partitioning

### 4.1 Physical Mechanism & Basis Inventory

Intra-atomic $3d\text{--}4s$ exchange is ferromagnetic ($\mu_{4s} > 0$). Negative conduction polarization ($\mu_{\text{cond}} < 0$) arises from inter-atomic Anderson $s\text{–}d$ hybridization and spin-selective Pauli exclusion against neighboring Ni $3d\alpha$ (full) vs. $3d\beta$ (holes). This requires:

1. $4s$ (and $4p$ in `SZP`/`DZP`) active — never `inactive` — with inter-atomic hybridization (`bond_local` / `mask_hops = 1` or entangled neighbor bath).
2. Sufficient radial basis flexibility (`phatpsy/data/clementi_sto.json` and `phatpsy/basis.py`):
   - `SZ` Ni (`15` AOs): 1 $4s$ STO ($\zeta = 1.4275$), 1 $3d$ STO ($\zeta = 4.1769$), 0 $4p$ STOs.
   - `SZP` Ni (`18` AOs): adds $4p$ ($\zeta = 1.47$).
   - `DZ` Ni (`30` AOs): splits $4s$ ($\zeta = 2.0771, 1.1389$) and $3d$ ($\zeta = 6.7055, 2.8738$).
   - `DZP` Ni (`33` AOs): adds $4p$ ($\zeta = 1.47$).

### 4.2 Core-Projected Valence Löwdin Spin Partitioning

Because naive AO-index splits leak $4s$ orthogonalization nodes into $1s/2s/3s$ core AOs, the primary partitioning projects onto the orthogonal complement of the frozen `[Ar]` core subspace $\mathbf{P}_{\text{val}} = \mathbf{I} - \mathbf{D}_{\text{core}}\mathbf{S}$, forms $\mathbf{P}_{\sigma,\text{val}}^{\text{Löwdin}} = \mathbf{S}^{1/2} (\mathbf{P}_{\text{val}} \mathbf{D}_\sigma \mathbf{P}_{\text{val}}^T) \mathbf{S}^{1/2}$, and sums diagonal blocks on atom $A$ by angular momentum $l$:

- **$\mu_{3d,A}^{\text{spin}}$:** $l = 2$ AOs on atom $A$ (pure $3d$; `[Ar]` has no $l = 2$ core shells).
- **$\mu_{\text{cond},A}^{\text{spin}}$:** valence $l \in \{0, 1\}$ AOs on atom $A$ (exact sum rule $\mu_{3d,A}^{\text{spin}} + \mu_{\text{cond},A}^{\text{spin}} + \mu_{f,A}^{\text{spin}} + \mu_{\text{core},A}^{\text{spin}} = \mu_{\text{spin,tot},A}$ to $< 10^{-12}\,\mu_B$).
- Optional real-space Becke-grid radial integration serves as a secondary cross-check against Mook's diffuse/interstitial definition.

---

## 5. Breathing Orbitals (`L-BOVB`) vs. Shared Orbitals

Unlike organic Block (b) (`ROADMAP.md` Standing Decision #9), $3d^8 \to 3d^9 \to 3d^{10}$ exhibits a significant differential $3d$ radial breathing / double-shell effect (zero in `SZ` with 1 $3d$ STO; active starting at `DZ`/`DZP` with 2 $3d$ STOs).

| Approach | Accuracy on $d^8/d^9/d^{10}$ Radial Breathing | Scaling & Compatibility |
| :--- | :--- | :--- |
| **Shared-orbital multi-config CI + OO (`MaskedVB`)** | Compromise $3d$ radius; dynamic correlation recoverable via `MC-PDFT`/`PT2` at `DZ` | Orthogonal CI; compatible with `super_cycle`, `spectator_library`, `MC-PDFT`, `PT2` |
| **Full production non-orthogonal `L-BOVB`** | Native per-structure $3d$ relaxation | $O(N_{\text{det}}^2 N_{\text{orb}}^3 + N_{\text{det}}^2 N_{\text{AO}}^4)$; incompatible with orthogonal `fci_kernel.f90`, `MC-PDFT`, `PT2` |
| **Staged path (Shared first + diagnostic `DZ` L-BOVB leg)** | Measures exact `DZ` radial breathing shift before committing to a solver rewrite | Reuses variational 1D non-orthogonal `generalized_ci_energy` scan in `phatpsy/bovb_breathing_leg.py` ($M \le 30$ dets) |

---

## 6. Config Generation, Selection, Pruning, Blowup & Symmetry

### 6.1 Exact Determinant Combinatorics ($3d^5 + 4s^1 = 6$ orbitals, $10e = 2$ holes per Ni)

| Active Cluster | Full Valence CAS | $2S_z = 0$ Dets | $2S_z = 2$ Dets | $2S_z = 2k$ Dets | Under `1,000,000` Guardrail? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `Ni1` (no bath) | `CAS(10e, 6o)` | $36$ | $15$ | $15$ | Yes *(locked integer $\mu$)* |
| **`Ni1 + 6 bath`** | **`CAS(20e, 12o)`** | **$4{,}356$** | **$2{,}640$** | **$495$** ($2S_z=4$) | **Yes (fast exact FCI)** |
| **`Ni2`** | **`CAS(20e, 12o)`** | **$4{,}356$** | **$2{,}640$** | **$495$** | **Yes (exact FCI oracle)** |
| `Ni3` | `CAS(30e, 18o)` | $665{,}856$ | $468{,}180$ | $1{,}540$ | Yes (heavy) |
| `Ni4` (`Ni4/Ni9`) | `CAS(40e, 24o)` | $112{,}996{,}225$ | $86{,}028{,}096$ | $10{,}626$ | **No ($86\text{–}113\times$ over)** |
| `Ni5` (`Ni5/Ni8`) | `CAS(50e, 30o)` | $2.03 \times 10^{10}$ | $1.63 \times 10^{10}$ | $142{,}506$ | **No ($16{,}000\times$ over)** |

### 6.2 Three-Layer Deterministic Pruning & Symmetry Closure

1. **Local atom manifold filter:** Restrict each active Ni to local $3d$ holes $h_{3d,A} \le \text{max\_d\_holes}$ (e.g., $d^8, d^9, d^{10}$ via $h_{3d,A} \in \{0, 1, 2\}$) and charge fluctuation $|\Delta q_A| \le \Delta q_{\max}$.
2. **Spin-completeness closure:** Prune strictly by spatial occupation vector $\mathbf{n}$, retaining all spin determinants of every kept $\mathbf{n}$ so $\langle \hat{S}^2 \rangle = S(S+1)$ is exact when $h_\alpha = h_\beta$.
3. **Point-group closure & multiplet averaging:** Retain spatial symmetry partners and state-average degenerate cubic ground-state multiplets before super-cycle extraction, preserving the `1,000,000`-determinant pre-allocation guardrail (`ROADMAP.md` Standing Decision #10).

---

## 7. Showcase Rung Design (Prediction, Not Fit; Baselines Preserved)

- **Anti-circularity (`AGENTS.md` §1.5–§1.6):** Zero parameters tuned to $0.61\,\mu_B$, no fixed Jo & Sawatzky weights, no stored $+0.055\,\mu_B$ orbital offset. Every multi-config rung scans candidate $2S_z$ sectors and reports $2S_z^* = \arg\min E(2S_z)$ honestly.
- **Baselines preserved untouched:** All 10 frozen-baseline rungs and 3 single-config super-cycle rungs ($2.0\,\mu_B$) in `data/showcase/bulk_ni_showcase.json` remain unchanged.
- **Additive ladder:** (1) `Ni2` `CAS(20e, 12o)` exact-FCI oracle (`SZ` $\to$ `DZ`), (2) `Ni1 + 6 bath` `Ni1/Ni12` super-cycle (`SZ` $\to$ `DZ_mixed`), (3) restricted multi-config `Ni4/Ni9` or `Ni5/Ni8` cross-check, (4) Contract C1 post-VB unrelaxed spin-resolved `MC-PDFT` (`ftPBE`, grid 4) vs. `PT2` (never summed), (5) first-principles QDPT-SOC rung (only rung gated on total $0.61 \pm 0.01\,\mu_B$), (6) diagnostic `DZ` L-BOVB breathing leg in `provenance`.

---

## 8. Tests, Cross-Backend Tolerance & Provenance

- **CI backends:** Linux OpenBLAS (`.github/workflows/ci.yml`, `.github/workflows/benchmarks.yml`, `OPENBLAS_NUM_THREADS=1`) and macOS Accelerate (`.github/workflows/macos-smoke.yml`, `AGENTS.md` §4.6).
- **Oracle & invariant tests:** PySCF `Ni2` `CAS(20e, 12o)` exact oracle (`<= 1e-8 Ha`, `<= 1e-6 mu_B`); exact shell sum rule (`<= 1e-12 mu_B`) and weight sum rule (`<= 1e-12`); rotational/translational invariance (`<= 1e-8 mu_B`); projector continuity across `0.95` occupation crossing (`delta_p_b <= 1e-5`); atomic Ni $^3F_{4,3,2}$ QDPT-SOC fine-structure oracle.
- **Cross-backend parity tolerances:** Energy `<= 1e-6 Ha`, spin and orbital moment components `<= 1e-4 mu_B`, configuration weights `<= 1e-4`.
- **Provenance:** Every run records `where_ran` (`phatpsy/provenance.py`), `deck_hash`, resolved library `content_hash`, `spin_sector_scan`, `orbital_moment_model`, `partitioning_scheme`, variational status, and basis/cluster disclosures.

---

## Rulings Summary (`R1`–`R12` — All Option A Approved Dec 29, 2026)

| ID | Topic | Options | Recommended | Ruling (Dec 29, 2026) |
| :--- | :--- | :--- | :---: | :---: |
| **R1** | Physical mechanism for fractional moment | **A:** Dual pure-state variational: `Ni1 + 6 bath` (`CAS(20e,12o)`) super-cycle + multi-active clusters (`Ni2` oracle, `Ni4/Ni5` cross-check), variational $2S_z$. **B:** Multi-active clusters only. **C:** Grand-canonical ensemble on single `Ni1`. | Option A | **Option A (Approved)** |
| **R2** | `valence_config` schema & `vb_driver` wiring | **A:** Keep singular `valence_config`; add `ValenceConfigSpec` + `AtomConfig.valence_configs` + `ControlConfig.spin_sector_scan` wired into `vb_driver.py` and `MaskedVB`. **B:** Overload `valence_config`. **C:** Raw `vb_orbital_specs` only. | Option A | **Option A (Approved)** |
| **R3** | CI & OO solver architecture | **A:** Orthogonal shared-orbital CI inside `MaskedVB`: PySCF `direct_spin1`/`direct_uhf` + spin-complete restricted-config CI with analytic Hellmann–Feynman OO grad; defer `fci_kernel.f90` extension. **B:** Extend `fci_kernel.f90` upfront. **C:** Full-CAS only. | Option A | **Option A (Approved)** |
| **R4** | Super-cycle projector continuity & mixed-state copy | **A:** Frozen `[Ar]` core projector + smooth occupation-weighted Pauli/Huzinaga treatment (no `0.95` rank jump), $O_h$ multiplet averaging, neutrality guard under Level S1. **B:** Hysteresis on `0.95`. **C:** Upgrade to Level S2. | Option A | **Option A (Approved)** |
| **R5** | Spectator library admission & fractional-spin matching | **A:** Add variational `(w_d8, w_d9, w_d10)` & shell moments to v2 provenance; `spin_tol` / emergent-polarized query mode; separate core/$3d$ locality from diffuse $4s$ in Gate 7. **B:** Quarantine in `experimental`. **C:** Relax Gate 7 globally. | Option A | **Option A (Approved)** |
| **R6** | Orbital moment $\mu_L$ & SOC scope vs. $0.61 \pm 0.01$ gate | **A:** Two-stage honest gate: Stage 1 spin-only (`absent_no_soc`, gate `blocked_on_soc`); Stage 3 first-principles QDPT-SOC computing $\mu_L$ for total sum gate. **B:** Spin-only permanently. **C:** Full 2-component complex FCI. | Option A | **Option A (Approved)** |
| **R7** | Conduction negative term & shell partitioning | **A:** Active $4s$ (+$4p$ in `SZP`/`DZP`) with $\ge 1$-hop / bath hybridization; core-projected valence Löwdin partitioning ($l=2 \to 3d$, valence $l \in \{0,1\} \to$ cond) + optional Becke cross-check. **B:** Raw AO Löwdin. **C:** Inactive $4s$. | Option A | **Option A (Approved)** |
| **R8** | Breathing orbitals (`L-BOVB`) vs. shared orbitals | **A:** Shared-orbital multi-config CI + OO first, then diagnostic `DZ` L-BOVB breathing leg via `bovb_breathing_leg.py`. **B:** Full production L-BOVB upfront. **C:** Skip breathing check. | Option A | **Option A (Approved)** |
| **R9** | Config pruning, blowup & symmetry | **A:** 3-layer deterministic pruning (local manifold + spin-completeness + symmetry closure/multiplet avg) + `1,000,000`-det pre-allocation guardrail. **B:** Determinant-level CIPSI without closure. **C:** No pruning. | Option A | **Option A (Approved)** |
| **R10** | Dynamic correlation coupling (Contract C1) | **A:** Preserve C1; post-VB unrelaxed spin-resolved `MC-PDFT` (`ftPBE`, grid 4) once atop converged super-cycle; spin-resolved `OO-MC-PDFT` / `PT2` / `MS-PDFT` as follow-ons. **B:** Bundle into Stage 1. **C:** Bare VB only. | Option A | **Option A (Approved)** |
| **R11** | Showcase rung design & anti-circularity | **A:** Additive multi-config rungs preserving frozen & single-config ($2.0\,\mu_B$) + library baselines; variational $2S_z^*$ prediction only; Jo & Sawatzky labeled diagnostic; total gate on QDPT-SOC only. **B:** Replace in place. **C:** Standalone JSON only. | Option A | **Option A (Approved)** |
| **R12** | Tests, cross-backend parity & staged PR plan | **A:** PySCF `Ni2` `CAS(20e,12o)` oracle, sum-rule/continuity tests, NIST Ni $^3F$ QDPT-SOC oracle, cross-BLAS parity (`<= 1e-6 Ha`, `<= 1e-4 mu_B`, `<= 1e-4` weights), `where_ran`, 4 staged PRs stopping after each for review & CI. **B:** Single monolithic PR. **C:** Fast unit tests only. | Option A | **Option A (Approved)** |
