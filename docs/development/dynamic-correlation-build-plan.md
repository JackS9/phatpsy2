# Dynamic-Correlation Build Plan (ROADMAP:244)

**Status: Active (2026-12-07). Base: master `2c1f959` (plan PR #63, `7d52574`). Executing PRs: Stage 1 (PR #65, `feat/bovb-breathing-leg-measurement`, head `1e41031` + header touch-up).**

**Companion Records:**
- Correlation-remainder measurement plan: `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`; completed 2026-12-07)
- Correlation-remainder functional-form assessment: `docs/development/correlation-remainder-assessment.md` (PR #61, `f4e80bc`; Test 5 addendum PR #62, `2c1f959`)
- Locked measurement dataset: `data/diagnostics/correlation_remainder.json` (`207` entries, `blocks: ["a", "b", "c", "d", "e"]`, `schema_version: "1.0"`, `threads_pinned: 1`)

---

## §0 Governance and Jack's Dec 7, 2026 Ruling

This document is the **plan of record** for the dynamic-correlation build path in PHATPSY 2.0. It defines stages, measurement gates, and proposed acceptance criteria; **it builds no correction and commits no model implementation**. Each implementation stage executes in its own branch and pull request under a dedicated prompt after this plan lands and Jack signs off on the stage.

### Cited Ruling (Jack, Dec 7, 2026)

The following four decisions were ruled by Jack on Dec 7, 2026 and are inputs to this plan:

1. **Build order:** **BOVB first → pair-domain PT2 as the destination, MC-PDFT in parallel** (adopting the Dec 4 recommendation).
2. **PPP in scope:** `ROADMAP:243` (the PPP-type nonlocal $\pi$ model) is scoped as a track in this plan because the Test 5 conjugated-$\pi$ probe (Block (e), PR #62, `2c1f959`) triggered decision-table row 7. Scoping is the work here; `ROADMAP:243` is **not** marked complete.
3. **Held options remain on the table:** VBCI (held), local NEVPT2 (DLPNO), local CASPT2 (PNO), DFVB, canonical CASPT2, transcorrelation, DMC, and the legacy Phase 8 PBE correlation kernel are **neither excluded nor prioritized** in this plan. They remain on the table for future plans.
4. **Governing goals unchanged (Jack, Dec 4, 2026):** Localization, interpretability, scalability, and applicability to localized phenomena in extended systems. Parameters are acceptable if somewhat universal (e.g. $Z$-dependent), subject to the Anti-Circularity Invariant (`AGENTS.md` §1 item 5).

### Ruled Thresholds (Jack, Dec 4, 2026, 21:31 CST — Inputs, Not Findings)

Carried forward unchanged from `docs/development/correlation-remainder-measurement-plan.md` §4:

- **Small (null bar):** $|\Delta E_{\text{corr}}| < 1.0\text{ kcal/mol} \approx 1.5936\text{ mHa}$ per system for molecular blocks (a)–(c) and per $\pi$ pair / per active group as specified, and **per pair** for slab block (d).
- **Concentrated:** Largest pair carries $> 50\%$ (`0.50`) of the `(A)` 2-RDM magnitude (`largest_pair_fraction`).
- **Attribution agreement:** $\le 1.0\text{ mHa}$ closure between the `(A)` 2-RDM Nesbet extraction, `(B)` 1-RDM `decompose_total_energy` rows, and `(C)` largest-pair ablation.

!!! note "Attribution Boundary"
    Only the four items under **Cited Ruling (Jack, Dec 7, 2026)** and the three **Ruled Thresholds (Jack, Dec 4, 2026)** above are rulings by Jack. Everything else in this plan — the stage decomposition (Stages 0–5), gate structures, breathing-leg measurement design, and per-system acceptance bars — is **this plan's proposal** for Jack's review and approval at the plan PR.

---

## §1 Empirical Baseline and `(A)/(B)` Channel Discipline

### Verified 207-Entry Baseline (`data/diagnostics/correlation_remainder.json` at `2c1f959`)

All numbers below are quoted from `docs/development/correlation-remainder-assessment.md` (verified against the committed 207-entry dataset by `tests/test_correlation_remainder.py::test_stage5_assessment_numbers`):

| Block | Entries | Systems / Basis | `\|ΔE_corr\|` Range (mHa) | Dominant Channel | Key Empirical Finding |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **(a)** | 56 | 7 small mols (`DZ`, `DZP`, 4 $R$) | `0.0000 – 0.0531` | Null | Max `0.0531 mHa` (`N2 DZ eq`); `0/56 >= 1.5936 mHa`. **Universal no-regression gate.** |
| **(b)** | 10 | `EO -> AA` path (`DZ`, `DZP`, 5 pts) | `14.2863 – 30.9500` | **`(B)` 1-RDM** (`-39.4` to `-16.2 mHa`) | `lpf > 0.50` on `7/10`; VB understates `EO -> TS1` barrier by `-6.67` (`DZ`) / `-7.13 kcal/mol` (`DZP`); `(A)` nearly zero on `EO`. |
| **(c)** | 130 | 7 weak pairs (`DZ`, `DZP`, $R$-curves) | `0.0000 – 46.1867` | Mixed `(A)+(B)` short range | Overlap `2.59–46.19 mHa`, decaying exponentially (OLS log-log slopes `-8.07` to `-11.80`, no $R^{-6}$ tail) to `<= 0.0254 mHa` total (`<= 0.0193 mHa` interaction) at $R \ge 10\text{ Bohr}$; `(H2O)2` non-additivity `0.5584` (`DZ`) / `0.6688 mHa` (`DZP`). |
| **(d)** | 7 | `Ni_bulk`, `Ni_slab`, 5 `NO/Ni` (`SZ`) | `0.0000 – 82.4822` | Strong `(A)/(B)` cancellation | `Ni_bulk`/`Ni_slab` `0.0000 mHa`; relaxed `NO/Ni` `33.48–40.19 mHa` (`6.70–8.04 mHa/group`, `2.23–2.68 mHa/pair-term`), unrelaxed `NO_mol_C4v_S3` `82.48 mHa`; lives on `Ni_k_NO` intra-group pairs (`Ni–Ni <= 3.58 mHa`); `(A)` and `(B)` reach `~950 mHa` with opposite signs on `NO_mol_tilted_S3`. |
| **(e)** | 4 | `butadiene`, `benzene` (`DZ`, `DZP`, eq) | `35.4303 – 64.7754` | **`(B)` 1-RDM** (`> 95%`) | `butadiene` `35.43 / 39.85 mHa` (`17.72 / 19.93 mHa/pair`); `benzene` `58.59 / 64.78 mHa` (`19.53 / 21.59 mHa/pair`); `(B) = -36.80` to `-65.77 mHa`; `(A) = +1.00` to `+3.23 mHa`; `benzene` non-additivity `<= 0.1068 mHa`; `lpf <= 0.4955`. **Triggered row 7 (`ROADMAP:243`).** |

### `(A)/(B)` Channel Discipline

The assessment's central structural finding is that $\Delta E_{\text{corr}} = \Delta E_{(B)} + \Delta E_{(A)}$ is **not one physical effect**:

- **`(B)` channel (`delta_1rdm_ha`):** One-body orbital-domain relaxation / delocalization penalty imposed by strict bond-local domains. It dominates Block (b) (`EO -> AA`), Block (e) conjugated $\pi$ systems (`> 95%`), and participates in massive `(A)/(B)` cancellation on Block (d) `NO/Ni(100)`.
- **`(A)` channel ($\sum_{I \le J} \Delta \varepsilon_{IJ} + \Delta E_{\text{nonadd}}$):** Two-body 2-RDM pair-correlation difference inside the active space (pair-additive to $\le 0.67\text{ mHa}$ on molecules and $\le 1.81\text{ mHa}$ on the slab).
- **Out-of-active-space dynamic correlation:** Absent from both sides of the same-active-space remainder (hence no $R^{-6}$ tail in Block (c)); enters when comparing against external benchmarks or full-space references.

**Plan rule:** Every stage below explicitly declares which channel(s) it targets. Any stage targeting `(A)` only (**Stage 3 — Pair-domain PT2**) states that limitation plainly and **must be paired with orbital-domain relaxation** (Stage 2 BOVB or relaxed orbital domains) wherever `(B)` dominates. No stage may claim to eliminate the total remainder while addressing only one channel.

| Stage | Track | Channel(s) Targeted | Interpretability Mode | Depends On |
| :---: | :--- | :--- | :--- | :--- |
| **0** | Close-out & plan landing | None (docs-only) | — | PR #62 (`2c1f959`) |
| **1** | BOVB breathing-leg measurement | Measures `(B)` + ionic-weight leg (Test 3) | Diagnostic / structural | Stage 0 |
| **2** | BOVB implementation | **`(B)`** orbital relaxation + covalent/ionic `(A)` coupling | Structural (VB structures + breathing orbitals) | **Stage 1 + Jack's sign-off** |
| **3** | Pair-domain PT2 (destination) | **`(A)`** 2-RDM pair correlation *(paired with `(B)` relaxation where `(B)` dominates)* | Structural (Nesbet per-pair $\Delta \varepsilon_{IJ}^{\text{PT2}}$) | Stage 2 (or independent design note after Stage 1) |
| **4** | MC-PDFT (parallel track) | Combined `(A)+(B)` + out-of-active-space dynamic correlation | **Spatial** (on-top ratio maps — *not* per-pair structural) | Stage 0 (runs in parallel with Stages 2–3) |
| **5** | PPP track (`ROADMAP:243`) | **`(B)`** nonlocal $\pi$ delocalization / resonance (conjugated systems) | Structural ($\pi$-space site/bond Hamiltonian) | Stage 0 (design note first) |

---

## §2 Proposed Stages, Gates, and Acceptance Criteria

### Stage 0 — PR #62 Close-Out and Plan Landing (This PR)

- **Scope:** Docs-only PR landing this plan of record (`docs/development/dynamic-correlation-build-plan.md`, not added to `mkdocs.yml` nav) plus PR #62 close-out touch-ups:
  1. Record merge SHA `2c1f959` on the addendum line of `docs/development/correlation-remainder-measurement-plan.md` (keeping `Status: Completed (2026-12-07)`).
  2. Update `ROADMAP:242` in `ROADMAP.md` to record the Test 5 conjugated-$\pi$ probe (`Block (e), PR #62, 2c1f959`).
  3. Update `ROADMAP:243` in `ROADMAP.md` to mark it **in scope under Stage 5 of this plan** (keeping `[ ]` unchecked — **not** complete).
  4. Add `ROADMAP:244` in `ROADMAP.md` for this dynamic-correlation build plan pointing to `docs/development/dynamic-correlation-build-plan.md`.
  5. Confirm the temporary probe worktree `/tmp/phatpsy-corr-rem-pi-probe` is removed.
- **Gates:** `tools/lint_docs.py` returns 0 issues; `./make_build_test.sh` passes with `THREADS=1`; no existing test relaxed; no correction code, prototypes, or engine changes.

---

### Stage 1 — BOVB Breathing-Leg Measurement *(Mandatory Gate on Stage 2)*

!!! warning "Measurement-First Hard Gate"
    Test 3's BOVB leg (breathing-orbital energies and ionic-structure weights) was never measured in the closed remainder program (`docs/development/correlation-remainder-assessment.md` §3 Test 3, §5 item 5). **No BOVB implementation code may be written in Stage 1, and Stage 2 may not start until Stage 1 merges and Jack signs off on the measured result.**

- **Channel & scientific question:** Quantify how much of the `(B)` 1-RDM orbital-domain relaxation penalty (and ionic/covalent coupling) is captured by allowing distinct orbitals for covalent vs ionic VB structures (orbital breathing), and measure ionic-structure weights along the target systems.
- **Target systems (large, `(B)`-dominated remainders from the 207-entry dataset):**
  1. **Block (b) `EO -> AA` path** (`EO`, `TS1`, `BIRAD`, `TS2`, `AA`; `DZ` and `DZP`; `BLOCK_B_SPECS` / `measure_block_b_entry` in `phatpsy/correlation_remainder.py`).
  2. **Block (d) `NO/Ni4/Ni9(100)` relaxed minima** (`NO_mol_tilted_S3`, `NO_eta2_precursor`, `N_hollow_O_bridge`, `N_bridge_O_hollow`; `SZ`; `BLOCK_D_SPECS` / `measure_block_d_entry` in `phatpsy/correlation_remainder.py`).
  3. **Block (e) conjugated $\pi$ systems** (`butadiene`, `benzene`; `DZ` and `DZP`; `BLOCK_E_SPECS` / `measure_block_e_entry` in `phatpsy/correlation_remainder.py`).
- **Machinery & ingest path:** Uses the existing active-space and decomposition machinery in `phatpsy/correlation_remainder.py` (`solve_active_rdm12`, `run_1rdm_decomposition`, `extract_nesbet_pair_energies`) and adds a dedicated diagnostic measurement path to `tools/measure_correlation_remainder.py` (whose `--block` CLI currently accepts `["a", "a-erratum", "b", "c", "d", "e"]`) without altering the frozen 207 entries of Blocks (a)–(e).
- **Deliverables:**
  1. **Stage 1 design note** (written before any calculation run) defining the exact breathing-orbital energy estimator, ionic-structure weight extraction, active-space/basis parity rules, and dataset schema extension.
  2. **Measured breathing-leg dataset** generated exclusively by the measurement tool (`THREADS=1` pinned).
  3. **Assessment addendum** (updating or accompanying `docs/development/correlation-remainder-assessment.md`) reporting the measured Test 3 leg and stating plainly whether BOVB's breathing coverage is sufficient to motivate Stage 2 as scoped.
- **Proposed gates:**
  - Strict orbital/CI convergence on every measured entry (same standard as `tests/test_correlation_remainder.py`: `|g_proj| <= 1e-6`, or any exception explicitly bounded and documented).
  - Same-basis, same-active-space PySCF oracle parity ($\le 10^{-8}\text{ Ha}$) on all molecular entries; engine cross-check bound preserved on `NO/Ni(100)`.
  - Attribution agreement within the ruled `1.0 mHa` closure bound.
  - Zero BOVB solver/production code added; `./make_build_test.sh` (`THREADS=1`) and `tools/lint_docs.py` green.

---

### Stage 2 — BOVB Implementation *(Gated on Stage 1 + Jack's Sign-Off)*

- **Entry gate:** Stage 1 merged and Jack's explicit sign-off confirming BOVB's measured coverage justifies implementation.
- **Channel targeted:** **`(B)` 1-RDM orbital-domain relaxation** (via structure-specific breathing orbitals) and covalent/ionic coupling in `(A)`.
- **Scope:** Implement breathing-orbital VB optimization in the localized VB layer (`phatpsy/localized_vb.py`, `phatpsy/vb_driver.py`) as a clean, YAML-configurable option (round-tripping through `CalculationDeck`), keeping baseline MaskedVB behavior and defaults unchanged. Design note first (specifying L-BOVB vs SD-BOVB / D-BOVB orbital sets, non-orthogonal matrix-element evaluation via Löwdin cofactors or equivalent exact 1c/2c/multicenter integrals, and stationarity conditions), followed by implementation.
- **Proposed acceptance criteria (subject to refinement from Stage 1 findings and Jack's approval):**
  1. **Block (a) null no-regression gate:** All 56 Block (a) entries remain below the ruled `1.0 kcal/mol` (`1.5936 mHa`) bar, with max $|\Delta E_{\text{corr}}| \le 0.10\text{ mHa}$ (no regression from `0.0531 mHa`).
  2. **Block (b) `EO -> AA` path:** Reduces the `(B)`-dominated remainder (`14.3–31.0 mHa` baseline) by the fraction projected in Stage 1 and reduces the `EO -> TS1` barrier understatement (`-6.67` DZ / `-7.13 kcal/mol` DZP baseline) toward `< 2.0 kcal/mol` against same-basis `CASSCF(4,4)`.
  3. **Block (d) `NO/Ni4/Ni9(100)`:** Reduces the `Ni_k_NO` intra-group remainder (`33.5–40.2 mHa` relaxed baseline) while keeping `Ni_bulk`/`Ni_slab` at `0.0000 mHa` and preserving the relative-energy ordering of the four relaxed minima.
  4. **Variational & numerical invariants:** BOVB energies remain strictly variational (never falling below the same-basis full-active-space CASSCF/FCI reference), converge deterministically under `THREADS=1`, and satisfy virial and translational/rotational invariance checks (`AGENTS.md` §1 item 2).
  5. **No silent approximations & Anti-Circularity:** Zero fitted parameters; all orbital domains and structure lists are explicit, recorded inputs.

---

### Stage 3 — Pair-Domain PT2 *(The Destination)*

- **Channel targeted:** **`(A)` 2-RDM pair correlation only.** Per §1 `(A)/(B)` channel discipline, pair-domain PT2 addresses the pair-additive 2-RDM correlation channel ($\sum \Delta \varepsilon_{IJ}$) and **must be paired with orbital-domain relaxation** (Stage 2 BOVB or relaxed orbital domains) wherever `(B)` dominates (Blocks (b), (d), and (e)). It does not claim to eliminate `(B)` orbital-delocalization errors by itself.
- **Two-PR structure (design first, then implementation):**
  - **Stage 3a — Design note (no production code):** Specifies the PHATPSY-native formulation:
    1. Pair list generated directly from the localized VB structure (bonded pairs and active/near-pair interfaces, aligned with the near-linear pair list philosophy in `ROADMAP.md`).
    2. Chemically-defined local excitation/virtual domains per pair (no black-box PNO truncation thresholds hidden from the user; domain definitions are explicit, recorded run parameters).
    3. Integral evaluation restricted to exact 1c/2c integrals (`phatpsy/two_center_integrals.py`, `phatpsy/multicenter_integrals.py`) with environment spectators handled through `phatpsy/embedding.py`.
    4. Nesbet-style per-pair energy decomposition $\Delta E^{\text{PT2}} = \sum_{I \le J} \Delta \varepsilon_{IJ}^{\text{PT2}}$ directly comparable to `extract_nesbet_pair_energies` in `phatpsy/correlation_remainder.py`.
    5. Intruder-state protection (e.g. Dyall-like / zeroth-order Hamiltonian choice, explicitly documented — no silent level shifts) and size-consistency verification.
  - **Stage 3b — Implementation (gated on Jack's approval of Stage 3a):** Implements the pair-domain PT2 module, YAML/Python/CLI exposure, and full validation against the 207-entry dataset.
- **Proposed acceptance criteria:**
  1. **Block (a) null no-regression gate:** All 56 Block (a) entries remain `< 1.0 kcal/mol` (`1.5936 mHa`) in same-active-space validation and show physical, size-consistent dynamic correlation recovery when virtual orbitals outside the active space are included.
  2. **`(A)` channel recovery:** On multi-pair systems (Blocks (b), (c) overlap, and (d)), reduces the `(A)` 2-RDM pair remainder monotonically with domain expansion and agrees with the Nesbet pair decomposition on pair ordering.
  3. **Block (c) weak pairs:** Preserves clean short-range overlap behavior and introduces no unphysical long-range artifacts; any out-of-active-space dispersion contribution is reported separately from the same-active-space remainder.
  4. **Block (d) `NO/Ni4/Ni9(100)` (paired with Stage 2 `(B)` relaxation):** Drives the combined `Ni_k_NO` per-pair remainder toward the ruled `1.0 kcal/mol/pair` (`1.5936 mHa`) bar while preserving `Ni_bulk`/`Ni_slab` null (`0.0000 mHa`) and keeping `Ni–Ni` inter-group terms small and scalable.
  5. **Interpretability:** Returns explicit per-pair $\Delta \varepsilon_{IJ}^{\text{PT2}}$ tables mapped onto the VB bond/pair structure.

---

### Stage 4 — MC-PDFT Parallel Track

- **Scheduling:** Runs **in parallel** with Stages 2–3. It does not block BOVB or pair-domain PT2, and neither depends on MC-PDFT.
- **Channel targeted:** Combined `(A)+(B)` and out-of-active-space dynamic correlation via an on-top pair-density functional evaluated from the localized VB wavefunction's 1-RDM and on-top 2-RDM $\Pi(\mathbf{r})$.
- **Interpretability (stated plainly):** MC-PDFT's interpretability is **spatial** — through real-space on-top pair-density ratio maps $R(\mathbf{r}) = 4\Pi(\mathbf{r}) / \rho(\mathbf{r})^2$ and local correlation-energy densities — **not** structural per-pair Nesbet decomposition. This plan does not claim per-pair structural attribution for MC-PDFT.
- **Two-PR structure (design first, then implementation):**
  - **Stage 4a — Design note:** Specifies the on-top functional family (e.g. translated tPBE / fully-translated ftPBE from standard published definitions, never fitted to the remainder dataset), real-space numerical quadrature grid (reusing or extending PHATPSY's deterministic grid machinery with `THREADS=1`), and how the classical Coulomb + kinetic + nuclear terms pair with the on-top exchange-correlation functional without double counting.
  - **Stage 4b — Implementation (gated on Jack's approval of Stage 4a):** Implements the MC-PDFT evaluation path on top of the converged localized VB wavefunction (`phatpsy/localized_vb.py`), exposed via YAML/Python/CLI.
- **Proposed acceptance criteria:**
  1. **Anti-Circularity & zero refitting:** Uses standard published functional definitions with zero parameters calibrated to the 207-entry remainder dataset or to experimental targets.
  2. **Block (a) null & dissociation limits:** Reproduces smooth, size-consistent dissociation curves on Block (a) diatomics (`H2`, `LiH`, `HF`, `N2`, `CO`, `NO`) without spin-symmetry breaking artifacts and without regressing baseline VB wavefunctions.
  3. **207-entry dataset & benchmark reporting:** Reports full performance across Blocks (a)–(e) (clearly distinguishing same-active-space comparisons from out-of-active-space total-correlation comparisons against external benchmarks in `phatpsy/benchmarks.py`), including the `EO -> TS1` barrier and `NO/Ni(100)` relative energetics.
  4. **Determinism & grid convergence:** Quadrature grid parameters are explicit recorded inputs; energies converge cleanly with grid refinement and reproduce across macOS Accelerate and Linux OpenBLAS (`AGENTS.md` §4 Rule 6).

---

### Stage 5 — PPP Track (`ROADMAP:243`)

- **Scope & governance:** Scoped per Jack's Dec 7 Ruling #2 after the Test 5 conjugated-$\pi$ probe (Block (e), PR #62, `2c1f959`) measured `35.43–39.85 mHa` (`17.72–19.93 mHa/pair`) on s-trans-1,3-butadiene and `58.59–64.78 mHa` (`19.53–21.59 mHa/pair`) on benzene (`> 95%` in `(B)`). **`ROADMAP:243` is in scope under this stage and remains unchecked (`[ ]`) until Stage 5 is completed.**
- **Channel targeted:** **`(B)` 1-RDM $\pi$-delocalization / resonance channel** on conjugated $\pi$ systems (with consistent treatment of $\pi$-space inter-site Coulomb and long-range exchange).
- **Two-PR structure (design first, then implementation):**
  - **Stage 5a — Design note (+ optional coordinate-scan measurement):**
    1. Defines the $\pi$-space effective Hamiltonian of PPP type per `ROADMAP:243`: on-site repulsion $U$, hopping/resonance terms $t$, and inter-site Coulomb terms $V$ extracted directly from exact one- and two-center integrals (`phatpsy/two_center_integrals.py`) rather than empirical Ohno or Mataga–Nishimoto parameterizations.
    2. Defines the screened long-range exchange beyond two centers, with range behavior calibrated strictly against exact two-center exchange as a function of $R$ (**internal targets only**, per `ROADMAP:243` and `AGENTS.md` §1 item 5).
    3. Specifies how the $\pi$-space effective Hamiltonian couples to the localized $\sigma$-framework / bond-local VB core without double counting.
    4. **Follow-on measurement (if needed by design):** If equilibrium Block (e) data alone cannot distinguish hopping decay vs $R$, Stage 5a includes a **bond-length-alternation (BLA) / Kekulé distortion scan** on butadiene and benzene measured via `tools/measure_correlation_remainder.py` against the same-basis PySCF CASSCF oracle before any model code lands.
  - **Stage 5b — Implementation (gated on Jack's approval of Stage 5a):** Implements the $\pi$-space PPP effective Hamiltonian and validates it on the conjugated test set.
- **Proposed acceptance criteria:**
  1. **Block (e) equilibrium accuracy:** Reduces the equilibrium $\pi$ remainder on `butadiene` (`CAS(4,4)` $\pi$) and `benzene` (`CAS(6,6)` $\pi$) in both `DZ` and `DZP` from `17.7–21.6 mHa/pair` toward the ruled `< 1.0 kcal/mol` (`1.5936 mHa`) per $\pi$ pair bar (any remaining residual reported honestly).
  2. **Symmetry & resonance:** Recovers $D_{6h}$ Kekulé-1 / Kekulé-2 equivalence on benzene (zero artificial symmetry breaking between equivalent Kekulé structures) and physical BLA energetics if the distortion scan is run.
  3. **Block (a) null no-regression gate:** Non-conjugated small molecules in Block (a) are unaffected (`<= 0.0531 mHa` unchanged).
  4. **Anti-Circularity:** Every $U$, $t$, $V$, and screening parameter is derived from exact integrals or calibrated solely against exact two-center exchange vs $R$ — never fitted to experimental $\pi \to \pi^*$ gaps or to the Block (e) remainder values.

---

## §3 Options Held on the Table (Not Excluded, Not Prioritized)

Per Jack's Dec 7 Ruling #3, the following options from the dynamic-correlation evaluation framework are **held on the table** for future plans. They are **not** in Stages 1–5 of this plan and are **not excluded** (exclusion is a ruling Jack has not made):

| Option | Status | Notes for Future Evaluation |
| :--- | :--- | :--- |
| **VBCI (orthogonal)** | Held | **Prototype prerequisite:** `H` in `DZ` is degenerate for a VBCI prototype because Thakkar `H` is a single $1s$ STO (`phatpsy/basis.py:581`). A non-degenerate prototype system (e.g. split-valence `H2` or a multi-zeta diatomic) is required before VBCI can be evaluated. |
| **Local NEVPT2 (DLPNO)** | Held | Intruder-free multireference PT2 alternative to pair-domain PT2; held pending Stage 3 experience. |
| **Local CASPT2 (PNO)** | Held | PNO-based multireference PT2; held pending Stage 3 experience. |
| **DFVB** | Held | Density-functional valence bond hybrid; held alongside the Stage 4 MC-PDFT parallel track. |
| **Canonical CASPT2** | Held | Non-local reference option; held due to scaling against the extended-systems goal. |
| **Transcorrelation** | Held | Similarity-transformed Hamiltonian with Jastrow factor; non-Hermitian machinery held for future study. |
| **DMC** | Held | Diffusion Monte Carlo; held primarily as an extended-systems benchmark rather than a routine solver. |
| **Legacy Phase 8 PBE kernel** | Held | Legacy-engine-only (`method: phatpsy_scf`); unevaluated against the four governing goals. |

---

## §4 Common Gates and Validation Discipline

Every stage in this plan is governed by the following standing rules (extending `docs/development/correlation-remainder-measurement-plan.md` §3 and `AGENTS.md` §1, §3, §4):

1. **Same basis, same active space:** Every same-active-space remainder evaluation compares the corrected localized VB energy against the identical-basis, identical-active-space reference (PySCF `mcscf.CASSCF` oracle on molecules; engine CASSCF with recorded cross-check bound on embedded slabs) — never against experiment. When a stage (such as Stage 3 with external virtuals or Stage 4 MC-PDFT) also captures out-of-active-space dynamic correlation, those numbers are reported in a separate column against external benchmarks (`phatpsy/benchmarks.py`) so the two regimes are never conflated.
2. **207-entry dataset validation & Block (a) no-regression gate:** Every implementation stage validates against `data/diagnostics/correlation_remainder.json` (`207` entries) with per-system acceptance bars and must preserve the Block (a) null (`< 1.0 kcal/mol` = `1.5936 mHa` on all 56 entries). `data/diagnostics/correlation_remainder.json` changes only via `tools/measure_correlation_remainder.py`; no stage re-measures Blocks (a)–(e) except as explicitly scoped in its design note.
3. **No silent approximations & Anti-Circularity Invariant:** No fitted parameters against the remainder dataset or experimental benchmarks (`AGENTS.md` §1 items 5–6). All cutoffs, domains, grids, and convergence tolerances are explicit, recorded run parameters (`AGENTS.md` §3 Rule 1).
4. **Docs-first & one PR per stage:** Every implementation stage starts with a design note reviewed before code lands. One branch and one pull request per stage; separate worktree; `THREADS=1` pinned for determinism; Jack merges after verification.
5. **Verification & CI gate:** Every PR must pass `./make_build_test.sh` (`THREADS=1` pinned, 0 failed, no existing test relaxed) and `.venv/bin/python tools/lint_docs.py` (0 issues). For any numerical stage, work is not complete until all three GitHub Actions workflows (CI, Benchmarks & Parity, Deploy Docs) are green on the pushed commit across macOS Accelerate and Linux OpenBLAS (`AGENTS.md` §4 Rule 6).
