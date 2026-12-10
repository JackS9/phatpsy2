# Dynamic-Correlation Build Plan (ROADMAP:244)

**Status: Active — Revised (2026-12-10, post-Stage-3d & OO-MC-PDFT Step B reassessment). Base: master `2c1f959` (initial plan PR #63, `7d52574`; Dec 8 revision PR #66, `9cc6917`). Completed stages: Stage 0 (PR #63, `7d52574`); Stage 1 (PR #65, `2ef1d62`); Stage 2a (PR #67, `583fbac`); Stage 2b (PR #68, `ffc4f21`); Stage 3a (PR #69, `a799b38`); Stage 3b (PR #70, `f8853f8`); Stage 3c design note (PR #73, `a472a55`); Stage 3c implementation (PR #76, `56935d9`); Stage 3d ref-rise guard scan (PR #78, `cfaa020`); OO-MC-PDFT design note (PR #74, `f4d2c62`), Step A gradient (PR #75, `58c9791`), and Step B optimizer (PR #77, `150c42d`). Executing PRs: Stage 4/5 SD-BOVB & PPP reassessment design note (`docs/sd-bovb-ppp-reassessment-design-note`).**

**Companion Records:**
- Correlation-remainder measurement plan: `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`; completed 2026-12-07)
- Correlation-remainder functional-form assessment: `docs/development/correlation-remainder-assessment.md` (PR #61, `f4e80bc`; Test 5 addendum PR #62, `2c1f959`; Stage 1 Test 3 addendum PR #65, `2ef1d62`)
- Locked measurement dataset: `data/diagnostics/correlation_remainder.json` (`207` entries, `blocks: ["a", "b", "c", "d", "e"]`, `schema_version: "1.0"`, `threads_pinned: 1`)
- Stage 1 breathing-leg dataset & design note: `data/diagnostics/bovb_breathing_leg.json` (`18` entries, PR #65, `2ef1d62`) and `docs/development/bovb-breathing-leg-design-note.md`

---

## §0 Governance and Jack's Dec 8, 2026 Ruling

This document is the **plan of record** for the dynamic-correlation build path in PHATPSY 2.0. It defines stages, measurement gates, and proposed acceptance criteria; **it builds no correction and commits no model implementation**. Each implementation stage executes in its own branch and pull request under a dedicated prompt after this plan lands and Jack signs off on the stage.

### Cited Ruling (Jack, Dec 8, 2026 — Supersedes Dec 7 Build Order)

Following the completed Stage 1 BOVB breathing-leg measurement (PR #65, `2ef1d62`), Jack ruled on Dec 8, 2026 to supersede item 1 (build order) of the Dec 7 ruling below. Items 2–4 of the Dec 7 ruling stand as amended by items 4–6:

1. **MC-PDFT moves to the top of the list (Stage 2, head track).** Strict intra-domain L-BOVB breathing did not deliver what was hoped in Stage 1 (`0.1%–17.0%` coverage on Block (b) `EO`/`TS1`/`BIRAD`/`AA`, `EO -> TS1` barrier gap left at `-5.25` `DZ` / `-4.00 kcal/mol` `DZP` against the `< 2.0 kcal/mol` bar; `NO_mol_tilted_S3` `8.3%`). MC-PDFT is now the head track.
2. **Pair-domain PT2 runs in parallel (Stage 3).** It targets the `(A)` channel while MC-PDFT addresses the `(B)`-dominated remainder; its design work is the long pole and starts alongside, not after, MC-PDFT.
3. **SD-BOVB moves down the list (Stage 4).** BOVB is not dropped — `TS2` (`33.5%` `DZ` / `54.8%` `DZP`) and `butadiene` showed real dynamic breathing — but any future BOVB stage is the relaxed-domain variant (SD-BOVB / relaxed spectator domains), gated on the post-MC-PDFT reassessment (item 5), and must pass the same bars strict L-BOVB failed.
4. **Everything stays in play for now.** VBCI, local NEVPT2 (DLPNO), local CASPT2 (PNO), DFVB, canonical CASPT2, transcorrelation, DMC, and the legacy Phase 8 PBE correlation kernel remain neither excluded nor prioritized.
5. **Reassess after MC-PDFT (explicit plan gate).** When the MC-PDFT stage lands, Jack reassesses the order before the SD-BOVB (Stage 4) or PPP (Stage 5) stages proceed.
6. **PPP integration question is open (`ROADMAP:243`, Stage 5 parked).** How the PPP-type $\pi$-space Hamiltonian integrates with the localized VB core is not yet clear (Jack, Dec 8, 2026). The PPP track stays in scope but parked; its design note must answer the coupling question before any implementation. `ROADMAP:243` is **not** marked complete.

### Prior Cited Ruling (Jack, Dec 7, 2026 — Standing Items 2–4; Item 1 Superseded)

- ~~1. **Build order (Dec 7, superseded Dec 8):** BOVB first → pair-domain PT2 as the destination, MC-PDFT in parallel.~~ *(Superseded by Dec 8 Ruling items 1–3 above.)*
- 2. **PPP in scope (standing, amended Dec 8 item 6):** `ROADMAP:243` (the PPP-type nonlocal $\pi$ model) remains scoped as Stage 5 (triggered by Test 5 probe PR #62, `2c1f959`), parked pending the post-MC-PDFT reassessment and resolution of the VB-core coupling question; `ROADMAP:243` is **not** marked complete.
- 3. **Held options remain on the table (standing, reaffirmed Dec 8 item 4):** VBCI (held), local NEVPT2 (DLPNO), local CASPT2 (PNO), DFVB, canonical CASPT2, transcorrelation, DMC, and the legacy Phase 8 PBE correlation kernel are **neither excluded nor prioritized**.
- 4. **Governing goals unchanged (Jack, Dec 4, 2026 — standing):** Localization, interpretability, scalability, and applicability to localized phenomena in extended systems. Parameters are acceptable if somewhat universal (e.g. $Z$-dependent), subject to the Anti-Circularity Invariant (`AGENTS.md` §1 item 5).

### Ruled Thresholds (Jack, Dec 4, 2026, 21:31 CST — Inputs, Not Findings)

Carried forward unchanged from `docs/development/correlation-remainder-measurement-plan.md` §4:

- **Small (null bar):** $|\Delta E_{\text{corr}}| < 1.0\text{ kcal/mol} \approx 1.5936\text{ mHa}$ per system for molecular blocks (a)–(c) and per $\pi$ pair / per active group as specified, and **per pair** for slab block (d).
- **Concentrated:** Largest pair carries $> 50\%$ (`0.50`) of the `(A)` 2-RDM magnitude (`largest_pair_fraction`).
- **Attribution agreement:** $\le 1.0\text{ mHa}$ closure between the `(A)` 2-RDM Nesbet extraction, `(B)` 1-RDM `decompose_total_energy` rows, and `(C)` largest-pair ablation.

!!! note "Attribution Boundary"
    Only the six items under **Cited Ruling (Jack, Dec 8, 2026)**, the standing items 2–4 of **Prior Cited Ruling (Jack, Dec 7, 2026)**, and the three **Ruled Thresholds (Jack, Dec 4, 2026)** above are rulings by Jack. Everything else in this revised plan — the stage renumbering (Stages 2–5), gate wording, and carried-over acceptance criteria — is **this plan's proposal** for Jack's review and approval at this revision PR.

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

- **`(B)` channel (`delta_1rdm_ha`):** One-body orbital-domain relaxation / delocalization penalty imposed by strict bond-local domains. Stage 1 (PR #65, `2ef1d62`) established that on `EO -> AA` and well-sampled `NO_mol_tilted_S3`, this penalty arises primarily from **inter-domain orbital delocalization**, not intra-domain breathing.
- **`(A)` channel ($\sum_{I \le J} \Delta \varepsilon_{IJ} + \Delta E_{\text{nonadd}}$):** Two-body 2-RDM pair-correlation difference inside the active space (pair-additive to $\le 0.67\text{ mHa}$ on molecules and $\le 1.81\text{ mHa}$ on the slab).
- **Out-of-active-space dynamic correlation:** Absent from both sides of the same-active-space remainder (hence no $R^{-6}$ tail in Block (c)); enters when comparing against external benchmarks or full-space references.

**Plan rule:** Every stage below explicitly declares which channel(s) it targets. Any stage targeting `(A)` only (**Stage 3 — Pair-domain PT2**) states that limitation plainly and **must be paired with MC-PDFT or relaxed orbital domains** wherever `(B)` dominates. No stage may claim to eliminate the total remainder while addressing only one channel.

### Stage Renumbering Map (Dec 7 Plan → Dec 8 Revision)

To preserve traceability for citations in PR #63 and PR #65:

| Old Stage (PR #63) | New Stage (Dec 8 Revision) | Track | Status / Scheduling |
| :---: | :---: | :--- | :--- |
| **Stage 0** | **Stage 0** | Close-out & plan landing | **Completed** (PR #63, `7d52574`) |
| **Stage 1** | **Stage 1** | BOVB breathing-leg measurement | **Completed** (PR #65, `2ef1d62`) |
| **Stage 4** | **Stage 2** | **MC-PDFT (head track)** | **Next — head of list** (2a design note → 2b impl) |
| **Stage 3** | **Stage 3** | **Pair-domain PT2 (parallel track)** | **Parallel with Stage 2** (3a design note → 3b impl) |
| **Stage 2** | **Stage 4** | **SD-BOVB (relaxed-domain variant)** | **Moved down — gated on post-MC-PDFT reassessment** |
| **Stage 5** | **Stage 5** | **PPP track (`ROADMAP:243`)** | **Parked — open integration question + reassessment gate** |

### Revised Stage Overview

| Stage | Track | Channel(s) Targeted | Interpretability Mode | Depends On / Gate |
| :---: | :--- | :--- | :--- | :--- |
| **0** | Close-out & plan landing | None (docs-only) | — | **Completed** (PR #63, `7d52574`) |
| **1** | BOVB breathing-leg measurement | Measured `(B)` + ionic-weight leg (Test 3) | Diagnostic / structural | **Completed** (PR #65, `2ef1d62`) |
| **2** | **MC-PDFT (head track)** | Combined `(A)+(B)` + out-of-active-space dynamic correlation | **Spatial** (on-top ratio maps — *not* per-pair structural) | Stage 1 (**next**; 2a design → 2b impl) |
| **3** | **Pair-domain PT2 (parallel)** | **`(A)`** 2-RDM pair correlation *(paired with MC-PDFT / relaxed orbital domains where `(B)` dominates)* | Structural (Nesbet per-pair $\Delta \varepsilon_{IJ}^{\text{PT2}}$) | **Parallel with Stage 2** (3a design → 3b impl) |
| **—** | **Post-MC-PDFT Reassessment Gate** | Order review (Jack, Dec 8 Ruling #5) | Governance gate | **Stage 2 landing** — gates Stages 4 and 5 |
| **4** | **SD-BOVB (moved down)** | **`(B)`** relaxed-domain orbital relaxation + covalent/ionic `(A)` coupling | Structural (VB structures + breathing orbitals) | **Post-MC-PDFT reassessment + Jack's sign-off** |
| **5** | **PPP track (`ROADMAP:243`, parked)** | **`(B)`** nonlocal $\pi$ delocalization / resonance (conjugated systems) | Structural ($\pi$-space site/bond Hamiltonian) | **Post-MC-PDFT reassessment + VB-core coupling answer in 5a** |

---

## §2 Stages, Gates, and Acceptance Criteria

### Stage 0 — PR #62 Close-Out and Plan Landing *(COMPLETED — PR #63, `7d52574`)*

Completed in PR #63 (`7d52574`): landed the initial plan of record, recorded PR #62 merge SHA `2c1f959` on `docs/development/correlation-remainder-measurement-plan.md`, updated `ROADMAP:242`/`243`, added `ROADMAP:244`, and confirmed removal of `/tmp/phatpsy-corr-rem-pi-probe`.

---

### Stage 1 — BOVB Breathing-Leg Measurement *(COMPLETED — PR #65, `2ef1d62`)*

Completed in PR #65 (`2ef1d62`), with zero BOVB solver code added and the frozen 207-entry dataset untouched. Design note: `docs/development/bovb-breathing-leg-design-note.md`; dataset: `data/diagnostics/bovb_breathing_leg.json` (`18` entries, `THREADS=1`); assessment addendum: `docs/development/correlation-remainder-assessment.md` (Test 3 and decision-table row 2).

- **Verified measurement quality (`18/18`):** All 18 entries strictly converged (`vb_converged=True`, max `|g_proj| = 9.98e-07`), exact reused geometries (`0.0 Bohr` drift), PySCF oracle parity `<= 1.41e-11 Ha` on all 14 molecular entries, engine cross-check bound `1.478e-12 Ha` preserved on all 4 Block (d) entries, per-configuration `(B)+(A)` closure `<= 6.90e-12 Ha`, and remainder attribution residual `<= 0.333 mHa`.
- **Measured ionic weights (Löwdin within-mask Pipek–Mezey orthonormal):** `NO/Ni` `0.9638–0.9981`; `benzene` `0.7437–0.7587`; `butadiene` `0.5205–0.5376`; `EO` `0.5941–0.6211`, dipping to `0.4020–0.4340` at the diradicaloid `TS1`/`BIRAD` points.
- **Measured L-BOVB coverage (strict intra-domain breathing):**
  - **Block (b) `EO -> AA` (`W_samp = 0.905–0.973`):** `0.1%–17.0%` on `EO`, `TS1`, `BIRAD`, and `AA`; `33.5%` (`DZ`) / `54.8%` (`DZP`) on polar H-shift `TS2`. On the `EO -> TS1` barrier, breathing shifts the `-6.668` (`DZ`) / `-7.130 kcal/mol` (`DZP`) understatement by `+1.418` (`DZ`) / `+3.128 kcal/mol` (`DZP`), leaving **`-5.251 kcal/mol` (`DZ`)** and **`-4.002 kcal/mol` (`DZP`)** — short of the `< 2.0 kcal/mol` bar.
  - **Block (d) `NO_mol_tilted_S3` (`W_samp = 0.9472`):** `3.0598 mHa` (`8.3%` of `36.71 mHa`).
  - **Truncation & dynamic-relaxation caveats (not coverage achievements):** On multiconfigurational slab points (`NO_eta2_precursor`, `N_hollow_O_bridge`, `N_bridge_O_hollow`; `W_samp = 0.385–0.709`, `E_sub(α*)` still `+43.6` to `+68.0 mHa` above full $E_{\text{VB}}$) and `benzene` (`W_samp = 0.325–0.329`, `+371.7–375.0 mHa` above full $E_{\text{VB}}$), the large apparent lowerings reflect dynamic relaxation of a truncated 20-determinant subspace rather than full-space `(B)` closure. On well-sampled `butadiene` (`W_samp = 0.947–0.951`), the lowering (`43.31`/`51.43 mHa`, dropping `16.48`/`22.04 mHa` below full $E_{\text{VB}}$) reflects dynamic $\sigma$–$\pi$ / radial breathing outside `CAS(4,4)` rather than inter-bond $\pi$ delocalization.
- **Outcome:** Strict intra-domain L-BOVB did not close the inter-domain spectator-delocalization `(B)` remainder on `EO -> AA` or `NO_mol_tilted_S3`, prompting Jack's Dec 8 ruling reordering Stages 2–5 below.

---

### Stage 2 — MC-PDFT *(Head Track — Was Stage 4)*

- **Scheduling:** Head of list per Jack's Dec 8 Ruling #1. Runs in parallel with Stage 3 (pair-domain PT2). Landing Stage 2 triggers the **post-MC-PDFT reassessment gate** (Dec 8 Ruling #5) before Stages 4 or 5 proceed.
- **Channel targeted:** Combined `(A)+(B)` and out-of-active-space dynamic correlation via an on-top pair-density functional evaluated from the localized VB wavefunction's 1-RDM and on-top 2-RDM $\Pi(\mathbf{r})$.
- **Stage 1 reporting context:** Stage 1 established that the dominant `(B)` remainder on `EO -> AA` and `NO_mol_tilted_S3` is inter-domain delocalization, leaving the `EO -> TS1` barrier understatement at `-6.668` / `-7.130 kcal/mol` (baseline VB) and `-5.251` / `-4.002 kcal/mol` (after strict L-BOVB). MC-PDFT reports directly against these standing points alongside the full 207-entry dataset.
- **Interpretability (stated plainly):** MC-PDFT's interpretability is **spatial** — through real-space on-top pair-density ratio maps $R(\mathbf{r}) = 4\Pi(\mathbf{r}) / \rho(\mathbf{r})^2$ and local correlation-energy densities — **not** structural per-pair Nesbet decomposition. This plan does not claim per-pair structural attribution for MC-PDFT.
- **Two-PR structure (design first, then implementation):**
  - **Stage 2a — Design note:** Specifies the on-top functional family (e.g. translated tPBE / fully-translated ftPBE from standard published definitions, never fitted to the remainder dataset), real-space numerical quadrature grid (reusing or extending PHATPSY's deterministic grid machinery with `THREADS=1`), and how the classical Coulomb + kinetic + nuclear terms pair with the on-top exchange-correlation functional without double counting.
  - **Stage 2b — Implementation (gated on Jack's approval of Stage 2a):** Implements the MC-PDFT evaluation path on top of the converged localized VB wavefunction (`phatpsy/localized_vb.py`), exposed via YAML/Python/CLI.
- **Proposed acceptance criteria (carried over from PR #63):**
  1. **Anti-Circularity & zero refitting:** Uses standard published functional definitions with zero parameters calibrated to the 207-entry remainder dataset or to experimental targets.
  2. **Block (a) null & dissociation limits:** Reproduces smooth, size-consistent dissociation curves on Block (a) diatomics (`H2`, `LiH`, `HF`, `N2`, `CO`, `NO`) without spin-symmetry breaking artifacts and without regressing baseline VB wavefunctions.
  3. **207-entry dataset & benchmark reporting:** Reports full performance across Blocks (a)–(e) (clearly distinguishing same-active-space comparisons from out-of-active-space total-correlation comparisons against external benchmarks in `phatpsy/benchmarks.py`), including the `EO -> TS1` barrier and `NO/Ni(100)` relative energetics.
  4. **Determinism & grid convergence:** Quadrature grid parameters are explicit recorded inputs; energies converge cleanly with grid refinement and reproduce across macOS Accelerate and Linux OpenBLAS (`AGENTS.md` §4 Rule 6).

---

### Stage 3 — Pair-Domain PT2 *(Parallel Track — Stays Stage 3)*

- **Scheduling:** Runs **in parallel** with Stage 2 (MC-PDFT) per Jack's Dec 8 Ruling #2 — design work starts alongside MC-PDFT, not after it.
- **Channel targeted:** **`(A)` 2-RDM pair correlation only.** Per §1 `(A)/(B)` channel discipline, pair-domain PT2 addresses the pair-additive 2-RDM correlation channel ($\sum \Delta \varepsilon_{IJ}$) and **must be paired with MC-PDFT or relaxed orbital domains** wherever `(B)` dominates (Blocks (b), (d), and (e)). It does not claim to eliminate `(B)` orbital-delocalization errors by itself.
- **Two-PR structure (design first, then implementation):**
  - **Stage 3a — Design note (no production code):** Specifies the PHATPSY-native formulation:
    1. Pair list generated directly from the localized VB structure (bonded pairs and active/near-pair interfaces, aligned with the near-linear pair list philosophy in `ROADMAP.md`).
    2. Chemically-defined local excitation/virtual domains per pair (no black-box PNO truncation thresholds hidden from the user; domain definitions are explicit, recorded run parameters).
    3. Integral evaluation restricted to exact 1c/2c integrals (`phatpsy/two_center_integrals.py`, `phatpsy/multicenter_integrals.py`) with environment spectators handled through `phatpsy/embedding.py`.
    4. Nesbet-style per-pair energy decomposition $\Delta E^{\text{PT2}} = \sum_{I \le J} \Delta \varepsilon_{IJ}^{\text{PT2}}$ directly comparable to `extract_nesbet_pair_energies` in `phatpsy/correlation_remainder.py`.
    5. Intruder-state protection (e.g. Dyall-like / zeroth-order Hamiltonian choice, explicitly documented — no silent level shifts) and size-consistency verification.
  - **Stage 3b — Implementation (gated on Jack's approval of Stage 3a):** Implements the pair-domain PT2 module, YAML/Python/CLI exposure, and full validation against the 207-entry dataset.
- **Proposed acceptance criteria (carried over from PR #63):**
  1. **Block (a) null no-regression gate:** All 56 Block (a) entries remain `< 1.0 kcal/mol` (`1.5936 mHa`) in same-active-space validation and show physical, size-consistent dynamic correlation recovery when virtual orbitals outside the active space are included.
  2. **`(A)` channel recovery:** On multi-pair systems (Blocks (b), (c) overlap, and (d)), reduces the `(A)` 2-RDM pair remainder monotonically with domain expansion and agrees with the Nesbet pair decomposition on pair ordering.
  3. **Block (c) weak pairs:** Preserves clean short-range overlap behavior and introduces no unphysical long-range artifacts; any out-of-active-space dispersion contribution is reported separately from the same-active-space remainder.
  4. **Block (d) `NO/Ni4/Ni9(100)` (paired with `(B)` relaxation / Stage 2):** Drives the combined `Ni_k_NO` per-pair remainder toward the ruled `1.0 kcal/mol/pair` (`1.5936 mHa`) bar while preserving `Ni_bulk`/`Ni_slab` null (`0.0000 mHa`) and keeping `Ni–Ni` inter-group terms small and scalable.
  5. **Interpretability:** Returns explicit per-pair $\Delta \varepsilon_{IJ}^{\text{PT2}}$ tables mapped onto the VB bond/pair structure.

---

### Post-MC-PDFT Reassessment Gate *(Explicit Plan Gate — Jack, Dec 8 Ruling #5)*

!!! warning "Mandatory Reassessment Gate Before Stages 4 and 5"
    When Stage 2 (MC-PDFT) lands, **Jack reassesses the remaining build order** before either Stage 4 (SD-BOVB) or Stage 5 (PPP) proceeds. Neither Stage 4 nor Stage 5 may begin implementation prior to that reassessment and Jack's explicit sign-off.

---

### Stage 4 — SD-BOVB *(Moved Down — Was Stage 2; Gated on Post-MC-PDFT Reassessment)*

- **Entry gate:** Post-MC-PDFT reassessment (Dec 8 Ruling #5) + Jack's explicit sign-off.
- **Scope (revised after Stage 1):** Stage 1 (PR #65, `2ef1d62`) demonstrated that strict intra-domain L-BOVB breathing is insufficient on `EO -> AA` (`0.1%–17.0%` coverage on non-TS2 points; `-5.25`/`-4.00 kcal/mol` residual `EO -> TS1` barrier gap) and `NO_mol_tilted_S3` (`8.3%`), while showing real dynamic breathing on `TS2` (`33.5%`/`54.8%`) and `butadiene`. Per Jack's Dec 8 Ruling #3, BOVB is not dropped, but any future BOVB stage targets the **relaxed-domain variant (SD-BOVB / relaxed spectator domains)** rather than strict L-BOVB. Design note first (specifying spectator-domain relaxation vs active localization, non-orthogonal matrix elements via Löwdin cofactors or exact 1c/2c/multicenter integrals, and stationarity conditions), followed by implementation if approved.
- **Channel targeted:** **`(B)` 1-RDM orbital-domain relaxation** (via relaxed spectator domains + breathing orbitals) and covalent/ionic coupling in `(A)`.
- **Proposed acceptance criteria (conditional — the same bars strict L-BOVB failed, carried over from PR #63):**
  1. **Block (a) null no-regression gate:** All 56 Block (a) entries remain below the ruled `1.0 kcal/mol` (`1.5936 mHa`) bar, with max $|\Delta E_{\text{corr}}| \le 0.10\text{ mHa}$ (no regression from `0.0531 mHa`).
  2. **Block (b) `EO -> AA` path:** Substantially reduces the `(B)`-dominated remainder (`14.3–31.0 mHa` baseline) and narrows the `EO -> TS1` barrier understatement (`-6.67` `DZ` / `-7.13 kcal/mol` `DZP` baseline) toward `< 2.0 kcal/mol` against same-basis `CASSCF(4,4)`.
  3. **Block (d) `NO/Ni4/Ni9(100)`:** Reduces the `Ni_k_NO` intra-group remainder (`33.5–40.2 mHa` relaxed baseline) while keeping `Ni_bulk`/`Ni_slab` at `0.0000 mHa` and preserving the relative-energy ordering of the four relaxed minima.
  4. **Variational & numerical invariants:** Energies remain strictly variational, converge deterministically under `THREADS=1`, and satisfy virial and translational/rotational invariance checks (`AGENTS.md` §1 item 2).
  5. **No silent approximations & Anti-Circularity:** Zero fitted parameters; all orbital domains and structure lists are explicit, recorded inputs.

---

### Stage 5 — PPP Track (`ROADMAP:243`, Parked)

- **Scope & governance:** Remains in scope per Jack's Dec 7 Ruling #2 (triggered by Test 5 probe PR #62, `2c1f959`: `35.43–39.85 mHa` on `butadiene`, `58.59–64.78 mHa` on `benzene`, `> 95%` in `(B)`), **parked** per Jack's Dec 8 Rulings #5–#6 pending the post-MC-PDFT reassessment and resolution of the open VB-core integration question. **`ROADMAP:243` remains unchecked (`[ ]`) until Stage 5 is completed.**
- **Open integration question (Jack, Dec 8 Ruling #6):** How the PPP-type $\pi$-space effective Hamiltonian couples to the localized VB $\sigma$-core without double counting is not yet clear. **Stage 5a's design note must answer this coupling question explicitly before any implementation can be approved.**
- **Channel targeted:** **`(B)` 1-RDM $\pi$-delocalization / resonance channel** on conjugated $\pi$ systems (with consistent treatment of $\pi$-space inter-site Coulomb and long-range exchange).
- **Two-PR structure (design first, then implementation — gated on post-MC-PDFT reassessment):**
  - **Stage 5a — Design note (+ optional coordinate-scan measurement):**
    1. Answers the open coupling question: specifies cleanly how the $\pi$-space effective Hamiltonian integrates with the localized $\sigma$-framework / bond-local VB core without double counting.
    2. Defines the $\pi$-space effective Hamiltonian of PPP type per `ROADMAP:243`: on-site repulsion $U$, hopping/resonance terms $t$, and inter-site Coulomb terms $V$ extracted directly from exact one- and two-center integrals (`phatpsy/two_center_integrals.py`) rather than empirical Ohno or Mataga–Nishimoto parameterizations.
    3. Defines the screened long-range exchange beyond two centers, with range behavior calibrated strictly against exact two-center exchange as a function of $R$ (**internal targets only**, per `ROADMAP:243` and `AGENTS.md` §1 item 5).
    4. **Follow-on measurement (if needed by design):** If equilibrium Block (e) data alone cannot distinguish hopping decay vs $R$, Stage 5a includes a **bond-length-alternation (BLA) / Kekulé distortion scan** on `butadiene` and `benzene` measured via `tools/measure_correlation_remainder.py` against the same-basis PySCF CASSCF oracle before any model code lands.
  - **Stage 5b — Implementation (gated on Jack's approval of Stage 5a):** Implements the $\pi$-space PPP effective Hamiltonian and validates it on the conjugated test set.
- **Proposed acceptance criteria (carried over from PR #63):**
  1. **Block (e) equilibrium accuracy:** Reduces the equilibrium $\pi$ remainder on `butadiene` (`CAS(4,4)` $\pi$) and `benzene` (`CAS(6,6)` $\pi$) in both `DZ` and `DZP` from `17.7–21.6 mHa/pair` toward the ruled `< 1.0 kcal/mol` (`1.5936 mHa`) per $\pi$ pair bar (any remaining residual reported honestly).
  2. **Symmetry & resonance:** Recovers $D_{6h}$ Kekulé-1 / Kekulé-2 equivalence on `benzene` (zero artificial symmetry breaking between equivalent Kekulé structures) and physical BLA energetics if the distortion scan is run.
  3. **Block (a) null no-regression gate:** Non-conjugated small molecules in Block (a) are unaffected (`<= 0.0531 mHa` unchanged).
  4. **Anti-Circularity:** Every $U$, $t$, $V$, and screening parameter is derived from exact integrals or calibrated solely against exact two-center exchange vs $R$ — never fitted to experimental $\pi \to \pi^*$ gaps or to the Block (e) remainder values.

---

## §3 Options Held on the Table (Not Excluded, Not Prioritized)

Per Jack's Dec 7 Ruling #3 and Dec 8 Ruling #4 ("everything stays in play for now"), the following options from the dynamic-correlation evaluation framework remain **held on the table** for future plans. They are **not** in Stages 2–5 of this plan and are **not excluded** (exclusion is a ruling Jack has not made):

| Option | Status | Notes for Future Evaluation |
| :--- | :--- | :--- |
| **VBCI (orthogonal)** | Held | **Prototype prerequisite:** `H` in `DZ` is degenerate for a VBCI prototype because Thakkar `H` is a single $1s$ STO (`phatpsy/basis.py:581`). A non-degenerate prototype system (e.g. split-valence `H2` or a multi-zeta diatomic) is required before VBCI can be evaluated. |
| **Local NEVPT2 (DLPNO)** | Held | Intruder-free multireference PT2 alternative to pair-domain PT2; held pending Stage 3 experience. |
| **Local CASPT2 (PNO)** | Held | PNO-based multireference PT2; held pending Stage 3 experience. |
| **DFVB** | Held | Density-functional valence bond hybrid; held alongside the Stage 2 MC-PDFT head track. |
| **Canonical CASPT2** | Held | Non-local reference option; held due to scaling against the extended-systems goal. |
| **Transcorrelation** | Held | Similarity-transformed Hamiltonian with Jastrow factor; non-Hermitian machinery held for future study. |
| **DMC** | Held | Diffusion Monte Carlo; held primarily as an extended-systems benchmark rather than a routine solver. |
| **Legacy Phase 8 PBE kernel** | Held | Legacy-engine-only (`method: phatpsy_scf`); unevaluated against the four governing goals. |

---

## §4 Common Gates and Validation Discipline

Every stage in this plan is governed by the following standing rules (extending `docs/development/correlation-remainder-measurement-plan.md` §3 and `AGENTS.md` §1, §3, §4):

1. **Same basis, same active space:** Every same-active-space remainder evaluation compares the corrected localized VB energy against the identical-basis, identical-active-space reference (PySCF `mcscf.CASSCF` oracle on molecules; engine CASSCF with recorded cross-check bound on embedded slabs) — never against experiment. When a stage (such as Stage 2 MC-PDFT or Stage 3 with external virtuals) also captures out-of-active-space dynamic correlation, those numbers are reported in a separate column against external benchmarks (`phatpsy/benchmarks.py`) so the two regimes are never conflated.
2. **207-entry dataset validation & Block (a) no-regression gate:** Every implementation stage validates against `data/diagnostics/correlation_remainder.json` (`207` entries) with per-system acceptance bars and must preserve the Block (a) null (`< 1.0 kcal/mol` = `1.5936 mHa` on all 56 entries). `data/diagnostics/correlation_remainder.json` changes only via `tools/measure_correlation_remainder.py`; no stage re-measures Blocks (a)–(e) except as explicitly scoped in its design note.
3. **No silent approximations & Anti-Circularity Invariant:** No fitted parameters against the remainder dataset or experimental benchmarks (`AGENTS.md` §1 items 5–6). All cutoffs, domains, grids, and convergence tolerances are explicit, recorded run parameters (`AGENTS.md` §3 Rule 1).
4. **Docs-first & one PR per stage:** Every implementation stage starts with a design note reviewed before code lands. One branch and one pull request per stage; separate worktree; `THREADS=1` pinned for determinism; Jack merges after verification.
5. **Verification & CI gate:** Every PR must pass `./make_build_test.sh` (`THREADS=1` pinned, 0 failed, no existing test relaxed) and `.venv/bin/python tools/lint_docs.py` (0 issues). For any numerical stage, work is not complete until all three GitHub Actions workflows (CI, Benchmarks & Parity, Deploy Docs) are green on the pushed commit across macOS Accelerate and Linux OpenBLAS (`AGENTS.md` §4 Rule 6).
