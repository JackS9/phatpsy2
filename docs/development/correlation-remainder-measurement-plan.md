# Correlation-remainder measurement plan (ROADMAP:242)

**Status: Completed (2026-12-07). Base: master 0adf4cb. Executing PRs: Stage 1 (PR #56, 4a48dde); Stage 2 (PR #57, 1d75774); Stage 3 (PR #58, 661b076); Block (a) erratum (PR #59, b9e2c60); Stage 4 (PR #60, 07deacc); Stage 5 (PR #61, f4e80bc).**

**Addendum (2026-12-07):** Test 5 conjugated-π probe (Block (e), PR #62, 2c1f959).

## §0 Working rules

- The measurement is ΔE_corr = E_CASSCF − E_VB, same basis, same active space, VB at bond-local domains with variationally optimized orbitals. Spec: the remainder-measurement design note (Dec 4, 2026). Its definition, dataset, attribution, and thresholds are incorporated in §0–§4 below; if this plan and the design note disagree, stop and report.
- Guardrail (ROADMAP): the remainder is defined against a same-basis computational reference, never against experiment.
- No model is committed by this item. The measurement produces the dataset + a functional-form assessment. It builds no correction (no BOVB, VBCI, pair-domain PT2, or MC-PDFT code) and no PPP-type model (that is contingent on this item's findings, ROADMAP:243).
- The thresholds in §4 are inputs, not findings. They are ruled; the measurement reports against them, it does not re-derive them.
- One branch + one PR per stage (Stages 1–5 below). Each stage merges only when its gates (§3) are green. No stage starts before the previous one merges — the slab stage needs the molecular stages' validated machinery.
- Separate worktree; THREADS=1 pinned for determinism. Never touch the Phase 18 branch (`feat/no-ni100-stage3-restart-cas11-11`) or the Mac main checkout while the TS_tilt NEB runs. No re-running science beyond this plan's dataset.
- Docs-first: the plan is the spec; the dataset schema (field names, units, precision) is recorded in the Stage 1 PR before the first run; numerical shifts are tabulated, never absorbed.
- Data files under `data/diagnostics/` change only via the measurement tool (the repo's protected-paths rule — the tool is the ingest path).

## §1 The dataset

Four blocks, staged cheapest-first (Stages 1–4). Basis: DZ and DZP (DZP is the working basis; DZ the cheap check). R-grids: equilibrium + bond stretches (from equilibrium to dissociation; the exact grid is a run parameter recorded in the dataset). For every entry, record: E_VB, E_CASSCF, ΔE_corr, per-pair ε_IJ for both references, per-fragment decomposition rows, the active space, the basis, `seed_casci_energy`, `orbital_relaxation_lowering_ha`, the reference (oracle vs engine) and its uncertainty bound.

- Block (a) — small molecules (Stage 1): H2, LiH, HF, H2O, N2, CO, NO. Reference: PySCF `mcscf.CASSCF` (delocalized oracle; parity ≤ 3.1e-12 Ha on the masked plan's 10 systems; oracle tolerance 1e-8 Ha). Seeded from the VB active subspaces (`localized_vb.py:336`).
- Block (b) — molecular baselines (Stage 2): Systems 1–5 (N2, CO, NO, EO, AA — the baseline spec). EO→AA along the verified TS1 → biradical → TS2 path. Reference: PySCF oracle.
- Block (c) — weak pairs (Stage 3): He2, Ne2, H2···He, H2···Ne, Ar···HF, (H2O)2, (HF)2. Full R-curves (the env plan's R ∈ [1.8, 12.0] Bohr pattern). Reference: PySCF oracle. Reuses the env plan's exact mean-field/exchange R-curves (`data/diagnostics/env_terms_vs_exact.json`, `env_boundary_validation.json`).
- Block (d) — the slab (Stage 4): Ni bulk, Ni slab (Systems 6–7), NO/Ni(100) (the five verified minima + η² precursor). Reference: the engine's own CASSCF (same active space — CAS(11,11) for the NO/Ni pathway). Plus the small-system cross-check (PySCF vs engine CASSCF on N2 and NO) bounding the engine-vs-oracle difference; the bound is recorded in the dataset.

## §2 Stages

- Stage 1 — Attribution machinery + block (a). Build the per-pair attribution: (A) Nesbet ε_IJ extraction from the 2-RDMs (primary); (B) decomposition-tool rows via `decompose_total_energy` on both references' 1-RDMs (cross-check); (C) ablation on the largest pair(s) (cross-check). The ε_IJ extraction (which 2-RDM elements belong to a pair, and how ε_IJ is contracted) is specified in the stage's design note before any run — it is not improvised. Validate the machinery on block (a): the three attributions agree within the ruled 1 mHa (§4); the non-additive part is reported per system. Deliverable: the attribution code + block (a) dataset. Gate: §3.
- Stage 2 — Block (b). The molecular baselines + the EO→AA path remainder. Deliverable: block (b) dataset. Gate: §3.
- Stage 3 — Block (c). The weak pairs; the remainder vs R (the dispersion tail). Deliverable: block (c) dataset. Gate: §3.
- Stage 4 — Block (d). The slab; the engine-vs-oracle cross-check first, then the slab remainder. Deliverable: block (d) dataset. Gate: §3. (Staging note: block (d) runs after the molecular blocks — Lux's recommendation; approving this plan adopts the staging.)
- Stage 5 — Functional-form assessment + decision reading + closeout. The five tests (design note §4: extensivity, distance dependence, bond-order/charge dependence, additivity, conjugated-systems probe) and the §5 decision-table reading: which outcome the data shows, and what it means for the build order. Deliverable: the assessment document + the complete dataset + this plan marked Completed. Gate: §3.

## §3 Common gates (every stage)

- `make_build_test.sh` green, THREADS=1; lint 0; no existing test relaxed.
- Sum-rule residuals < 1e-10 Ha (per the decomposition tool); oracle parity ≤ 1e-8 Ha.
- The VB side at optimized orbitals (the seed-error separation — `seed_casci_energy` and `orbital_relaxation_lowering_ha` recorded per entry).
- Same basis / same active space recorded in the dataset and asserted by a test.
- Attribution cross-check agreement within the ruled 1 mHa (Stages 1 and 4 — where the machinery is built and where the reference changes).
- New code confined to `tools/` + `phatpsy/` measurement helpers + `tests/` + `data/diagnostics/` (the dataset). No engine (SCF/VB solver) changes; no CLI behavior changes; no Phase 18 files; no notebook work.
- One branch + one PR per stage; this plan header's executing-PRs list updated as each lands.

## §4 Rulings (do not re-pose)

- "Small" (null outcome): |ΔE_corr| < 1 kcal/mol per system (≈ 1.6 mHa); per pair for the slab. (Jack, Dec 4, 2026, 21:31 CST — adopted as proposed.)
- "Concentrated" (BOVB signal): the largest pair carries > 50% of the total remainder. (Jack, Dec 4, 2026, 21:31 CST.) Caveat: trivially true for single-pair systems (H2); the test bites on multi-pair systems.
- Attribution agreement: 1 mHa. (Jack, Dec 4, 2026, 21:31 CST.)
- The governing goals (Jack, Dec 4, 2026): localization, interpretability, scalability, applicability to localized phenomena in extended systems. All correction options stay on the table; this measurement commits to none of them.
- The staging (slab as Stage 4, after the molecular blocks) reflects Lux's recommendation; approving this plan adopts it.

## §5 Exclusions

- No correction built: no BOVB, VBCI, pair-domain PT2, or MC-PDFT code.
- No PPP-type model (contingent on this item's findings — ROADMAP:243).
- No re-running science beyond this plan's dataset; no Phase 18; no notebook work; no CLI changes.
- No model committed by the assessment: the assessment reports which outcome the data shows and what it means for the build order; it does not select a correction (Jack rules the build order from the assessment).
