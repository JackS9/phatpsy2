# Notebook Refresh Plan

**Status:** COMPLETED (2026-12-04) — approved by Jack Dec 3, 2026; all six stages executed. Plan of record
for the notebook refresh; prompts and briefs stay in the goal files stash; only
the plan artifact lives in the repo (house pattern, `AGENTS.md`).

**Executing PRs:** Plan of record PR #39 (`c5b7576`); Stage 1 PR #40 (`e50adab`); Stage 2 PR #41 (`a88bb23`); Stage 3 PR #42 (`6b5ea84`); Stage 4 PR #43 (`3c1b552`); Stage 5 PR #44 (`d78bc99`); Stage 6 PR #45 (merge SHA pending — one-line touch-up after merge).

## §0. Preconditions and sequencing

- **Precondition satisfied Dec 3, 2026: the env-model plan's Stage 5 landed on
  master (merged as `3d4aef6`, PR #36).** Base for every stage branch is the
  then-current master after the env plan closed. The notebooks are refreshed
  against the final env-plan machinery, including the Stage 5 virial record.
- **Separate worktree, one branch + one PR per stage. Jack merges each after Lux
  verifies from pushed bytes.** The Mac main checkout is reserved for science runs
  (TS_tilt NEB still in flight on `feat/no-ni100-stage3-restart-cas11-11`).
- **Never touch the Phase 18 branch or its data.** Notebooks 07/10 changes are
  prose + re-runs against master only; no Phase 18 JSON, no re-running science.
- **Execution environment:** notebooks run on the Mac (they need the built Fortran
  core). `THREADS=1` pinned for determinism. Recorded outputs must come from a
  fresh top-to-bottom execution (`jupyter nbconvert --execute`), never hand-edited.
- **Notebook conventions (Jack, Dec 3):**
  - **Pre-baked results for long calculations.** A long-running cell's result is
    stashed as a committed JSON (under `data/diagnostics/`, the established home
    for committed reports) and loaded by default; the notebook offers a re-run
    option (a flag in the notebook) that recomputes it live. The committed
    notebook's recorded outputs come from a full execution with re-run enabled
    (the stage's verification run); day-to-day execution uses the stash. A
    fresh full re-run must reproduce the stashed results to the committed
    values — a mismatch is a deviation, never silently absorbed.
  - **Visualizations in-line by default.** Plots render in-line; interactive
    displays (the Three.js viewer) render in-line by default and offer an
    explicit option to show in the browser.
  - **All file paths are based on the repo root.** Every notebook opens with
    the same root-anchor cell (the walkthrough already has it: walk up from
    the working directory until a directory containing `phatpsy/` and
    `examples/` is found, set `REPO_ROOT`, put it on `sys.path`) and builds
    every file path from `REPO_ROOT`. No path is relative to the notebook's
    own directory or to the current working directory — so a notebook works
    whether it is run from the repo root, from `notebooks/`, or from a
    personal folder.
  - **Modified notebooks live in a personal folder, never in place.** The
    README (Stage 6) advises users to save any modified copy under
    `notebooks/personal/` (untracked — added to `.gitignore` in Stage 1) and
    never to edit the committed notebooks in place.
- **Methodology principle (Jack, Dec 3): all calculations use the latest
  localized VB methodology — no legacy material.** The refreshed notebooks run
  the current machinery only: MaskedVB/LocalizedVB with the Riemannian
  optimizer, the Stage 2A/2B/3/4 embedding, D3/D4 exponents, `cas` as the only
  MaskedVB wavefunction mode. Legacy material is *removed*, not preserved:
  the early transitional phatpsy_scf driver history, retired embedding mode
  names (`huzinaga_pk`, `unprojected_eri` except as an explicit "before"
  comparison), `CDAMP` (never set globally), `max_cycles` in decks (Nov 21
  ruling), and pp/covalent/hl on MaskedVB (B1). Stage 1 flags legacy or
  transitional material for removal in that notebook's own stage.
- **No code changes in this plan.** If a notebook exposes a code bug or a stale
  API that cannot be fixed inside the notebook, stop that item and report it in
  the PR instead of fixing code. Same rule as the Nov 25 notebook-04 prompt.
- **Docs-first for numbers:** every refreshed number must match a committed
  record (test bound, committed JSON/Markdown report, or plan doc). A notebook
  never becomes the sole source of a number.

## §1. Audit findings (verified from bytes, Dec 3, 2026)

Last commit touching `notebooks/` on master: **36d864e, Nov 17, 2026** (Phase 18
Stages 1–2). No SCF-plan, masked-plan, or env-plan PR touched them. Notebooks are
**not** in the mkdocs nav (linked from `docs/science/model_potentials.md` and
`docs/dashboard/index.html`). There is no notebook CI workflow — notebook CI is
separate, optional, never automatic (Nov 8 decision) — so the staleness is silent.

| Notebook | Cells | State |
| --- | ---: | --- |
| 01 N2 dinitrogen | 22 | SCF + valence_config + virial + PES + gradients. Recorded PES shows the TFEXP-era minimum; new DZP minimum is Re ≈ 2.35 Bohr (D3). Re-run + refresh. |
| 02 CO carbon monoxide | 24 | Dative-π sp, PES, dipole/polarization. Recorded PES is TFEXP-era; CO DZP behavior changed under D3. Re-run + refresh. |
| 03 H2O water | 18 | SCF + valence_config + electrostatics + CPHF gradients/vibrations; mentions MaskedVB. Test-suite unseeded H2O DZP single-point (`tests/test_grid_fit.py:137`) is now −76.023642 Ha (was −76.038907 under TFEXP, D3); notebook 03 seeded-SCF DZP is −76.201751 Ha (BFGS −76.202103 Ha). Re-run + refresh. |
| 04 EO→AA isomerization | 19 | **Broken.** Cell 9 loads `examples/EOtoAA.yaml`, which no longer exists on master (only in `examples/backup_yaml/`). The Nov 25 fix prompt already specifies the exact fix — fold it in unchanged. (The fix prompt is a .docx in Lux's goal-files stash, `files/notebook-04-eo-to-aa-fix-prompt/`; it is supplied with the Stage 1 execution prompt.) |
| 05 Bulk Ni13 cluster | 13 | PKSCAL=1.0 lock, cohesive energy, Löwdin charges, magnetism. Ni exponents changed under D4 (et_beta_2.0 fallback). Re-run + refresh. |
| 06 Ni(100) clean slab | 13 | SCLS. N 1s BE under et_beta_2.0 is 415.6148 eV (D4 anti-stub record). Recorded SCLS is TFEXP-era. Re-run + refresh. |
| 07 NO/Ni(100) flagship chemisorption | 19 | Stages 1–2 current. Missing Stage 3 Outcome A (crossing) and TS_tilt status. Uses pre-Stage-2A `exact_joint_pk` name (2×). Add a section; re-run. |
| 08 Hybrid orbitals visualization | 22 | Pure visualization (widgets, hybrid geometries). No SCF/env dependence found. Re-run check only (Jack, Dec 3 — condition verified Dec 3 from origin/master bytes: **no deprecated spin assignment methodology** — zero `spin_flip`; spin content is the current `valence_config`/`ValenceOrbital` methodology (`net_orbital_spin`, `physical_net_spin`); the single code-level `spin="up"` is a visualization parameter to `build_atom_orbitals`, not a deck spin assignment). Uses ad-hoc `os.path.abspath("..")` for the repo root — gets the §0 `REPO_ROOT` anchor in Stage 1. |
| 09 Localized VB + Active-Site Embedding | 12 | **Most stale tutorial.** "Stage 3 Diagnostic" framing is pre-env-plan; `core_embedding="unprojected_eri"` (Stage 2 E2 reference name); old `model_potential`/`exact_joint_pk` names; MaskedVB pre-Riemannian-optimizer. Full rework to the Stage 2A/2B/3/4 machinery. |
| 10 NO dissociation + N2 formation | 16 | Premise stale: TS_diss is CLOSED as a crossing (Outcome A), Stage 4 (N2 network) shelved. Reframe around Outcome A. One `max_cycles` reference to review (Jack ruled: no max_cycles in decks). |
| phatpsy_driver_walkthrough | 102 | The big one. Driver workflow + YAML decks + CO/Ni spec. Audit hits: `covalent` (5×), `max_cycles` (1×), `CDAMP` (1×, markdown) — each to be checked in context (B1 bans pp/covalent/hl on MaskedVB; CDAMP=1.0 must never be set globally). Much of it is devoted to the early transitional period (legacy phatpsy_scf driver history), which is of little use anymore. **Not a refresh-in-place: restructured in Stage 5 as the showcase** (see below). |

API audit hits to check in context (Stage 1): `_apply_model_potential_spectators`,
`embed_diatomic_in_environment`, `embed_from_full_integrals` / `huzinaga_pk`,
`vb_wavefunction` pp/covalent/hl on MaskedVB, `max_cycles`, `CDAMP`,
old `environment_embedding` mode strings. Notebook 09 cell 5 uses
`vb_wavefunction="cas"` — fine (cas is the only supported MaskedVB mode since B1).
Notebook 09 cell 2's "covalent" is prose, not a call.

Conventions audit (Dec 3): the `REPO_ROOT` anchor cell exists only in the
walkthrough notebook — the other ten build paths ad hoc. There is no
`notebooks/README.md` and no personal-folder entry in `.gitignore`. Plots use
`plt.show` (in-line in Jupyter); the interactive Three.js displays have no
"open in browser" option yet. No notebook currently stashes long-calculation
results — every run recomputes everything.

## §2. Stages

### Stage 1 — Audit + repair broken and stale API calls (all notebooks)
- Execute every notebook top-to-bottom on current master; record what fails.
- Fix notebook 04 cell 9 per the Nov 25 prompt, unchanged (remove the cell,
  insert the specified markdown carrying the verified two-step pathway numbers;
  zero EOtoAA references remain; Part II untouched).
- Resolve each §1 audit hit in context; remove or correct retired references.
- Standardize the conventions (§0) across all notebooks: give every notebook
  the same `REPO_ROOT` anchor cell (the walkthrough's, verbatim in behavior)
  and re-base every file path on it; add `notebooks/personal/` to
  `.gitignore`; identify the long-running cells that will get pre-baked
  results (Stage 2/4/5 implement the stash); confirm every visualization
  renders in-line and flag each interactive display for the browser option.
- **Gate:** all 11 notebooks execute without error; `grep -r EOtoAA notebooks/`
  returns nothing; no reference to a removed function, mode, or file remains;
  every notebook carries the `REPO_ROOT` anchor and no path is relative to
  the notebook's directory or the CWD; `notebooks/personal/` is gitignored;
  diff confined to `notebooks/` + `.gitignore`.

### Stage 2 — Re-run + refresh the benchmark notebooks (01, 02, 03, 05, 06)
- Fresh top-to-bottom execution; recorded outputs replaced by the fresh run.
- Long-running cells get the §0 pre-baked treatment: results stashed as
  committed JSON under `data/diagnostics/`, loaded by default, re-runnable
  via the notebook's flag. The committed outputs come from a full execution
  with re-run enabled.
- Numbers that must match the committed record (Appendix): N2 DZP minimum
  Re ≈ 2.35 Bohr; H2O DZP −76.023642 Ha; Ni13 energies under the D4 fallback;
  SCLS N 1s BE 415.6148 eV.
- **Gate:** outputs match a fresh run; every numerical shift vs the old recorded
  outputs is tabulated in the PR as a deviation with a one-line explanation
  (which default changed), never silently absorbed; a full re-run reproduces
  every stashed result; suite green; lint 0 issues.

### Stage 3 — Notebook 09 full rework (the env-plan tutorial)
- Reframe from the pre-env-plan "Stage 3 diagnostic" to the landed machinery:
  `embed_polyatomic_in_environment` (Stage 2A), Stage 2B analytical kernels,
  `embed_model_potential_spectators` + 2c-RI exchange (Stage 3), the demotion
  boundary table and Ni transfer test (Stage 4). Retire the old
  `model_potential` / `exact_joint_pk` framing; keep the E2 reference only
  where the tutorial explicitly compares against it.
- **Gate:** the tutorial runs the new API end-to-end; every number it shows
  matches the committed Stage 3/4 reports (demotion radii, Ni preset transfer,
  λ_min > 0); no pre-env-plan machinery name survives except as an explicit
  "before" comparison.

### Stage 4 — Flagship notebooks 07 + 10 (Phase 18 record)
- 07: add a section recording Stage 3 Outcome A (TS_diss closed as a crossing,
  sheet-guard halt at NEB iter 3, reverse-seeded sheet 0.79–0.92 eV below
  forward) and TS_tilt status; re-run under current defaults.
- 10: reframe from "pathways toward N2" to the Outcome A record — the crossing,
  the shelving (no Stage 4, no MECP), and the return point (Stage 3 re-run on
  the new generation after masked optimization landed). Remove or correct the
  `max_cycles` reference per the Nov 21 ruling.
- **Gate:** no claim in either notebook contradicts the Phase 18 record
  (Outcome A commit 81442a4; Dec 1 rulings); TS_diss is presented as a
  crossing, never as a saddle; Stage 4 (N2 network) is marked shelved, not
  in progress.

### Stage 5 — Walkthrough restructure: the showcase (102 cells)
*Scope settled by Jack, Dec 3: this is a restructure, not a refresh-in-place.*
- The walkthrough becomes the capstone showcase of the whole notebook set:
  a single progression demonstrating each main feature, from a single energy
  calculation up to a TS search and IRC, with visualizations wherever
  appropriate — structures, PES curves, vibrational modes, the TS, and the
  IRC path. Each step reuses what its dedicated notebook already demonstrates
  (benchmarks 01–03, EO→AA 04, chemisorption 07, embedding 09), so the
  walkthrough reads as a tour of the set rather than a second copy of it.
- Progression (all on the latest localized VB methodology, §0): single-point
  energy → geometry optimization → frequencies/vibrations → TS search →
  IRC. Every step runs end-to-end on current master with recorded outputs
  from a fresh execution.
- The early transitional material is removed: the legacy phatpsy_scf driver
  history and any section whose purpose was the transition to the current
  methodology go, along with the §1 audit hits (`covalent`, `max_cycles`,
  `CDAMP`) and any YAML deck that no longer exists on master. What remains is
  the current driver workflow, current YAML decks, and the CO/Ni spec.
- The long steps (TS search, IRC) use the §0 pre-baked treatment — stashed
  results loaded by default, re-run on demand — so the showcase runs in
  minutes rather than hours. Visualizations render in-line by default, and
  each interactive display offers the option to show in the browser.
- **Gate:** executes cleanly end-to-end; the full progression is present and
  in order (energy → opt → frequencies → TS → IRC); a visualization is
  present at each step where one is appropriate, in-line by default, with the
  browser option on each interactive display; a full re-run reproduces every
  stashed result; no legacy or transitional material remains (no
  `covalent`/`max_cycles`/`CDAMP`, no retired mode names, no phatpsy_scf
  driver history); every number matches a committed record or a dedicated
  notebook's refreshed output.

### Stage 6 — Docs + README + CI decision + closeout
- Update the two docs pages that link the notebooks (`model_potentials.md`,
  `dashboard/index.html`) if their descriptions no longer match.
- **Write `notebooks/README.md`** (Jack, Dec 3): lists all 11 notebooks and
  what each demonstrates, written against the refreshed notebooks. It also
  carries the usage advice: run the notebooks as shipped (long calculations
  load pre-baked results; re-run is an option); visualizations are in-line by
  default with a browser option on interactive displays; and **save any
  modified notebook only in your personal folder** (`notebooks/personal/`,
  untracked) — never edit the committed notebooks in place. Because every
  path is based on `REPO_ROOT`, a notebook copied into a personal folder
  still finds its files.
- **CI decision (RULED by Jack, Dec 3 — option (b)):** add a manual-dispatch
  workflow that executes all notebooks and fails on error (never on output
  diff). Recorded in §4; Stage 6 implements it.
- Mark the plan COMPLETED, record all executing PR SHAs, update ROADMAP if it
  carries a notebooks item, lint 0 issues, suite green.
- **Gate:** plan header COMPLETED with SHAs; docs consistent; CI decision
  recorded and implemented as ruled.

## §3. Common gates (every stage)
- `make_build_test.sh` green (THREADS=1); `tools/lint_docs.py` 0 issues.
- Diff confined to `notebooks/` (+ `.gitignore` in Stage 1, stashed-result JSON
  under `data/diagnostics/` in Stages 2/4/5, and the two docs pages +
  `notebooks/README.md` in Stage 6).
- One branch + one PR per stage; Jack merges after Lux verifies from pushed
  bytes (same discipline as the SCF / masked / env plans).
- Any numerical shift to a shipped result is a tabulated deviation needing
  Jack's sign-off, never absorbed. (Same rule as the masked plan.)

## §4. Decisions for Jack
1. **Notebook CI — RULED Dec 3, option (b):** add a manual-dispatch workflow
   executing all notebooks, failing on error only (Jack: "A manual-dispatch CI
   workflow would be useful"). It would have caught breakage like notebook
   04's dead file without ever failing on output drift. Implemented in Stage 6.
2. **Stage grouping — RULED Dec 3:** six stages as drafted ("Current staging
   looks fine"). The per-stage PR discipline stays.
3. **Notebook 08 — RULED Dec 3:** re-run check only, as proposed — confirmed,
   conditional on no deprecated spin assignment methodology. Condition
   **verified Dec 3** from origin/master bytes (see §1 row): zero `spin_flip`,
   current `valence_config`/`ValenceOrbital` methodology throughout.

## §5. What this plan does NOT do
- No code changes (see §0). No Phase 18 data changes. No re-running science.
- No new science content beyond reframing what is already verified (Outcome A,
  the two-step EO→AA pathway, the env-plan machinery). The Stage 5 walkthrough
  restructure is a reorganization of verified content from the dedicated
  notebooks into the showcase progression — it introduces no new calculation.
- The README and the `notebooks/personal/` `.gitignore` entry are in scope
  (Stages 1 and 6); the plan does not add any other new top-level docs page.
- The Stage 5 (env) virial measurement is that plan's item, not this one's;
  notebook 07 must match the env Stage 5 record (merged Dec 3 as `3d4aef6`),
  not duplicate it.

## Appendix — Verified numbers the refresh must reproduce
- N2 DZP minimum Re ≈ 2.35 Bohr (D3; ~13% beyond the ruled 2.0744 — a known
  consequence of removing TFEXP over-binding). H2O DZP −76.023642 Ha (D3,
  unseeded single-point asserted by `tests/test_grid_fit.py:137`; was
  −76.038907 Ha under TFEXP).
- N 1s BE (Ni, et_beta_2.0) 415.6148 eV (D4 anti-stub record; guard > 1e-2).
- EO→AA two-step pathway, localized VB CAS(4e,4o) SZ STO-6G: TS1 −318.24 cm⁻¹,
  ΔE‡₁ = 25.64 kcal/mol, ΔG‡₂₉₈ = 21.26 kcal/mol; biradical +22.43 kcal/mol,
  N_imag = 0; TS2 −2261.5 cm⁻¹, forward ΔE‡ = 55.88 kcal/mol,
  ΔG‡₂₉₈ = 49.50 kcal/mol; ΔE_rxn = −26.89 kcal/mol. CCSD(T)/CBS forward
  barrier 53.0 kcal/mol (reference for the stepwise pathway only).
- Env demotion radii (MP vs E3, 1.0 / 0.2 mHa): H2···He 5.33/6.33, H2···Ne
  5.38/6.29, Ar···HF 7.45/8.23, (H2O)2 8.67/8.73, (HF)2 8.63/8.70,
  CO/Ni(100) 7.52/7.57, NO/Ni4Ni9(100) 7.56/7.60 Bohr. Ni preset transfer
  +0.13/+0.10 Bohr (bound 0.5). λ_min(S̃_eff) > 0 everywhere (min 0.1880).
- Phase 18 Outcome A (commit 81442a4): TS_diss halted at NEB iter 3 by the
  sheet guard (maxF 0.22386 vs 0.003 gate); reverse-seeded sheet 0.79–0.92 eV
  below forward at image 2; TS_diss CLOSED as a crossing, not a saddle.
  TS_tilt barrier ~0.869 eV (in flight, Dec 2 ruling: let it run to the cap).
