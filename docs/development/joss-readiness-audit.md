# JOSS-Readiness Audit: PHATPSY 2.0

!!! info "Audit Status"
    - **Status:** Ruled (2026-12-23) — Jack's Dec 23, 2026 rulings R1–R8 recorded below; hygiene PR implemented on `chore/joss-hygiene` (no `paper.md`, no submission, no release tag/Zenodo per R2 & R8)
    - **Audit PR / Base:** Merged as PR #136 (`b49c58b`), audited against `184aa35` (Merge PR #135 `showcase_pages_pr3_eo_hub`)
    - **Scope:** Readiness of `github.com/JackS9/phatpsy2` (PHATPSY 2.0) for submission to the *Journal of Open Source Software* (JOSS) across eligibility, repository hygiene, `paper.md`/`paper.bib` & AI disclosure, documentation, tests/CI, functionality claims, and community/maintenance.
    - **MkDocs Nav:** Intentionally excluded from `mkdocs.yml` navigation per `docs/development/contributing.md` §2.

!!! note "Audit Guardrails"
    This document is a **read-only readiness audit**. All JOSS requirements were verified against official JOSS documentation on **2026-12-23** (cited in §1) rather than recalled from memory. Mandatory JOSS criteria are distinguished explicitly from recommended open-source best practices; no requirements are invented. Every repository finding cites exact file paths and measured artifacts at `184aa35`.

---

## §0. Preflight Summary

1. **`git fetch origin`**: succeeded cleanly (remote up to date).
2. **Branch & HEAD vs. `origin/master`**: `joss_readiness_audit` is at `184aa35` (`Merge pull request #135 from JackS9/showcase_pages_pr3_eo_hub`), identical to `origin/master` (`184aa35`). Zero unmerged work; no rebase required; clean working tree.
3. **Current Showcase Baseline (`184aa35`)**: Since the Stage 0 audit (`20afe35`, PR #128), PRs #129–#135 have landed the unified 6-system small-molecule showcase pipeline (`data/showcase/{n2,co,no,lif,h2o,eo_to_aa}_showcase.json`), named presets, sourced experimental benchmarks (`data/validation_baselines/experimental_benchmarks.json`), Console preset selector, and rewritten MkDocs/notebook surfaces. Remaining open showcase items noted in `docs/user/tutorials/index.md` are `EO -> AA` GCP `DZP` geometry re-optimization (`C2b`) and barrier approval.

---

## §1. Verified JOSS Policy & Criteria Sources (Accessed 2026-12-23)

All audit criteria below are anchored to the following official JOSS documentation pages (verified via web search on **2026-12-23**):

| Source | URL | Key Requirements Verified |
| :--- | :--- | :--- |
| **JOSS Documentation Home** | `https://joss.readthedocs.io/en/latest/` | Journal scope, research software focus, checklist-driven open peer review on GitHub. |
| **Submitting a Paper** | `https://joss.readthedocs.io/en/latest/submitting.html` | Eligibility (substantial scholarly effort, research impact or credible near-term significance, open-source development history), `paper.md` + `paper.bib` format (750–1750 words, mandatory sections), version tagging, version-specific Zenodo archive DOI at acceptance. |
| **Review Criteria** | `https://joss.readthedocs.io/en/latest/review_criteria.html` | Plain-text OSI-approved `LICENSE`/`COPYING` file (README mention alone is rejected); concise paper excluding API/user manuals; human intellectual contribution & design thinking; mandatory **AI usage disclosure** policy (tool/model + version, where applied, nature/scope of assistance, human verification/responsibility; vague/missing disclosure is an ethical violation; conversational AI in review restricted to translation). |
| **Review Checklist** | `https://joss.readthedocs.io/en/latest/review_checklist.html` | Reviewer verification checkboxes: COI/CoC, repository URL & OSI license, author contributions, installation instructions, example usage, functionality/API docs, statement of need, automated tests runnable by reviewer, community guidelines (contributing, issue reporting, support), paper sections & references. |

---

## §2. Requirement-by-Requirement Audit Table

Status legend: **Met** (passes JOSS check as-is), **Partial** (present but incomplete, stale, or inconsistent), **Missing** (not yet present), **Blocker** (must be resolved before submission to avoid desk rejection or license/policy failure).

### 2.1 Eligibility & Scope

| # | JOSS Requirement | Status | Evidence & File Paths | Notes / Gaps |
| :-: | :--- | :---: | :--- | :--- |
| 1.1 | Research software (not minor utility, thin wrapper, or standalone notebook) | **Met** | `src/*.f90` (`13,660` LOC Fortran 2018), `phatpsy/**/*.py` (`76,122` LOC Python), `CMakeLists.txt`, `phatpsy/api/` (25 FastAPI endpoints), `phatpsy/visualizer.py` | Substantial multi-language quantum chemistry engine with exact STO integrals, Riemannian masked VB, exact-integral embedding, dynamic correlation, and web/3D tooling. |
| 1.2 | Fit to JOSS subject areas (Chemistry / Physics / Materials Science) | **Met** | `docs/science/methodology_overview.md`, `phatpsy/localized_vb.py`, `phatpsy/embedding.py`, `phatpsy/mc_pdft.py`, `phatpsy/pair_domain_pt2.py` | Core computational chemistry / electronic-structure modeling package; squarely in scope for JOSS physical sciences / chemistry track. |
| 1.3 | Substantial scholarly effort & visible open development history | **Met** | Git history (`568` commits on `master`, `2016-04-08` to `2026-12-23`, 135 merged PRs), `ROADMAP_HISTORY.md`, `docs/development/*.md` | Sustained, transparent development with rigorous design notes and benchmark history. |
| 1.4 | Research impact or credible near-term significance | **Partial** | `data/showcase/*_showcase.json`, `phatpsy/benchmarks.py`, `tools/benchmark_pyscf_bridge.py`, `PhD_Thesis/PHATPSY.pdf` | No external adopters or third-party papers citing PHATPSY 2.0 yet. JOSS accepts *credible near-term significance* backed by comparative benchmarks and reproducible reference workflows; the paper must frame this honestly and lean on the unified showcase + PySCF parity benchmarks (and/or NanoHUB access if timed after deployment). |

### 2.2 Repository & Archiving

| # | JOSS Requirement | Status | Evidence & File Paths | Notes / Gaps |
| :-: | :--- | :---: | :--- | :--- |
| 2.1 | Plain-text OSI-approved license file | **Met** *(with Blocker 2.2)* | `LICENSE` (MIT License, Copyright 2026 Jack A Smith) | Valid OSI-approved MIT license file at repo root. |
| 2.2 | Clean third-party licensing / redistribution compliance | **Blocker** | `data/1-s2.0-S0092640X74800161-main.pdf` (`15.5 MB`, Elsevier *Atomic Data and Nuclear Data Tables* 1974 Clementi–Roetti PDF); `PhD_Thesis/projectedhamilto00smit.pdf` (`6.0 MB`) | **Critical finding:** A copyrighted Elsevier journal PDF is committed directly in a public MIT-licensed repository. JOSS requires clean licensing across the archived repository; remove the Elsevier PDF before archiving/submission (basis data is already ingested in `phatpsy/data/clementi_sto.json` with citation). Confirm Jack holds redistribution rights for `PhD_Thesis/projectedhamilto00smit.pdf` (1978 dissertation scan) or exclude it from the release tarball. |
| 2.3 | `README.md` (clear overview, install, usage, links) | **Partial** | `README.md` (`195` lines) | Present with build/Docker/CLI/Python snippets, **but** (a) lead paragraph still uses pre-reframe legacy SCF language (*"non-empirical self-consistent field (SCF) calculations... using localized pseudopotentials"*) contradicting `docs/index.md` and `AGENTS.md` §1, (b) Python/CLI quickstart demonstrates heritage `PhatpsyDriver` (`examples/CO.yaml`) instead of `LocalizedVBDriver` / localized VB, and (c) omits statement of need, support channel, contributing link, and citation block. |
| 2.4 | Contribution guidelines | **Partial** | `docs/development/contributing.md` (`119` lines); root `CONTRIBUTING.md` absent | `docs/development/contributing.md` is thorough on branch/PR/testing/lint discipline, **but** no root `CONTRIBUTING.md` exists for GitHub community discovery, and the page lacks external-contributor guidance (how to file bugs, propose features, or ask usage questions). |
| 2.5 | Code of Conduct *(recommended / reviewer-checked)* | **Missing** | No `CODE_OF_CONDUCT.md` at repo root or `.github/` | Standard Contributor Covenant `CODE_OF_CONDUCT.md` is trivial to add and directly satisfies reviewer community-health expectations. |
| 2.6 | Issue & PR templates *(recommended)* | **Missing** | `.github/` contains only `workflows/` | Adding `.github/ISSUE_TEMPLATE/{bug_report,feature_request}.md` and `.github/PULL_REQUEST_TEMPLATE.md` strengthens community-guidelines compliance. |
| 2.7 | Standard Python packaging & version metadata | **Missing** | No `pyproject.toml`, `setup.py`, `setup.cfg`, or root `requirements.txt`; no `__version__` in `phatpsy/__init__.py` (`CMakeLists.txt:2` has `VERSION 2.0.0`) | Not strictly mandatory by JOSS if build instructions work, **but** `docs/user/getting-started/install.md` currently tells users to run `pip install -r requirements.txt` (which does not exist!), and reviewers expect clean `pip` or documented CMake+venv install plus a queryable version string. |
| 2.8 | Version tagging & Zenodo archival DOI path | **Missing** | `git tag -l` is empty (`0` tags); no `.zenodo.json`; no GitHub Releases | JOSS requires a tagged release (e.g. `v2.0.0`) and a **version-specific Zenodo DOI** deposited upon acceptance (before publication, not strictly before initial submission). Linking Zenodo to `JackS9/phatpsy2` and adding `.zenodo.json` / `CITATION.cff` before submission ensures smooth acceptance. |
| 2.9 | `CITATION.cff` *(recommended)* | **Missing** | No `CITATION.cff` at repo root | Recommended by JOSS; enables GitHub's "Cite this repository" widget and propagates author/ORCID (`0000-0003-0488-7326`) metadata to Zenodo. |

### 2.3 Paper (`paper.md` + `paper.bib`) & AI Usage Disclosure

| # | JOSS Requirement | Status | Evidence & File Paths | Notes / Gaps |
| :-: | :--- | :---: | :--- | :--- |
| 3.1 | `paper.md` & `paper.bib` in repository | **Missing** | Neither file exists (intentionally deferred per audit scope) | Must live in repo (commonly `paper/paper.md` + `paper/paper.bib`), 750–1750 words, compiling cleanly via JOSS `openjournals/inara` / pandoc workflow. |
| 3.2 | YAML metadata (title, authors, affiliations, ORCID, tags, date, bibliography) | **Missing** | Author ORCID known: Jack A. Smith (`0000-0003-0488-7326`); affiliation & co-author status need Jack's ruling (§7) | Title must be plain text (no inline-code backticks); affiliations must be explicit (independent researcher / emeritus / institution). |
| 3.3 | Mandatory sections: Summary, Statement of need, State of the field, Software design, Research impact statement, Acknowledgements, References | **Missing** | Conceptual source material exists in `docs/index.md`, `docs/science/methodology_overview.md`, `docs/development/architecture.md` | **State of the field** must explicitly position PHATPSY 2.0 against **XMVB** (VBSCF/BOVB), **VB2000**, **CASVB** (Molpro/OpenMolcas), **PySCF** (`CASSCF`, `LASSCF`, `MC-PDFT` via `mrh`), **BLW** (GAMESS), and **projection-based embedding** (Manby/Miller), including a clear "build vs. contribute" justification. |
| 3.4 | **AI usage disclosure** (mandatory JOSS section) | **Missing** | PHATPSY 2.0 development is extensively AI-assisted (human-in-the-loop coding, test generation, documentation, and analysis) | **Exact current JOSS requirement (verified 2026-12-23):** Dedicated `AI usage disclosure` section in `paper.md` naming: (1) specific AI tools/models and versions used (e.g., Antigravity / Gemini / Claude models as actually used across development and drafting), (2) exact scope/locations applied (Fortran/Python code, tests, docs, manuscript drafting/copy-editing), and (3) how the human author directed architecture, framed the science, and independently verified outputs (PySCF oracles, finite-difference checks, CI). Also note JOSS restricts AI-generated prose in GitHub review thread exchanges (translation only). |

### 2.4 Documentation

| # | JOSS Requirement | Status | Evidence & File Paths | Notes / Gaps |
| :-: | :--- | :---: | :--- | :--- |
| 4.1 | Installation instructions | **Partial** | `docs/user/getting-started/install.md`, `README.md`, `Dockerfile`, `make_build_test.sh` | **Defects in `install.md`:** (a) L43 & L73 tell users to run `pip install -r requirements.txt` — no root `requirements.txt` exists; (b) L46 cites `bin/phatpsy_modern` (actual target is `build/bin/phatpsy`); (c) L55 cites `267 passed` across 30 test files (actual suite has `~770` test functions across `115` files). Docker instructions in `README.md` are clean and self-contained. |
| 4.2 | Example usage & tutorials | **Met** | `docs/user/tutorials/index.md`, `docs/user/getting-started/tour.md`, `docs/user/{n2_co_diatomics,no_open_shell_radical,lif_diabatic_crossing,h2o_orbital_optimized_correlation,eo_to_aa}.md`, `notebooks/01–13` + `phatpsy_driver_walkthrough.ipynb`, JupyterLite read-first preview | Strongest asset in the repo: 6 unified small-molecule showcase systems synchronized across YAML decks, MkDocs, Web Console, and notebooks with automated sync checks (`tools/check_tutorial_sync.py`). |
| 4.3 | Functionality & API documentation | **Met** | `mkdocs.yml` (`mkdocstrings` + `tools/docs_gen.py`), `docs/user/python/*`, `docs/user/cli/*`, `docs/user/yaml/*`, `docs/user/api/*`, `docs/science/*` | Comprehensive auto-generated + hand-written reference built with `mkdocs build --strict` and deployed to GitHub Pages. |
| 4.4 | Statement of need & community/support links in docs | **Partial** | `docs/index.md`, `docs/development/contributing.md` | `docs/index.md` clearly states what PHATPSY 2.0 is, but neither `README.md` nor `docs/index.md` has an explicit "Getting Help / Reporting Issues / How to Cite" section for external users and reviewers. |

### 2.5 Tests & Continuous Integration

| # | JOSS Requirement | Status | Evidence & File Paths | Notes / Gaps |
| :-: | :--- | :---: | :--- | :--- |
| 5.1 | Automated test suite verifying core claims | **Met** | `115` test files (`tests/test_*.py`), `~770` `def test_*` functions, `tests/conftest.py`, `make_build_test.sh` | Extensive unit, integration, PySCF-oracle, finite-difference gradient, API, docs-example, and tutorial-sync tests. Only 1 legacy test remains in `BASELINE_QUARANTINE` (`tests/test_modelpot.py::test_dynamic_exponents_deck`, `AGENTS.md` §6). |
| 5.2 | Continuous Integration (CI) | **Met** *(with caveats)* | `.github/workflows/{ci.yml,benchmarks.yml,docs.yml,notebooks.yml}` | **Strengths:** Path-filtered docs fast path (`dorny/paths-filter@v3`), `pytest-xdist` (`-n 4`), exact-keyed Fortran build cache, `-m slow` + PySCF parity in `benchmarks.yml` (plus weekly cron), `mkdocs build --strict` in `docs.yml`. **Known gaps:** (a) **No coverage reporting** (`pytest-cov` absent); (b) **Ubuntu/OpenBLAS-only CI** (no macOS Accelerate CI job despite macOS being a documented parity target); (c) `docs.yml` calls `tools/generate_portal.py --source github` (safe with `GITHUB_TOKEN`, but unauthenticated local invocations hit GitHub API rate limits; `--source git` is the offline fallback); (d) `apt-get` steps rely on network mirrors (mitigated by `Acquire::Retries=5`); (e) `notebooks.yml` is `workflow_dispatch`-only (not run on PR/push). |
| 5.3 | Reviewer-runnable quick verification / example | **Partial** | `make_build_test.sh`, `Dockerfile`, `docs/user/getting-started/tour.md` | `make_build_test.sh` builds and runs the full default test suite (`~25.9 min` serial local per `docs/development/ci-profiling-and-trimming-proposal.md`, or faster with `-n 4`), which is heavy for a JOSS reviewer's first smoke check. A documented `< 2 min` reviewer smoke command (e.g., `pytest tests/test_localized_vb.py tests/test_lif_diabatic_crossing.py -v` or a Docker one-liner running a localized VB example) is not yet highlighted in `README.md` / `install.md`. |

### 2.6 Functionality Claims

*(Detailed claim-by-claim mapping appears in §3 below.)*

| # | JOSS Requirement | Status | Evidence & File Paths | Notes / Gaps |
| :-: | :--- | :---: | :--- | :--- |
| 6.1 | Core small-molecule localized VB, embedding, diabatic crossing, and dynamic correlation claims backed by measured repo evidence | **Met** *(caveats required)* | `data/showcase/*_showcase.json`, `data/diagnostics/*.json`, `tests/test_masked_orbital_optimization.py`, `tests/test_lif_diabatic_crossing.py` | Strong, oracle-verified evidence for small molecules, provided guard-stopped OO runs (`converged=False`) and `EO -> AA` frozen-`DZ` geometry (`C2b`) are stated transparently. |
| 6.2 | Extended-system (`NO/Ni(100)`, `Ag`) and asymptotic scaling claims | **Partial / Do Not Overclaim** | `data/no_ni100_dissociation/{STAGE3_RESTART_OUTCOME.md,STAGE4_NOT_LAUNCHED.md}`, `data/diagnostics/{no_ni100_diabatic_stretch_obstructed_edge_sign_change.json,track_a_ci_speedup.json,track_b_out_of_core.json}` | Static slab embedding, adsorption site ordering, `CVS-ΔCASSCF` XPS, Track A FCI speedup, and Track B `memmap` memory reduction are measured; **full `NO/Ni(100)` dissociation barrier/crossing, `Ag` epoxidation, and near-linear scaling size series are NOT demonstrated and must NOT be claimed in the paper.** |

### 2.7 Community & Maintenance

| # | JOSS Requirement | Status | Evidence & File Paths | Notes / Gaps |
| :-: | :--- | :---: | :--- | :--- |
| 7.1 | Bus factor & contributor diversity | **Partial** *(risk, not a blocker)* | `git shortlog -sn` (`571` commits, 100% Jack Smith) | Bus factor is 1. JOSS accepts solo-author packages, so this is not a blocker, but clear contributor docs, issue templates, and Docker/packaging reduce reviewer concern about sustainability. |
| 7.2 | Support channels & bug-reporting path | **Missing** | `README.md`, `docs/index.md` | No explicit "Support / Questions / Bug Reports" section pointing to GitHub Issues (or GitHub Discussions if enabled). |
| 7.3 | Roadmap credibility | **Met** | `ROADMAP.md`, `ROADMAP_HISTORY.md`, `docs/development/*.md` | High credibility: clear standing decisions, explicit Anti-Circularity Invariant, retired stale scoreboard, and honest shelving of unconverged paths. |

---

## §3. Functionality Claims Audit (What Can and Cannot Be Claimed in `paper.md`)

Per Jack's Dec 21, 2026 showcase rulings (highest defensible level vs. experiment, heritage comparisons out of showcase, small systems first, compromises stated/justified/approved), every candidate claim for a JOSS paper is classified below against measured repository artifacts at `184aa35`:

| Capability / Claim Area | Paper Status | Measured Evidence in Repository | Required Caveats / Why Not Claimable |
| :--- | :---: | :--- | :--- |
| **Exact-integral Localized VB (`LocalizedVB` / `MaskedVB`) & Riemannian orbital optimization** | **Claimable** | `docs/science/methodology_overview.md` §§1.1–1.3; `tests/test_masked_orbital_optimization.py` (23-row seed-independence `< 1e-11 Ha`, 10-row nested domain ladder matching PySCF `CASSCF` to `< 1e-8 Ha` in `delocalized` limit); analytical `STO-KG` nuclear gradients. | State `MaskedVB` supports `vb_wavefunction="cas"` (`pp`/`covalent`/`hl` handled via `LocalizedVBModel`); state `STO-6G` expansion for multicenter (`>2` atoms) vs. exact prolate STOs for diatomics. |
| **Exact-integral active-site embedding (`exact_joint_pk`, `exact_backprojected`, `model_potential`)** | **Claimable** | `phatpsy/embedding.py`, `phatpsy/exact_2c_potentials.py`, `data/diagnostics/env_boundary_validation.json` (`<= 1.0 mHa` on 7-system held-out boundary curves, `pk_scale = 1.0`, positive-definite $\tilde{\mathbf{S}}_{\text{eff}}$), `tests/test_stage3_model_potential.py`. | Analytical nuclear gradients currently require `exact_backprojected` or `all_electron` (not `model_potential` spectators). |
| **Small-molecule showcase canon (`N2`, `CO`, `NO`, `H2O`, `EO -> AA`)** | **Claimable** *(with caveats)* | `data/showcase/{n2,co,no,h2o,eo_to_aa}_showcase.json`, `data/validation_baselines/experimental_benchmarks.json` (ATcT / Mar 2026 / NIST sources with uncertainties), `docs/user/tutorials/index.md`. | Omit heritage `phatpsy_scf` from showcase claims. For `EO -> AA`, disclose `DZP` single points on `DZ`-reoptimized geometries (`C2b`) unless GCP `DZP` re-opt completes prior to submission. |
| **Diabatic crossings (`LiF` ionic–covalent avoided crossing)** | **Claimable** *(small-molecule only)* | `data/showcase/lif_showcase.json`, `data/diagnostics/lif_diabatic_series.json`, `tests/test_lif_diabatic_crossing.py`: `ADF-TZP` `strict_1c` + `ftPBE` NOCI yields $R_c = 12.8923\text{ Bohr}$ vs. $13.67\text{ Bohr}$ derived harpoon ($w_{\text{ion}}: 0.997 \to 0.0002$); `ADF-DZ` live lane yields $R_c = 6.7641\text{ Bohr}$. | Scope claim strictly to molecular 2-state NOCI (`LiF`); note full multi-structure non-orthogonal `SD-BOVB` is intentionally not implemented (falsified/closed in PR #81). |
| **Post-VB dynamic correlation (`MC-PDFT` / `OO-MC-PDFT` and pair-domain `PT2` / `OO-PT2`)** | **Claimable** *(with caveats)* | `data/diagnostics/{mc_pdft_validation,oo_mc_pdft_defaults,mask_hops_validation,sd_vb_1hop_diagnostic,pair_domain_pt2_stage3c_validation,pair_domain_pt2_stage3d_guard_scan,eda_dynamic_correlation}.json`; 1-hop `OO-MC-PDFT` removes `95.3%` of Block (b) `OO-CAS` localization price at `0.115` mean valence tail weight; mutually exclusive Contract C1; PR #84 EDA. | **Mandatory caveat:** Disclose that `OO-MC-PDFT` (`interpretability_rotation_guard` / `max_iter`) and `OO-PT2` (`pt2_max_ref_rise_ha=0.05`) are guard-stopped on polyatomics (`converged=False`) to preserve locality and prevent non-variational PT2 collapse, and that `mask_hops=1` is forbidden with `OO-PT2`. |
| **Extended-system *static* active-site embedding (`Ni13`, `Ni(100)`, `CO/Ni(100)`, `NO/Ni(100)` Stage 2)** | **Claimable** *(scoped to static properties)* | `data/no_ni100_dissociation/stage2_adsorption_sites.json` (hollow N-down site ordering, N-down vs. O-down orientation sign), `stage2_core_level_shifts.json` (`CVS-ΔCASSCF` N 1s = `400.771 eV` vs. `399.8 eV` XPS), `stage3_no_dissociation_cas11_11.json` (4/4 `CAS(11e,11o)` minima `n_imag=0`), `tests/test_ni_chemisorption.py`. | Restrict claims strictly to static adsorption sites, core-level shifts, Blyholder analysis, and `SZ` bare-VB minima. |
| **Single-system CI speedup & out-of-core ERI memory management (Track A & Track B)** | **Claimable** *(as engineering features, not scaling)* | `data/diagnostics/track_a_ci_speedup.json` (Fortran symmetric `fci_kernel.f90`, `108,900` dets, `<= 1e-12 Ha` parity); `data/diagnostics/track_b_out_of_core.json` (streaming `memmap` ERI + AO cache, `NO_mol_tilted_S3` `DZ` `410` AOs in `3.38 GB` peak RSS vs. `226 GB` dense ERI, `<= 1e-12 Ha` parity on `H2O`/`EO`/`TS1`/`SZ` slab). | On `DZ` `NO/Ni(100)`, `vb_converged=false` and `oo_converged=false` (`max_iter=15`, `||g||_2=2.697`), so cite Track B strictly as memory-feasibility infrastructure, **not** as a converged `DZ` slab benchmark. |
| **`NO/Ni(100)` dissociation pathway, `TS_diss` / `TS_tilt` barriers, or surface diabatic crossing** | **NOT Claimable** | `data/no_ni100_dissociation/STAGE3_RESTART_OUTCOME.md`, `STAGE4_NOT_LAUNCHED.md`, `data/diagnostics/no_ni100_diabatic_stretch_obstructed_edge_sign_change.json` (PR #127). | `TS_diss` halted by NEB sheet guard (`3/3` consecutive triggers, closed as crossing); `TS_tilt` halted at iter 55 (`maxF = 0.0339 > 0.003`); 1D diabatic stretch scan is `7/7` obstructed/unconverged with only a compressed-edge (`2.5164 Bohr`) sign change between two molecular-like sheets; Stage 4 (`N2`) never launched. |
| **Ag-catalyzed ethylene epoxidation flagship** | **NOT Claimable** | `docs/development/d4-flagship-scaling-plan.md` §2 (P3b, unstarted). | Not yet executed. |
| **Near-linear scaling (`O(N)`), FMO-xTB speed parity, or multi-system scaling curves** | **NOT Claimable** | `ROADMAP.md` (*Scale* section: pair-handling, threading, and scaling benchmark harness are all open `[ ]`). | Pair enumeration is currently `O(N^2)`; no size-series wall-time/memory scaling harness exists. Do not claim asymptotic scaling from architecture alone. |

---

## §4. Gap List Ranked by Effort

### Tier 1 — Quick Wins (`< 2 hours` each)

1. **Remove copyrighted Elsevier PDF (`data/1-s2.0-S0092640X74800161-main.pdf`)** *(Blocker)* — Remove from working tree (and consider git-history / release-tarball hygiene) and confirm redistribution status of `PhD_Thesis/projectedhamilto00smit.pdf`.
2. **Add `CITATION.cff` & `.zenodo.json`** *(Recommended / Archival path)* — Populate with Jack A. Smith (`0000-0003-0488-7326`), MIT license, version, and software description.
3. **Add `CODE_OF_CONDUCT.md` & root `CONTRIBUTING.md`** *(Mandatory community-guidelines polish)* — Standard Contributor Covenant + root `CONTRIBUTING.md` linking to `docs/development/contributing.md` and clearly stating bug-reporting, feature-request, and support channels (GitHub Issues / Discussions).
4. **Add `.github/ISSUE_TEMPLATE/` and `.github/PULL_REQUEST_TEMPLATE.md`** *(Recommended)* — Bug report, feature request, and PR verification checklist.
5. **Fix stale `docs/user/getting-started/install.md`** *(Mandatory docs accuracy)* — Remove nonexistent `requirements.txt` reference (or add `requirements.txt` / `pyproject.toml`), fix `bin/phatpsy_modern` → `build/bin/phatpsy`, update test count, and add a `< 2 min` reviewer smoke-test command.
6. **Add `__version__` to `phatpsy/__init__.py`** — Single-source with `CMakeLists.txt` (`2.0.0`).

### Tier 2 — Moderate Effort (`0.5 – 2 days` each)

7. **Reframe `README.md` to Localized VB + JOSS essentials** *(Mandatory first-impression fix)* — Align lead summary with `docs/index.md`, replace heritage `PhatpsyDriver` quickstart with a localized VB example (`N2` or `LiF`), and add Statement of Need, Reviewer Quickstart, Support, Contributing, and Citation sections.
8. **Add `pyproject.toml` (PEP 621 metadata + dependencies)** *(Strongly recommended)* — Even if Fortran compilation stays CMake-driven (`make_build_test.sh`), a `pyproject.toml` defines exact Python dependencies (fixing the missing `requirements.txt` gap cleanly) and enables editable installs (`pip install -e .` after CMake build).
9. **Add CI coverage reporting & optional macOS smoke job** *(Recommended CI hardening)* — Emit `pytest-cov` summary in `ci.yml` (informational, not a brittle gate) and consider a lightweight macOS build+smoke workflow to validate Accelerate parity in CI.
10. **Close `AGENTS.md` §6 (`BASELINE_QUARANTINE`)** *(Cleanliness)* — Resolve or formally retire the single remaining quarantined legacy test (`tests/test_modelpot.py::test_dynamic_exponents_deck`) so no temporary quarantine exception appears in the archived release.
11. **Create GitHub Release + Zenodo sandbox/live link** *(Required at acceptance)* — Tag `v2.0.0` once ready and verify Zenodo webhook generates a version-specific DOI matching `CITATION.cff`.

### Tier 3 — Substantial Effort (`3 – 7+ days`)

12. **Author `paper/paper.md` and `paper/paper.bib` + verify compilation via `inara`** *(Mandatory)* — Draft concise 1,000–1,500 word manuscript following §5 outline, compile locally via JOSS `openjournals/inara` container, and verify all citations (with DOIs) and AI usage disclosure details.

### Out of Scope for JOSS Track 1 (Do Not Block JOSS on These Unless Ruled Otherwise)

- Full D4 `NO/Ni(100)` converged `TS_tilt` / `TS_diss` / MECP / IRC and `Ag` epoxidation flagships (`ROADMAP.md` *D4 Priority* — belongs in Track 2 Methods Paper).
- Near-linear pair demotion, per-atom/per-pair threading, and multi-system scaling benchmark harness (`ROADMAP.md` *Scale*).
- Agentic AI Assistant + NotebookLM integration and GCP cloud hosting (`ROADMAP.md` *Platform & Publication*).

---

## §5. Proposed `paper.md` Outline (Structure & Claims Only — No Prose Draft)

Target length: **~1,200–1,500 words** (within JOSS's 750–1,750 word guideline), plus 1 architecture/workflow figure (or LiF/EO→AA visual) and `paper.bib` with DOIs for every cited work.

```yaml
# Target YAML frontmatter fields (verified against JOSS submitting.html)
title: "PHATPSY 2.0: Exact-Integral Localized Valence-Bond Quantum Chemistry with Active-Site Embedding"
tags:
  - quantum chemistry
  - valence bond theory
  - electronic structure
  - Fortran
  - Python
authors:
  - name: Jack A. Smith
    orcid: 0000-0003-0488-7326
    affiliation: 1 # TBD per Ruling 1
affiliations:
  - name: <Affiliation TBD by Jack>
    index: 1
date: <YYYY-MM-DD>
bibliography: paper.bib
```

| Section | Target Words | Exact Claim & Scope (Anchored to Verified Repo Evidence) |
| :--- | :---: | :--- |
| **1. Summary** | ~150 | Non-specialist overview of PHATPSY 2.0: exact-integral localized valence-bond (LVB) quantum chemistry package ("LASSCF's structure with VBSCF's wavefunction, embedded") implemented as a Fortran 2018 / LAPACK core with a typed Python API, YAML-first `CalculationDeck`, CLI, FastAPI REST/Web Console, and Three.js 3D visualization. |
| **2. Statement of need** | ~200 | Articulate the gap: multireference bond-breaking, open-shell radicals, diabatic crossings, and localized active-site chemistry are naturally expressed in valence-bond structures, yet mainstream VB codes are closed-source or lack modern Python/YAML/interactive ecosystems, while delocalized CASSCF/DFT tools require post-hoc localization/diabatization. Identify target audience (computational chemists, catalysis/materials researchers, and educators). |
| **3. State of the field** | ~250 | Position PHATPSY 2.0 against existing tools with explicit "build vs. contribute" rationale: **XMVB** (VBSCF/BOVB — closed-source/non-Python), **VB2000** (closed/legacy ecosystem), **CASVB** (in Molpro/OpenMolcas — post-hoc/projection VB rather than domain-constrained STO LVB), **PySCF** (`CASSCF`, `LASSCF`, `mrh` MC-PDFT — GTO-based delocalized/fragment active spaces), **BLW** (GAMESS — block-localized single-determinant/DFT), and **projection-based embedding** (Manby/Miller). Cite 1978 PHATPSY dissertation strictly as historical conceptual lineage (atom partitioning, embedded atoms, localized spin assignments), noting the modern exact-integral variational architecture replaces the legacy model-potential functional on bonded regions. |
| **4. Software design** | ~350 | Architecture and key design trade-offs: (a) Fortran 2018 + LAPACK core (`src/*.f90`) bridged in-memory via `f2py` (`_phatpsy_core`) to Python (`phatpsy/`); (b) YAML-first `CalculationDeck` + named presets (`phatpsy/presets.py`) enforcing mutually exclusive dynamic-correlation Contract C1 (`MC-PDFT`/`OO-MC-PDFT` vs. pair-domain `PT2`/`OO-PT2`) and `mask_hops` guardrails; (c) Riemannian horizontal tangent-space optimizer (`MaskedVB`) + exact joint $(\mathbf{S}_{\mathcal{B}\mathcal{B}})^{-1}$ projector (`pk_scale = 1.0`); (d) engineering infrastructure for large active spaces (Track A Fortran symmetric FCI kernel, Track B streaming `memmap` ERI); (e) local FastAPI REST/Web Console, Three.js visualizer, and automated verification harness (`~770` pytest tests, PySCF parity oracles, read-only tutorial sync checker). *(No API manual dump; link to MkDocs.)* |
| **5. Research impact statement** | ~200 | Demonstrate credible near-term significance via reproducible, benchmarked reference workflows: (a) unified 6-system small-molecule showcase (`N2`, `CO`, `NO`, `LiF` diabatic crossing, `H2O` priced localization, `EO -> AA` two-step diradical isomerization) validated against sourced ATcT/NIST benchmarks and same-basis PySCF oracles; (b) static active-site embedding benchmarks on `Ni(100)` (`CO/Ni(100)` Blyholder analysis, `NO/Ni(100)` site ordering and `CVS-ΔCASSCF` N 1s XPS vs. experiment); (c) openly accessible MkDocs + read-first JupyterLite tutorials (and NanoHUB tool if deployed prior to submission). State caveats honestly (guard-stopped OO runs; full slab reaction paths and asymptotic scaling are ongoing work, not claimed here). |
| **6. AI usage disclosure** | ~120 | Mandatory transparent disclosure per current JOSS policy: identify the generative AI coding/assistant systems and model families/versions used during PHATPSY 2.0 modernization and manuscript preparation; enumerate where used (Fortran/Python implementation, test scaffolding, documentation/notebooks, manuscript copy-editing); explicitly affirm human ownership of scientific framing, theoretical design, methodological rulings, and independent verification via PySCF oracles, finite-difference checks, and automated CI. |
| **7. Acknowledgements** | ~50 | Human contributors, historical QTP/UF context, open-source ecosystem (`NumPy`, `SciPy`, `PySCF`, `LAPACK`, `FastAPI`, `Three.js`), and any funding/compute acknowledgements. |
| **8. References** | — | `paper.bib` with verified DOIs for VB/embedding/MC-PDFT literature (Shaik/Hiberty, Song/Wu XMVB, Li/Wu VB2000, Cooper/Thorsteinsson CASVB, Mo BLW, Hermes/Gagliardi LASSCF & MC-PDFT, Sun/PySCF, Manby/Miller projection embedding, Clementi–Roetti & Thakkar STO bases, Smith 1978 dissertation, ATcT/NIST benchmarks). |

---

## §6. Timing Options Relative to Showcase Stages & NanoHUB Deployment

Per prompt instructions, JOSS submission timing is a **ruling for Jack**, not assumed here. Three concrete timing options and their trade-offs are compared below:

| Option | Target Milestone Before Submitting to JOSS | Estimated Lead Time | Pros | Cons / Risks |
| :--- | :--- | :---: | :--- | :--- |
| **Option A: Submit Soon (Post-PR #135 + Repo Hygiene)** | Close Tier 1–2 gaps (§4 items 1–11), resolve `EO -> AA` barrier approval (accepting `C2b` `DZ`-geom caveat as documented), draft `paper.md` + `paper.bib`, tag `v2.0.0`. | **~1–2 weeks** | Fastest path to archival DOI & peer-reviewed software citation (which Track 2 Methods Paper can cite); all 6 small-molecule showcase systems are already landed and synced (PRs #129–#135); avoids scope creep into Track 2 research results (JOSS explicitly does not require novel research results). | Research impact statement rests on benchmarks + reproducible workflows rather than external adoption or live hosted access; `EO -> AA` retains the `C2b` frozen-`DZ` caveat. |
| **Option B: Submit After NanoHUB Deployment (+ `EO -> AA` `DZP` Re-opt)** | Everything in Option A, **plus** containerized NanoHUB tool live with pre-loaded showcase examples and GCP `DZP` re-optimization of `EO -> AA` stationary points. | **~3–6 weeks** | **Substantially stronger Research Impact Statement** (reviewers and readers can try PHATPSY 2.0 interactively in a browser without compiling Fortran; removes the `C2b` caveat on `EO -> AA`); strengthens the solo-author adoption narrative for JOSS editors. | Delays JOSS review queue entry (JOSS reviews themselves take weeks–months); couples software-paper timing to NanoHUB packaging/deployment lead time. |
| **Option C: Wait for D4 Flagship (`NO/Ni(100)` Dissociation) & Scaling Harness** | Everything in Option B, **plus** converged `NO/Ni(100)` `TS_tilt`/`TS_diss`/MECP/IRC and multi-system scaling benchmark harness. | **Months** | Allows citing flagship heterogeneous-catalysis reaction paths and measured scaling curves. | **Misaligned with JOSS scope and the Two-Track Publication Plan (`ROADMAP.md`):** JOSS evaluates software engineering and scholarly utility, not novel catalysis results (which belong in Track 2 Methods Paper). Delays citable software DOI unnecessarily. |

---

## §7. Numbered Rulings Needed from Jack

1. **Ruling 1 — Author Metadata & Affiliation:** Confirm exact author line (`Jack A. Smith`), ORCID (`0000-0003-0488-7326`), affiliation string for `paper.md` / `CITATION.cff` (e.g., independent researcher / former affiliation / emeritus), and whether there are any human co-authors.
2. **Ruling 2 — JOSS Submission Timing (Option A vs. Option B vs. Option C):** Choose whether to proceed with **Option A** (submit after Tier 1–2 repo hygiene + `paper.md` on the current PR #135 showcase baseline), **Option B** (gate on NanoHUB deployment and/or `EO -> AA` `DZP` re-optimization), or **Option C** (wait for D4 flagship).
3. **Ruling 3 — Third-Party PDF Licensing Cleanup (`Blocker 2.2`):** Approve removing `data/1-s2.0-S0092640X74800161-main.pdf` (Elsevier 1974 Clementi–Roetti PDF) from the repository (and decide whether to scrub it from git history or only remove from `HEAD` + release archive), and confirm whether `PhD_Thesis/projectedhamilto00smit.pdf` is cleared for MIT-repo redistribution or should be excluded from the release archive.
4. **Ruling 4 — Packaging Strategy (`pyproject.toml` vs. `requirements.txt`):** Decide whether to add a `pyproject.toml` (PEP 621 dependencies + package metadata, keeping CMake for Fortran compilation) or a minimal root `requirements.txt`, and approve fixing `docs/user/getting-started/install.md` and `README.md` to match.
5. **Ruling 5 — Community & Support Channel:** Approve adding root `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` (Contributor Covenant v2.1), `.github/ISSUE_TEMPLATE/`, and `.github/PULL_REQUEST_TEMPLATE.md`, and choose the primary user support channel to advertise (GitHub Issues only vs. enabling GitHub Discussions).
6. **Ruling 6 — Exact AI Usage Disclosure Inventory:** Approve the exact list of AI tools/models and versions used across PHATPSY 2.0 development (e.g., Google Antigravity with Gemini / Claude model families) and the human-verification wording to record in `paper.md`'s mandatory `AI usage disclosure` section.
7. **Ruling 7 — `AGENTS.md` §6 Quarantine Closeout & CI Scope:** Decide whether to close the single remaining `BASELINE_QUARANTINE` entry (`tests/test_modelpot.py::test_dynamic_exponents_deck`) before tagging `v2.0.0`, and whether to add informational `pytest-cov` reporting and/or a macOS smoke-test job to `.github/workflows/ci.yml`.
8. **Ruling 8 — Release Tag & Zenodo Preparation:** Confirm the initial JOSS release tag (`v2.0.0`) and whether to connect `JackS9/phatpsy2` to Zenodo + add `CITATION.cff` and `.zenodo.json` in the pre-submission hygiene PR.

---

## §8. Recorded Rulings (Jack A. Smith, 2026-12-23)

| Ruling | Decision | Implementation Disposition |
| :-: | :--- | :--- |
| **R1** | Sole author **Jack A. Smith**, affiliation **Independent Researcher**, ORCID `0000-0003-0488-7326`. | Recorded in `CITATION.cff` and `pyproject.toml`. |
| **R2** | **Option C** — wait for flagship before JOSS submission. | No `paper.md` drafted and no JOSS submission in the hygiene PR. |
| **R3** | Remove `data/1-s2.0-S0092640X74800161-main.pdf` from `HEAD` only (no git history rewrite); keep `PhD_Thesis/projectedhamilto00smit.pdf`. | Executed via `git rm` on `chore/joss-hygiene`. |
| **R4** | Add PEP 621 `pyproject.toml` (CMake Fortran build unchanged), `__version__`, and fix `README.md` (localized-VB lead & quickstart) + `docs/user/getting-started/install.md` defects. | Implemented on `chore/joss-hygiene`. |
| **R5** | Add root `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`, and document GitHub Discussions link (enablement in GitHub Settings remains Jack's action). | Implemented on `chore/joss-hygiene`. |
| **R6** | Mandatory `AI usage disclosure` (when `paper.md` is authored): disclose **Antigravity / Gemini / Claude + Lux**, with human direction and independent human verification. | Recorded here as governing specification for future `paper.md`. |
| **R7** | Close `BASELINE_QUARANTINE` (`tests/test_modelpot.py::test_dynamic_exponents_deck`) via root-cause fix (not blind deletion); add informational `pytest-cov` and macOS smoke CI. | Root-cause fixed (`max_cycles=10` false-convergence cap + pre-Stage-5 `TFEXP` assertion), `AGENTS.md` §6 removed, informational `pytest-cov` added to `.github/workflows/ci.yml`, and dedicated `.github/workflows/macos-smoke.yml` added. |
| **R8** | Defer release tag and Zenodo archival deposit until submission; `CITATION.cff` metadata-only allowed now (no Zenodo DOI). | Metadata-only `CITATION.cff` added; no git tag or `.zenodo.json` created. |
