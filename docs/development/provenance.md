# Developer Notes & Provenance

The user manual and science pages describe **PHATPSY 2.0**'s current behavior, methods, and known limits without embedding internal roadmap phases, stage numbers, or pull-request history. Contributors looking for design rationale, historical milestones, or audit records can follow the links below.

## Primary Project Records

- **[Development Roadmap (`ROADMAP.md`)](https://github.com/JackS9/phatpsy2/blob/master/ROADMAP.md)** — Active project goals, open model items, and milestone status.
- **[Archived Roadmap History (`ROADMAP_HISTORY.md`)](https://github.com/JackS9/phatpsy2/blob/master/ROADMAP_HISTORY.md)** — Completed milestone log from earlier development phases.
- **[Plans of Record (`docs/development/`)](https://github.com/JackS9/phatpsy2/tree/master/docs/development)** — Staged implementation plans, design notes, and diagnostic audits (kept out of the published site navigation).
- **[Pull Request History](https://github.com/JackS9/phatpsy2/pulls?q=is%3Apr+is%3Aclosed)** — Merged pull requests, review discussions, and commit-level provenance on GitHub.

## Selected Design Notes & Plans of Record

These documents remain on GitHub under `docs/development/` (not in the site navigation):

| Topic | Document on GitHub |
| :--- | :--- |
| **Masked orbital optimization** | [`masked-orbital-optimization-plan.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/masked-orbital-optimization-plan.md) |
| **Dynamic correlation overview** | [`dynamic-correlation-build-plan.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/dynamic-correlation-build-plan.md) |
| **MC-PDFT & OO-MC-PDFT** | [`mc-pdft-design-note.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/mc-pdft-design-note.md), [`oo-mc-pdft-design-note.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/oo-mc-pdft-design-note.md) |
| **Pair-domain PT2 & OO-PT2** | [`pair-domain-pt2-design-note.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/pair-domain-pt2-design-note.md), [`pair-domain-pt2-stage3c-design-note.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/pair-domain-pt2-stage3c-design-note.md) |
| **Exact-integral spectator embedding** | [`env-model-exact-integrals-plan.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/env-model-exact-integrals-plan.md) |
| **Heritage SCF convergence & exponent studies** | [`scf-convergence-plan.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/scf-convergence-plan.md) |
| **REST API & Web Console** | [`rest-api-implementation-plan.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/rest-api-implementation-plan.md) |
| **Tutorial synchronization & notebook refresh** | [`tutorial-surfaces-synchronization-audit.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/tutorial-surfaces-synchronization-audit.md), [`notebook-refresh-plan.md`](https://github.com/JackS9/phatpsy2/blob/master/docs/development/notebook-refresh-plan.md) |

## Automated Documentation Provenance Check

`tools/lint_docs.py` checks `docs/index.md`, `docs/user/**`, `docs/science/**`, and markdown cells of `notebooks/**/*.ipynb` for stray provenance tokens (`PR #<n>`, `ROADMAP`, `Stage <n>`, `Phase <n>`) outside fenced code blocks and inline code. Pages under `docs/development/**`, notebook code cells/outputs, and the repository root `README.md` are exempt. See [Contributing & Workflow](contributing.md#4-documentation-build-lint-checks) for the local lint command and allowlist mechanism.
