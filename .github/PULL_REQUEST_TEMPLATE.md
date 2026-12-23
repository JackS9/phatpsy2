## Summary
- Briefly describe what this PR changes and why.

## Type of Change
- [ ] Bug fix
- [ ] New feature / scientific method
- [ ] Documentation / tutorial update
- [ ] CI / build / repository hygiene

## Verification Evidence
Paste the summary output of the checks run on the final commit:
- [ ] `./make_build_test.sh` (or `pytest` output for Python-only changes)
- [ ] `tools/lint_docs.py` & `tools/check_tutorial_sync.py` (for docs/tutorial changes)
- [ ] `mkdocs build --strict` (for docs changes)

```text
# Paste verification summary line(s) here
```

## Checklist
- [ ] Atomic units (Hartrees, Bohrs) preserved; no silent approximations introduced.
- [ ] Documentation updated in sync with any CLI, YAML, or public Python API changes (or N/A noted above).
- [ ] No hand-edits to generated basis files (`phatpsy/data/*.json`).
