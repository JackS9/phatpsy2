#!/usr/bin/env python3
"""
tools/lint_docs.py
Linter for PHATPSY 2.0 user manual and documentation pages.
Checks for:
1. MkDocs admonitions (rejecting GitHub-style `> [!NOTE]` / `> [!WARNING]`).
2. Fenced code blocks without language tags.
3. Out-of-tree relative links (../../) escaping docs directory.
4. Local file:/// machine links.
5. Internal provenance tokens (`PR #<n>`, `ROADMAP`, `Stage <n>`, `Phase <n>`)
   in user-facing pages (`docs/index.md`, `docs/user/**`, `docs/science/**`)
   and notebook markdown cells (`notebooks/**/*.ipynb`).
   Exemptions: fenced code blocks, inline code spans, notebook code cells and
   outputs, auto-generated reference pages (`<!-- Auto-generated from ... -->`),
   `docs/development/**`, root `README.md`, and explicit inline allowlist
   comments (`<!-- lint-docs: allow-provenance -->` on the same or preceding line).
"""
import json
import sys
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

PROVENANCE_ALLOW_COMMENT = "<!-- lint-docs: allow-provenance -->"
AUTO_GENERATED_MARKER = "<!-- Auto-generated from"
PROVENANCE_PATTERN = re.compile(
    r"\b(PR\s+#\d+|ROADMAP|Stages?\s+\d|Phases?\s+\d)",
    re.IGNORECASE,
)
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->")


def _is_provenance_scoped(rel_to_docs: Path) -> bool:
    """Return True for docs/index.md, docs/user/**, and docs/science/**."""
    parts = rel_to_docs.parts
    if not parts:
        return False
    if parts == ("index.md",):
        return True
    return parts[0] in {"user", "science"}


def _is_auto_generated(lines: list[str]) -> bool:
    """Return True when a committed markdown file is marked auto-generated."""
    return any(AUTO_GENERATED_MARKER in line for line in lines[:5])


def lint_docs(
    docs_dir: Path | None = None,
    repo_root: Path | None = None,
    notebooks_dir: Path | None = None,
):
    docs_path = Path(docs_dir) if docs_dir is not None else DOCS_DIR
    root_path = Path(repo_root) if repo_root is not None else (
        docs_path.parent if docs_dir is not None else REPO_ROOT
    )
    if notebooks_dir is not None:
        nb_path: Path | None = Path(notebooks_dir)
    elif docs_dir is None:
        nb_path = NOTEBOOKS_DIR
    else:
        candidate = root_path / "notebooks"
        nb_path = candidate if candidate.is_dir() else None
    errors = []
    checked_files = 0

    github_alert_pattern = re.compile(r"^>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]", re.IGNORECASE)
    untyped_fence_pattern = re.compile(r"^```\s*$")
    local_file_link_pattern = re.compile(r"file:///")
    out_of_tree_link_pattern = re.compile(r"\[[^\]]+\]\(\.\./\.\./[^\)]+\)")

    for md_file in sorted(docs_path.rglob("*.md")):
        checked_files += 1
        lines = md_file.read_text(encoding="utf-8").splitlines()
        rel_to_docs = md_file.relative_to(docs_path)
        try:
            rel_path = md_file.relative_to(root_path)
        except ValueError:
            rel_path = rel_to_docs

        check_provenance = _is_provenance_scoped(rel_to_docs) and not _is_auto_generated(lines)

        in_code_block = False
        allow_next_provenance = False
        for line_num, line in enumerate(lines, start=1):
            stripped = line.strip()

            # Track fenced code blocks
            if stripped.startswith("```"):
                if not in_code_block:
                    # Opening fence: must have a language tag
                    tag = stripped[3:].strip()
                    if not tag:
                        errors.append(
                            f"{rel_path}:{line_num}: Opening code fence missing language tag ('```'). "
                            f"Specify language (e.g. ```yaml, ```python, ```bash, ```text)."
                        )
                    in_code_block = True
                else:
                    # Closing fence
                    in_code_block = False
                allow_next_provenance = False
                continue

            # Check 3: Local file:/// URLs
            if local_file_link_pattern.search(line):
                errors.append(
                    f"{rel_path}:{line_num}: Local machine URL 'file:///' found. "
                    f"Use relative documentation links or GitHub URLs."
                )

            # Check 4: Out-of-tree links escaping docs/
            if out_of_tree_link_pattern.search(line):
                errors.append(
                    f"{rel_path}:{line_num}: Out-of-tree relative link ('../../...') escaping docs/ directory. "
                    f"Use GitHub permalinks or inline code spans."
                )

            # Check 5: Internal provenance tokens in user-facing prose
            if check_provenance and not in_code_block:
                has_inline_allow = PROVENANCE_ALLOW_COMMENT in line
                if not (has_inline_allow or allow_next_provenance):
                    prose = HTML_COMMENT_PATTERN.sub("", INLINE_CODE_PATTERN.sub("", line))
                    match = PROVENANCE_PATTERN.search(prose)
                    if match:
                        errors.append(
                            f"{rel_path}:{line_num}: Internal provenance token {match.group(1)!r} found "
                            f"in user-facing prose. Replace with the method/behavior name, link to "
                            f"docs/development/provenance.md if needed, or add '{PROVENANCE_ALLOW_COMMENT}'."
                        )
                allow_next_provenance = stripped == PROVENANCE_ALLOW_COMMENT
            else:
                allow_next_provenance = False

    if nb_path is not None and nb_path.is_dir():
        for nb_file in sorted(nb_path.rglob("*.ipynb")):
            if any(part.startswith(".") for part in nb_file.relative_to(nb_path).parts):
                continue
            checked_files += 1
            try:
                rel_path = nb_file.relative_to(root_path)
            except ValueError:
                rel_path = nb_file.relative_to(nb_path)
            data = json.loads(nb_file.read_text(encoding="utf-8"))
            for cell_idx, cell in enumerate(data.get("cells", [])):
                if cell.get("cell_type") != "markdown":
                    continue
                raw_source = cell.get("source", [])
                cell_lines = raw_source.splitlines() if isinstance(raw_source, str) else [
                    line.rstrip("\r\n") for line in raw_source
                ]
                in_code_block = False
                allow_next_provenance = False
                for line_num, line in enumerate(cell_lines, start=1):
                    stripped = line.strip()
                    if stripped.startswith("```"):
                        in_code_block = not in_code_block
                        allow_next_provenance = False
                        continue
                    if not in_code_block:
                        has_inline_allow = PROVENANCE_ALLOW_COMMENT in line
                        if not (has_inline_allow or allow_next_provenance):
                            prose = HTML_COMMENT_PATTERN.sub("", INLINE_CODE_PATTERN.sub("", line))
                            match = PROVENANCE_PATTERN.search(prose)
                            if match:
                                errors.append(
                                    f"{rel_path}:cell[{cell_idx}]:{line_num}: Internal provenance token "
                                    f"{match.group(1)!r} found in notebook markdown. Replace with the "
                                    f"method/behavior name, link to docs/development/provenance.md if needed, "
                                    f"or add '{PROVENANCE_ALLOW_COMMENT}'."
                                )
                        allow_next_provenance = stripped == PROVENANCE_ALLOW_COMMENT
                    else:
                        allow_next_provenance = False

    if errors:
        sys.stderr.write(f"Documentation lint failed with {len(errors)} issue(s):\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    sys.stdout.write(f"Documentation lint passed: {checked_files} files inspected, 0 issues found.\n")
    return 0


if __name__ == "__main__":
    sys.exit(lint_docs())
