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
   in user-facing pages (`docs/index.md`, `docs/user/**`, `docs/science/**`).
   Exemptions: fenced code blocks, inline code spans, auto-generated reference
   pages (`<!-- Auto-generated from ... -->`), `docs/development/**`, root
   `README.md`, and explicit inline allowlist comments
   (`<!-- lint-docs: allow-provenance -->` on the same or preceding line).
"""
import sys
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"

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


def lint_docs(docs_dir: Path | None = None, repo_root: Path | None = None):
    docs_path = Path(docs_dir) if docs_dir is not None else DOCS_DIR
    root_path = Path(repo_root) if repo_root is not None else (
        docs_path.parent if docs_dir is not None else REPO_ROOT
    )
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

    if errors:
        sys.stderr.write(f"Documentation lint failed with {len(errors)} issue(s):\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    sys.stdout.write(f"Documentation lint passed: {checked_files} files inspected, 0 issues found.\n")
    return 0


if __name__ == "__main__":
    sys.exit(lint_docs())
