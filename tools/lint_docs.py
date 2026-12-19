#!/usr/bin/env python3
r"""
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
6. Display math (`$$...$$`) block isolation (blank line before and after, no
   trailing/leading prose on `$$` lines, no unclosed `$$` blocks).
7. Markdown table column-count integrity (catching unescaped `|` in table math
   that breaks table headers or corrupts rows, while exempting `|` inside
   inline code spans) and blank line before table headers.
8. Unbalanced single `$` delimiters across paragraph blocks in prose and per-row
   in tables (exempting fenced code blocks, inline code spans, escaped `\$`, and
   `<!-- lint-docs: allow-math -->`).
9. MathJax 3 `tex-mml-chtml` macro and environment allowlist across `docs/**/*.md`,
   `notebooks/**/*.ipynb` markdown cells, and `phatpsy/**/*.py` docstrings
   (Markdown `$...$`/`$$...$$`/`\(...\)`/`\[...\]`, including multi-line inline
   `$...$` spans within a paragraph, plus RST `:math:` roles and `.. math::`
   directives). Intentionally stricter than MathJax runtime `autoload` for
   deterministic rendering; flags undefined/unloaded macros, unsupported
   environments, and alphabetic `\macro` calls inside `\text{...}` where
   `textmacros` is not loaded (exempting `<!-- lint-docs: allow-math -->`).
"""
import ast
import json
import sys
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
PHATPSY_DIR = REPO_ROOT / "phatpsy"

PROVENANCE_ALLOW_COMMENT = "<!-- lint-docs: allow-provenance -->"
MATH_ALLOW_COMMENT = "<!-- lint-docs: allow-math -->"
AUTO_GENERATED_MARKER = "<!-- Auto-generated from"
PROVENANCE_PATTERN = re.compile(
    r"\b(PR\s+#\d+|ROADMAP|Stages?\s+\d|Phases?\s+\d)",
    re.IGNORECASE,
)
DOUBLE_INLINE_CODE_PATTERN = re.compile(r"``.*?``")
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->")
FENCE_PATTERN = re.compile(r"^(`{3,}|~{3,})(.*)$")
TABLE_SEP_PATTERN = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
ATX_HEADING_PATTERN = re.compile(r"^#{1,6}\s")
UNESCAPED_DOUBLE_DOLLAR_PATTERN = re.compile(r"(?<!\\)\$\$")
ESCAPED_DOLLAR_PATTERN = re.compile(r"\\\$")
MATH_MACRO_PATTERN = re.compile(r"\\([A-Za-z]+|[^A-Za-z\s])")
MATH_ENV_PATTERN = re.compile(r"\\(?:begin|end)\{([^}]+)\}")
MATH_TEXT_BOX_PATTERN = re.compile(r"\\(?:text(?:rm|bf|it|tt|sf)?|mbox|hbox)\{([^{}]*)\}")
ALPHA_MACRO_PATTERN = re.compile(r"\\[A-Za-z]+")
RST_INLINE_MATH_PATTERN = re.compile(r":math:`([^`]+)`")
RST_MATH_DIRECTIVE_PATTERN = re.compile(r"^(\s*)\.\.\s+math::(.*)$")
RST_DIRECTIVE_OPTION_PATTERN = re.compile(r"^\s*:[A-Za-z0-9_-]+:")

# Macros and environments that rely on an optional MathJax 3 extension explicitly
# loaded in docs/javascripts/mathjax.js (verified bidirectionally in
# tests/test_docs_examples.py).
MATHJAX_CONFIGURED_MACROS: dict[str, str] = {
    r"\boldsymbol": "[tex]/boldsymbol",
}
MATHJAX_CONFIGURED_ENVS: dict[str, str] = {}

# Curated allowlist of MathJax 3 tex-mml-chtml (base + ams) macros and symbols.
# Optional extensions (e.g. braket, mhchem, amscd, boldsymbol) are intentionally
# excluded from BASE_MATH_MACROS so rendering never depends on MathJax autoload.
BASE_MATH_MACROS: frozenset[str] = frozenset(
    {
        # Control symbols & spacing
        r"\!", r"\,", r"\:", r"\;", r"\ ", r"\\", r"\{", r"\}", r"\|",
        r"\%", r"\_", r"\&", r"\#", r"\$",
        # Greek lowercase
        r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon",
        r"\zeta", r"\eta", r"\theta", r"\vartheta", r"\iota", r"\kappa",
        r"\lambda", r"\mu", r"\nu", r"\xi", r"\pi", r"\varpi", r"\rho",
        r"\varrho", r"\sigma", r"\varsigma", r"\tau", r"\upsilon", r"\phi",
        r"\varphi", r"\chi", r"\psi", r"\omega",
        # Greek uppercase
        r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi",
        r"\Sigma", r"\Upsilon", r"\Phi", r"\Psi", r"\Omega",
        # Fonts & text boxes (base + ams)
        r"\mathrm", r"\mathbf", r"\mathit", r"\mathsf", r"\mathtt",
        r"\mathcal", r"\mathbb", r"\mathfrak",
        r"\rm", r"\bf", r"\it", r"\sf", r"\tt",
        r"\text", r"\textrm", r"\textbf", r"\textit", r"\textsf", r"\texttt",
        r"\mbox", r"\hbox", r"\operatorname", r"\displaystyle", r"\textstyle",
        r"\scriptstyle", r"\scriptscriptstyle",
        # Structure, fractions, roots, binomials, stacks, accents
        r"\begin", r"\end", r"\frac", r"\dfrac", r"\tfrac", r"\binom",
        r"\sqrt", r"\substack", r"\stackrel", r"\overset", r"\underset",
        r"\underbrace", r"\overbrace", r"\overline", r"\underline",
        r"\widehat", r"\widetilde", r"\hat", r"\tilde", r"\bar", r"\vec",
        r"\dot", r"\ddot", r"\check", r"\acute", r"\grave", r"\breve",
        r"\phantom", r"\hphantom", r"\vphantom", r"\not", r"\limits", r"\nolimits",
        # Delimiters & sizing
        r"\left", r"\right", r"\big", r"\Big", r"\bigg", r"\Bigg",
        r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\biggl", r"\biggr",
        r"\langle", r"\rangle", r"\lvert", r"\rvert", r"\lVert", r"\rVert",
        r"\vert", r"\Vert", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil",
        r"\backslash", r"\middle",
        # Spacing
        r"\quad", r"\qquad", r"\enspace", r"\thinspace", r"\medspace",
        r"\thickspace", r"\negthinspace", r"\hspace", r"\hfill",
        # Big operators & calculus
        r"\sum", r"\prod", r"\coprod", r"\int", r"\iint", r"\iiint", r"\oint",
        r"\bigoplus", r"\bigotimes", r"\bigodot", r"\bigcup", r"\bigcap",
        r"\bigvee", r"\bigwedge", r"\partial", r"\nabla", r"\infty",
        # Named functions & operators
        r"\sin", r"\cos", r"\tan", r"\cot", r"\sec", r"\csc",
        r"\arcsin", r"\arccos", r"\arctan", r"\sinh", r"\cosh", r"\tanh",
        r"\exp", r"\ln", r"\log", r"\det", r"\dim", r"\ker", r"\hom",
        r"\arg", r"\deg", r"\gcd", r"\min", r"\max", r"\inf", r"\sup",
        r"\lim", r"\limsup", r"\liminf", r"\Pr", r"\bmod", r"\pmod",
        # Binary operators & symbols
        r"\pm", r"\mp", r"\times", r"\div", r"\cdot", r"\ast", r"\star",
        r"\circ", r"\bullet", r"\oplus", r"\ominus", r"\otimes", r"\oslash",
        r"\odot", r"\dagger", r"\ddagger", r"\cup", r"\cap", r"\setminus",
        r"\wedge", r"\vee", r"\forall", r"\exists", r"\neg", r"\lnot",
        r"\top", r"\bot", r"\perp", r"\parallel", r"\angle", r"\triangle",
        r"\ell", r"\hbar", r"\Re", r"\Im", r"\wp", r"\emptyset", r"\varnothing",
        r"\prime", r"\dots", r"\cdots", r"\ldots", r"\vdots", r"\ddots",
        r"\therefore", r"\because", r"\square", r"\blacksquare",
        # Relations
        r"\le", r"\leq", r"\ge", r"\geq", r"\ll", r"\gg", r"\ne", r"\neq",
        r"\equiv", r"\approx", r"\sim", r"\simeq", r"\cong", r"\propto",
        r"\asymp", r"\doteq", r"\lesssim", r"\gtrsim", r"\prec", r"\preceq",
        r"\succ", r"\succeq", r"\subset", r"\subseteq", r"\supset", r"\supseteq",
        r"\in", r"\ni", r"\notin", r"\mid", r"\nmid", r"\models", r"\vdash",
        # Arrows
        r"\to", r"\gets", r"\rightarrow", r"\leftarrow", r"\leftrightarrow",
        r"\Rightarrow", r"\Leftarrow", r"\Leftrightarrow", r"\mapsto",
        r"\longmapsto", r"\longrightarrow", r"\longleftarrow",
        r"\longleftrightarrow", r"\Longrightarrow", r"\Longleftarrow",
        r"\Longleftrightarrow", r"\implies", r"\impliedby", r"\iff",
        r"\uparrow", r"\downarrow", r"\updownarrow", r"\Uparrow", r"\Downarrow",
        r"\nearrow", r"\searrow", r"\swarrow", r"\nwarrow",
        r"\xrightarrow", r"\xleftarrow", r"\rightleftharpoons",
        r"\hookrightarrow", r"\hookleftarrow",
        # Tagging / equation control
        r"\tag", r"\notag", r"\nonumber", r"\label", r"\ref", r"\eqref",
    }
)

ALLOWED_MATH_MACROS: frozenset[str] = BASE_MATH_MACROS | frozenset(MATHJAX_CONFIGURED_MACROS)

BASE_MATH_ENVS: frozenset[str] = frozenset(
    {
        "cases", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix",
        "matrix", "smallmatrix", "align", "align*", "aligned",
        "equation", "equation*", "gather", "gather*", "gathered",
        "multline", "multline*", "split", "array", "subarray",
        "eqnarray", "eqnarray*",
    }
)

ALLOWED_MATH_ENVS: frozenset[str] = BASE_MATH_ENVS | frozenset(MATHJAX_CONFIGURED_ENVS)


def _mask_inline_code_and_comments(line: str) -> str:
    """Remove HTML comments and mask inline code spans (preserving spacing)."""
    out = HTML_COMMENT_PATTERN.sub("", line)
    out = DOUBLE_INLINE_CODE_PATTERN.sub(lambda m: " " * len(m.group(0)), out)
    out = INLINE_CODE_PATTERN.sub(lambda m: " " * len(m.group(0)), out)
    return out


def _split_md_table_cells(line: str) -> list[str]:
    """Split a Markdown table row on unescaped `|` outside inline code spans."""
    masked = _mask_inline_code_and_comments(line).strip()
    if masked.startswith("|"):
        masked = masked[1:]
    if masked.endswith("|") and not masked.endswith(r"\|"):
        masked = masked[:-1]
    return re.split(r"(?<!\\)(?:\\\\)*\|", masked)


def _check_math_and_tables(lines: list[str], rel_path: Path, errors: list[str]) -> None:
    """Check display math isolation, table column integrity, and paragraph-level `$` parity."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_display_math = False
    display_math_start = 0
    allow_next_math = False
    para_dollar_count = 0
    para_first_dollar_line = 0

    def _flush_para() -> None:
        nonlocal para_dollar_count, para_first_dollar_line
        if para_dollar_count % 2 != 0:
            errors.append(
                f"{rel_path}:{para_first_dollar_line}: Unbalanced '$' math delimiter in paragraph. "
                f"Escape literal currency as '\\$', wrap shell variables in backticks, "
                f"or add '{MATH_ALLOW_COMMENT}'."
            )
        para_dollar_count = 0
        para_first_dollar_line = 0

    n = len(lines)
    for idx, line in enumerate(lines):
        line_num = idx + 1
        stripped = line.strip()

        fence_match = FENCE_PATTERN.match(stripped)
        if fence_match:
            _flush_para()
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not fence_match.group(2).strip():
                in_fence = False
                fence_char = ""
                fence_len = 0
            allow_next_math = False
            continue

        if in_fence:
            continue

        has_inline_allow = MATH_ALLOW_COMMENT in line
        skip_math = has_inline_allow or allow_next_math
        allow_next_math = stripped == MATH_ALLOW_COMMENT

        masked = _mask_inline_code_and_comments(line)
        masked_stripped = masked.strip()
        prev_blank = (idx == 0) or (lines[idx - 1].strip() == "")
        next_blank = (idx + 1 == n) or (lines[idx + 1].strip() == "")

        if in_display_math:
            _flush_para()
            if UNESCAPED_DOUBLE_DOLLAR_PATTERN.search(masked):
                in_display_math = False
                if not skip_math:
                    if not masked_stripped.endswith("$$"):
                        errors.append(
                            f"{rel_path}:{line_num}: Display math closing '$$' has trailing text on the same line. "
                            f"Place '$$' on its own blank-line-delimited block."
                        )
                    if not next_blank:
                        errors.append(
                            f"{rel_path}:{line_num}: Display math closing '$$' must be followed by a blank line "
                            f"for pymdownx.arithmatex block rendering."
                        )
            continue

        # Check 6: Display math `$$` block isolation
        dd_matches = list(UNESCAPED_DOUBLE_DOLLAR_PATTERN.finditer(masked))
        if dd_matches:
            _flush_para()
            if not skip_math:
                if masked_stripped.startswith("$$"):
                    leading_spaces = len(line) - len(line.lstrip(" "))
                    if "\t" in line[:leading_spaces + 1] or leading_spaces % 4 != 0:
                        errors.append(
                            f"{rel_path}:{line_num}: Display math '$$' indentation ({leading_spaces} spaces) "
                            f"must be a multiple of 4 spaces (0 top-level, 4 in list/admonition, 8 in nested list) "
                            f"for Python-Markdown + pymdownx.arithmatex block recognition."
                        )
                    if len(dd_matches) >= 2:
                        if not masked_stripped.endswith("$$"):
                            errors.append(
                                f"{rel_path}:{line_num}: Single-line display math '$$...$$' has trailing text "
                                f"after closing '$$'."
                            )
                        if not prev_blank:
                            errors.append(
                                f"{rel_path}:{line_num}: Display math '$$...$$' must be preceded by a blank line "
                                f"(otherwise pymdownx.arithmatex falls back to inline math with stray '$')."
                            )
                        if not next_blank:
                            errors.append(
                                f"{rel_path}:{line_num}: Display math '$$...$$' must be followed by a blank line "
                                f"(otherwise pymdownx.arithmatex falls back to inline math or merges adjacent blocks)."
                            )
                    else:
                        in_display_math = True
                        display_math_start = line_num
                        if not prev_blank:
                            errors.append(
                                f"{rel_path}:{line_num}: Multi-line display math opening '$$' must be preceded by "
                                f"a blank line for pymdownx.arithmatex block rendering."
                            )
                else:
                    if len(dd_matches) == 1:
                        in_display_math = True
                        display_math_start = line_num
                    errors.append(
                        f"{rel_path}:{line_num}: Display math '$$' must appear on its own blank-line-delimited "
                        f"block, not inline with prose."
                    )
            else:
                if len(dd_matches) == 1:
                    in_display_math = True
                    display_math_start = line_num
            continue

        # Check 7: Markdown table column integrity (detects unescaped `|` in table math)
        if TABLE_SEP_PATTERN.match(stripped):
            _flush_para()
            sep_cols = len(_split_md_table_cells(line))
            if idx > 0:
                hdr_line = lines[idx - 1]
                hdr_cols = len(_split_md_table_cells(hdr_line))
                if hdr_cols != sep_cols:
                    hint = (
                        " Use \\lvert...\\rvert, \\vert, or \\mid instead of '|' inside table math."
                        if "$" in _mask_inline_code_and_comments(hdr_line)
                        else ""
                    )
                    errors.append(
                        f"{rel_path}:{line_num - 1}: Table header has {hdr_cols} columns but separator has "
                        f"{sep_cols} columns (table will fail to render).{hint}"
                    )
                if idx >= 2 and lines[idx - 2].strip() != "":
                    errors.append(
                        f"{rel_path}:{line_num - 1}: Markdown table header must be preceded by a blank line."
                    )
            j = idx + 1
            while j < n and lines[j].strip().startswith("|"):
                row_cols = len(_split_md_table_cells(lines[j]))
                if row_cols != sep_cols:
                    hint = (
                        " Use \\lvert...\\rvert, \\vert, or \\mid instead of '|' inside table math."
                        if "$" in _mask_inline_code_and_comments(lines[j])
                        else ""
                    )
                    errors.append(
                        f"{rel_path}:{j + 1}: Table row has {row_cols} columns but separator has "
                        f"{sep_cols} columns.{hint}"
                    )
                j += 1
            continue

        if not stripped:
            _flush_para()
            continue

        # Single-line block boundaries (table rows and ATX headings) check `$` parity per line
        if stripped.startswith("|") or ATX_HEADING_PATTERN.match(stripped):
            _flush_para()
            if not skip_math and "$" in masked:
                cleaned = ESCAPED_DOLLAR_PATTERN.sub("", masked).replace("$$", "")
                if cleaned.count("$") % 2 != 0:
                    errors.append(
                        f"{rel_path}:{line_num}: Unbalanced '$' math delimiter on line. "
                        f"Escape literal currency as '\\$', wrap shell variables in backticks, "
                        f"or add '{MATH_ALLOW_COMMENT}'."
                    )
            continue

        # Check 8: Unbalanced single `$` delimiters (paragraph-block parity)
        if not skip_math and "$" in masked:
            cleaned = ESCAPED_DOLLAR_PATTERN.sub("", masked).replace("$$", "")
            cnt = cleaned.count("$")
            if cnt:
                if para_dollar_count == 0:
                    para_first_dollar_line = line_num
                para_dollar_count += cnt

    _flush_para()

    if in_display_math:
        errors.append(
            f"{rel_path}:{display_math_start}: Unclosed multi-line display math '$$' block."
        )


def _extract_math_spans(lines: list[str]) -> list[tuple[int, str]]:
    """Extract (start_line_num, math_content) spans from markdown lines, supporting
    multi-line display `$$...$$` blocks and multi-line inline `$...$` spans within
    the same paragraph, while skipping fences, inline code, HTML comments, escaped
    `\\$`, and lines exempted by MATH_ALLOW_COMMENT."""
    spans: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_display = False
    display_skip = False
    allow_next_math = False
    in_inline_dollar = False
    inline_start_line = 0
    inline_skip = False
    inline_parts: list[str] = []

    def _reset_inline() -> None:
        nonlocal in_inline_dollar, inline_start_line, inline_skip
        in_inline_dollar = False
        inline_start_line = 0
        inline_skip = False
        inline_parts.clear()

    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        fm = FENCE_PATTERN.match(stripped)
        if fm:
            _reset_inline()
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not fm.group(2).strip():
                in_fence = False
                fence_char = ""
                fence_len = 0
            allow_next_math = False
            continue

        if in_fence:
            continue

        has_inline_allow = MATH_ALLOW_COMMENT in raw_line
        skip_math = has_inline_allow or allow_next_math
        allow_next_math = stripped == MATH_ALLOW_COMMENT

        line = _mask_inline_code_and_comments(raw_line)

        if in_display:
            _reset_inline()
            m = UNESCAPED_DOUBLE_DOLLAR_PATTERN.search(line)
            if m:
                before = line[: m.start()]
                if not (display_skip or skip_math) and before.strip():
                    spans.append((idx, before))
                in_display = False
                display_skip = False
                line = line[m.end() :]
            else:
                if not (display_skip or skip_math) and line.strip():
                    spans.append((idx, line))
                continue

        if not stripped:
            _reset_inline()
            continue

        is_single_line_block = (
            stripped.startswith("|")
            or bool(TABLE_SEP_PATTERN.match(stripped))
            or bool(ATX_HEADING_PATTERN.match(stripped))
        )
        if is_single_line_block or UNESCAPED_DOUBLE_DOLLAR_PATTERN.search(line):
            _reset_inline()

        pos = 0
        n = len(line)

        if in_inline_dollar:
            end = 0
            found = -1
            while end < n:
                if line[end] == "\\" and end + 1 < n:
                    end += 2
                    continue
                if line[end] == "$":
                    found = end
                    break
                end += 1
            if found != -1:
                inline_parts.append(line[:found])
                if not (inline_skip or skip_math):
                    spans.append((inline_start_line, "\n".join(inline_parts)))
                _reset_inline()
                pos = found + 1
            else:
                inline_parts.append(line)
                inline_skip = inline_skip or skip_math
                continue

        while pos < n:
            if line[pos] == "\\" and pos + 1 < n and line[pos + 1] == "$":
                pos += 2
                continue
            if line.startswith("$$", pos):
                end = line.find("$$", pos + 2)
                while end != -1 and end > 0 and line[end - 1] == "\\":
                    end = line.find("$$", end + 2)
                if end != -1:
                    if not skip_math:
                        spans.append((idx, line[pos + 2 : end]))
                    pos = end + 2
                    continue
                in_display = True
                display_skip = skip_math
                rest = line[pos + 2 :]
                if not skip_math and rest.strip():
                    spans.append((idx, rest))
                break
            if line.startswith(r"\[", pos):
                end = line.find(r"\]", pos + 2)
                if end != -1:
                    if not skip_math:
                        spans.append((idx, line[pos + 2 : end]))
                    pos = end + 2
                    continue
            if line.startswith(r"\(", pos):
                end = line.find(r"\)", pos + 2)
                if end != -1:
                    if not skip_math:
                        spans.append((idx, line[pos + 2 : end]))
                    pos = end + 2
                    continue
            if line[pos] == "$":
                end = pos + 1
                found = -1
                while end < n:
                    if line[end] == "\\" and end + 1 < n:
                        end += 2
                        continue
                    if line[end] == "$":
                        found = end
                        break
                    end += 1
                if found != -1:
                    if not skip_math:
                        spans.append((idx, line[pos + 1 : found]))
                    pos = found + 1
                    continue
                if not is_single_line_block:
                    in_inline_dollar = True
                    inline_start_line = idx
                    inline_skip = skip_math
                    inline_parts = [line[pos + 1 :]]
                break
            pos += 1

        if is_single_line_block:
            _reset_inline()

    return spans


def _extract_rst_math_spans(lines: list[str]) -> list[tuple[int, str]]:
    """Extract (start_line_num, math_content) spans from reStructuredText `:math:`
    inline roles and `.. math::` directive blocks in Python docstrings."""
    spans: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    allow_next_math = False
    i = 0
    n = len(lines)

    while i < n:
        raw_line = lines[i]
        line_num = i + 1
        stripped = raw_line.strip()

        fm = FENCE_PATTERN.match(stripped)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not fm.group(2).strip():
                in_fence = False
                fence_char = ""
                fence_len = 0
            allow_next_math = False
            i += 1
            continue

        if in_fence:
            i += 1
            continue

        has_inline_allow = MATH_ALLOW_COMMENT in raw_line
        skip_math = has_inline_allow or allow_next_math
        allow_next_math = stripped == MATH_ALLOW_COMMENT

        dm = RST_MATH_DIRECTIVE_PATTERN.match(raw_line)
        if dm:
            base_indent = len(dm.group(1))
            inline_arg = dm.group(2).strip()
            block_lines: list[str] = []
            block_start = line_num
            if inline_arg:
                block_lines.append(inline_arg)
            j = i + 1
            in_options = True
            while j < n:
                nxt = lines[j]
                if not nxt.strip():
                    if block_lines:
                        block_lines.append("")
                    j += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                if nxt_indent <= base_indent:
                    break
                if in_options and RST_DIRECTIVE_OPTION_PATTERN.match(nxt):
                    j += 1
                    continue
                in_options = False
                if not block_lines:
                    block_start = j + 1
                block_lines.append(nxt)
                j += 1
            if not skip_math and any(bl.strip() for bl in block_lines):
                spans.append((block_start, "\n".join(block_lines)))
            i = j
            continue

        if not skip_math and ":math:`" in raw_line:
            for rm in RST_INLINE_MATH_PATTERN.finditer(raw_line):
                spans.append((line_num, rm.group(1)))

        i += 1

    return spans


def _check_math_macro_spans(
    spans: list[tuple[int, str]],
    location_prefix: str,
    errors: list[str],
) -> None:
    """Validate extracted (start_line_num, content) math spans against Check 9."""
    for start_line, content in spans:
        # 9a. Flag alphabetic macros nested inside \text{...} (textmacros is not loaded)
        for tm in MATH_TEXT_BOX_PATTERN.finditer(content):
            for nested in ALPHA_MACRO_PATTERN.finditer(tm.group(1)):
                tok = nested.group(0)
                line_num = start_line + content[: tm.start(1) + nested.start()].count("\n")
                errors.append(
                    f"{location_prefix}:{line_num}: LaTeX macro '{tok}' inside '\\text{{...}}' is not "
                    f"expanded by MathJax 3 without 'textmacros' (renders literally as '{tok}'). "
                    f"Use a Unicode character (e.g. 'Å') or math-mode macro outside '\\text{{...}}', "
                    f"or add '{MATH_ALLOW_COMMENT}'."
                )

        # 9b. Flag unsupported \begin{env} / \end{env}
        for em in MATH_ENV_PATTERN.finditer(content):
            env = em.group(1)
            if env not in ALLOWED_MATH_ENVS:
                line_num = start_line + content[: em.start()].count("\n")
                errors.append(
                    f"{location_prefix}:{line_num}: Unsupported MathJax 3 environment '{env}' "
                    f"(MathJax runtime autoload is intentionally not relied upon for deterministic rendering). "
                    f"Use a supported base/ams environment, or to enable an optional package: "
                    f"add '[tex]/<pkg>' to loader.load and '<pkg>' to tex.packages['[+]'] in "
                    f"docs/javascripts/mathjax.js and register '{env}': '[tex]/<pkg>' in "
                    f"MATHJAX_CONFIGURED_ENVS in tools/lint_docs.py, or add '{MATH_ALLOW_COMMENT}'."
                )

        # 9c. Flag macros outside ALLOWED_MATH_MACROS
        for mm in MATH_MACRO_PATTERN.finditer(content):
            macro = "\\" + mm.group(1)
            if macro not in ALLOWED_MATH_MACROS:
                line_num = start_line + content[: mm.start()].count("\n")
                errors.append(
                    f"{location_prefix}:{line_num}: LaTeX macro '{macro}' is not in the MathJax 3 "
                    f"tex-mml-chtml allowlist (MathJax runtime autoload is intentionally not relied upon "
                    f"for deterministic rendering). Replace with a supported base/ams macro, or to enable "
                    f"an optional package: add '[tex]/<pkg>' to loader.load and '<pkg>' to "
                    f"tex.packages['[+]'] in docs/javascripts/mathjax.js and register "
                    f"r'{macro}': '[tex]/<pkg>' in MATHJAX_CONFIGURED_MACROS in tools/lint_docs.py, "
                    f"or add '{MATH_ALLOW_COMMENT}'."
                )


def _check_math_macros(lines: list[str], location_prefix: str, errors: list[str]) -> None:
    """Check 9: Validate LaTeX macros and environments against MathJax 3 tex-mml-chtml allowlist."""
    _check_math_macro_spans(_extract_math_spans(lines), location_prefix, errors)


def _iter_python_docstrings(py_file: Path) -> list[tuple[str, int, str]]:
    """Return (qualname, start_lineno, raw_docstring) for all docstrings in a Python file."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    results: list[tuple[str, int, str]] = []

    def _visit(node: ast.AST, prefix: str) -> None:
        body = getattr(node, "body", None)
        if not body:
            return
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            qualname = prefix or "<module>"
            results.append((qualname, first.lineno, first.value.value))
        for child in body:
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                child_name = f"{prefix}.{child.name}" if prefix else child.name
                _visit(child, child_name)

    _visit(tree, "")
    return results


def parse_mathjax_js_config(js_text: str) -> tuple[set[str], set[str]]:
    """Parse loader.load extensions and tex.packages['[+]'] names from docs/javascripts/mathjax.js."""
    load_match = re.search(
        r"""load\s*:\s*\[\s*((?:['"][^'"]*['"]\s*,?\s*)*)\]""",
        js_text,
        re.DOTALL,
    )
    loaded_exts = (
        set(re.findall(r"""['"]([^'"]+)['"]""", load_match.group(1)))
        if load_match
        else set()
    )
    pkg_match = re.search(
        r"""packages\s*:\s*\{[^}]*['"]\[\+\]['"]\s*:\s*\[\s*((?:['"][^'"]*['"]\s*,?\s*)*)\]""",
        js_text,
        re.DOTALL,
    )
    enabled_pkgs = (
        set(re.findall(r"""['"]([^'"]+)['"]""", pkg_match.group(1)))
        if pkg_match
        else set()
    )
    return loaded_exts, enabled_pkgs


def validate_mathjax_config(
    js_text: str,
    configured_macros: dict[str, str] | None = None,
    configured_envs: dict[str, str] | None = None,
) -> list[str]:
    """Verify bidirectional consistency between docs/javascripts/mathjax.js and
    MATHJAX_CONFIGURED_MACROS / MATHJAX_CONFIGURED_ENVS."""
    macros = MATHJAX_CONFIGURED_MACROS if configured_macros is None else configured_macros
    envs = MATHJAX_CONFIGURED_ENVS if configured_envs is None else configured_envs
    loaded_exts, enabled_pkgs = parse_mathjax_js_config(js_text)
    issues: list[str] = []

    # 1. loader.load <-> tex.packages["[+]"] consistency
    loaded_pkg_names: set[str] = set()
    for ext in sorted(loaded_exts):
        if not ext.startswith("[tex]/"):
            issues.append(f"loader.load entry {ext!r} does not use '[tex]/<pkg>' format.")
            continue
        pkg = ext.split("/", 1)[1]
        loaded_pkg_names.add(pkg)
        if pkg not in enabled_pkgs:
            issues.append(
                f"Extension {ext!r} is in loader.load but {pkg!r} is missing from tex.packages['[+]']."
            )
    for pkg in sorted(enabled_pkgs - loaded_pkg_names):
        issues.append(
            f"Package {pkg!r} is in tex.packages['[+]'] but '[tex]/{pkg}' is missing from loader.load."
        )

    # 2. Forward: configured macros/envs -> mathjax.js (and disjoint from BASE_*)
    referenced_exts: set[str] = set()
    for macro, ext in sorted(macros.items()):
        referenced_exts.add(ext)
        if macro in BASE_MATH_MACROS:
            issues.append(
                f"Macro {macro!r} is in both BASE_MATH_MACROS and MATHJAX_CONFIGURED_MACROS."
            )
        pkg = ext.split("/", 1)[-1]
        if ext not in loaded_exts:
            issues.append(
                f"Macro {macro!r} requires {ext!r} in docs/javascripts/mathjax.js loader.load."
            )
        if pkg not in enabled_pkgs:
            issues.append(
                f"Macro {macro!r} requires {pkg!r} in docs/javascripts/mathjax.js tex.packages['[+]']."
            )

    for env, ext in sorted(envs.items()):
        referenced_exts.add(ext)
        if env in BASE_MATH_ENVS:
            issues.append(
                f"Environment {env!r} is in both BASE_MATH_ENVS and MATHJAX_CONFIGURED_ENVS."
            )
        pkg = ext.split("/", 1)[-1]
        if ext not in loaded_exts:
            issues.append(
                f"Environment {env!r} requires {ext!r} in docs/javascripts/mathjax.js loader.load."
            )
        if pkg not in enabled_pkgs:
            issues.append(
                f"Environment {env!r} requires {pkg!r} in docs/javascripts/mathjax.js tex.packages['[+]']."
            )

    # 3. Reverse: every loaded extension in mathjax.js must be referenced by at least one configured macro/env
    for ext in sorted(loaded_exts - referenced_exts):
        issues.append(
            f"Extension {ext!r} is loaded in docs/javascripts/mathjax.js but has no entry in "
            f"MATHJAX_CONFIGURED_MACROS or MATHJAX_CONFIGURED_ENVS."
        )

    return issues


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
    python_dir: Path | None = None,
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
    if python_dir is not None:
        py_path: Path | None = Path(python_dir)
    elif docs_dir is None:
        py_path = PHATPSY_DIR
    else:
        candidate = root_path / "phatpsy"
        py_path = candidate if candidate.is_dir() else None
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
        _check_math_and_tables(lines, rel_path, errors)
        _check_math_macros(lines, str(rel_path), errors)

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
                _check_math_macros(cell_lines, f"{rel_path}:cell[{cell_idx}]", errors)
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

    if py_path is not None and py_path.is_dir():
        for py_file in sorted(py_path.rglob("*.py")):
            if any(part.startswith(".") or part == "__pycache__" for part in py_file.relative_to(py_path).parts):
                continue
            checked_files += 1
            try:
                rel_path = py_file.relative_to(root_path)
            except ValueError:
                rel_path = py_file.relative_to(py_path)
            for qualname, start_lineno, raw_doc in _iter_python_docstrings(py_file):
                doc_lines = raw_doc.splitlines()
                spans = [
                    (start_lineno + ln - 1, content)
                    for ln, content in (
                        _extract_math_spans(doc_lines) + _extract_rst_math_spans(doc_lines)
                    )
                ]
                if spans:
                    _check_math_macro_spans(spans, f"{rel_path}:{qualname}", errors)

    if errors:
        sys.stderr.write(f"Documentation lint failed with {len(errors)} issue(s):\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    sys.stdout.write(f"Documentation lint passed: {checked_files} files inspected, 0 issues found.\n")
    return 0


if __name__ == "__main__":
    sys.exit(lint_docs())
