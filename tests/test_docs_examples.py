# tests/test_docs_examples.py
"""
Automated test suite verifying executable documentation examples in docs/.
Prevents documentation drift by:
1. Parsing and loading all YAML calculation decks via CalculationDeck.from_yaml().
2. AST-parsing all Python code snippets and resolving phatpsy.* imports against the codebase.
3. Verifying documented CLI flags against phatpsy.cli argument parsers.
"""
from pathlib import Path
import re
import ast
import textwrap
import yaml
import pytest

import phatpsy
from phatpsy.schema import CalculationDeck


REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"


def get_doc_files():
    """Retrieve all markdown documentation files."""
    return sorted(list(DOCS_DIR.rglob("*.md")))


# ==============================================================================
# 1. YAML Calculation Decks Verification
# ==============================================================================

def test_docs_yaml_blocks():
    """Verify that all YAML blocks in documentation are syntactically valid,
    and all complete decks instantiate CalculationDeck without error."""
    yaml_blocks_checked = 0
    decks_checked = 0

    for md_file in get_doc_files():
        content = md_file.read_text(encoding="utf-8")
        matches = re.finditer(r"```(?:yaml|yml)\n(.*?)```", content, re.DOTALL)
        for idx, m in enumerate(matches):
            raw_code = m.group(1)
            # Skip blocks explicitly tagged to skip
            if "<!-- test: skip -->" in content[max(0, m.start()-50):m.start()]:
                continue

            yaml_blocks_checked += 1
            try:
                parsed = yaml.safe_load(raw_code)
            except Exception as exc:
                pytest.fail(f"Invalid YAML in {md_file.relative_to(REPO_ROOT)} block {idx}: {exc}")

            # If it defines a complete CalculationDeck (contains geometry or title)
            if isinstance(parsed, dict) and ("geometry" in parsed or "title" in parsed):
                try:
                    deck = CalculationDeck.from_yaml(raw_code)
                    assert deck.geometry is not None or deck.title is not None
                    decks_checked += 1
                except Exception as exc:
                    pytest.fail(
                        f"CalculationDeck.from_yaml failed in {md_file.relative_to(REPO_ROOT)} block {idx}: {exc}"
                    )

    assert yaml_blocks_checked > 0, "No YAML blocks discovered in docs/"
    assert decks_checked > 0, "No CalculationDeck YAML examples discovered in docs/"


# ==============================================================================
# 2. Python Code Snippets Verification
# ==============================================================================

def test_docs_python_blocks():
    """Verify that all Python code blocks in documentation are valid Python (AST parse)
    and all imported phatpsy attributes exist in the installed package."""
    py_blocks_checked = 0
    symbols_checked = 0

    for md_file in get_doc_files():
        content = md_file.read_text(encoding="utf-8")
        matches = re.finditer(r"```python\n(.*?)```", content, re.DOTALL)
        for idx, m in enumerate(matches):
            raw_code = m.group(1)
            # Skip blocks explicitly tagged to skip
            if "<!-- test: skip -->" in content[max(0, m.start()-50):m.start()]:
                continue

            code = textwrap.dedent(raw_code)
            try:
                tree = ast.parse(code)
            except Exception as exc:
                pytest.fail(f"Python SyntaxError in {md_file.relative_to(REPO_ROOT)} block {idx}: {exc}")

            py_blocks_checked += 1

            # Traverse AST to verify imported phatpsy symbols
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.module == "phatpsy":
                        for alias in node.names:
                            symbols_checked += 1
                            if not hasattr(phatpsy, alias.name):
                                pytest.fail(
                                    f"Undefined symbol 'phatpsy.{alias.name}' documented in "
                                    f"{md_file.relative_to(REPO_ROOT)} block {idx}"
                                )
                    elif node.module and node.module.startswith("phatpsy."):
                        submod_name = node.module.split(".")[1]
                        if hasattr(phatpsy, submod_name):
                            submod = getattr(phatpsy, submod_name)
                            for alias in node.names:
                                symbols_checked += 1
                                if not hasattr(submod, alias.name):
                                    pytest.fail(
                                        f"Undefined symbol '{node.module}.{alias.name}' documented in "
                                        f"{md_file.relative_to(REPO_ROOT)} block {idx}"
                                    )

    assert py_blocks_checked > 0, "No Python blocks discovered in docs/"
    assert symbols_checked > 0, "No phatpsy symbols verified in docs/"


# ==============================================================================
# 3. CLI Command and Flag Verification
# ==============================================================================

def test_docs_cli_flags():
    """Verify that documented CLI invocations in bash/console code blocks
    use valid options corresponding to their phatpsy subcommand."""
    # Mapping of known subcommands to allowed options (including short and long)
    # Extracted from phatpsy.cli argument parsers
    subcommand_options = {
        "vb": {
            "-h", "--help", "-b", "--basis", "--method", "--wavefunction",
            "--domain", "--core-embedding", "--environment-embedding",
            "--compare-regimes", "-o", "--output", "--json-stdout",
            "--cube", "--view", "-n", "--no-browser",
            "--mask-hops",
            "--mc-pdft", "--mc-pdft-grid-level", "--mc-pdft-grid-prune",
            "--mc-pdft-radii-adjust", "--mc-pdft-slab-mode", "--mc-pdft-cube-prefix",
            "--mc-pdft-optimize-orbitals", "--mc-pdft-opt-max-iter",
            "--mc-pdft-trust-radius", "--mc-pdft-max-ref-rise",
            "--mc-pdft-max-orb-rotation",
            "--pt2", "--pt2-domain-tier", "--pt2-domain-mode",
            "--pt2-integral-mode", "--pt2-level-shift",
            "--pt2-orbital-feedback", "--pt2-opt-max-iter",
            "--pt2-trust-radius", "--pt2-denom-min",
            "--pt2-max-ref-rise", "--pt2-max-orb-rotation",
            "--pt2-fast-koopmans",
        },
        "cube": {
            "-h", "--help", "--mo", "--ao", "--vb-orbital", "--density", "--spin-density",
            "--deformation", "--esp", "--isovalue", "--spacing", "--padding",
            "-o", "--output", "--view", "-n", "--no-browser",
        },
        "supercell": {
            "-h", "--help", "-e", "--element", "-c", "--crystal", "-a",
            "--lattice-constant", "--bulk", "-m", "--miller", "-l", "--layers",
            "-v", "--vacuum", "-r", "--repeat", "-f", "--fixed-layers",
            "--virtual-perimeter", "-s", "--auto-spin", "--adsorbate",
            "--site", "--height", "--tilt", "--angle", "-b", "--basis",
            "--format", "-o", "--output", "--view", "-n", "--no-browser",
        },
        "slab": {
            "-h", "--help", "-e", "--element", "-c", "--crystal", "-a",
            "--lattice-constant", "--bulk", "-m", "--miller", "-l", "--layers",
            "-v", "--vacuum", "-r", "--repeat", "-f", "--fixed-layers",
            "--virtual-perimeter", "-s", "--auto-spin", "--adsorbate",
            "--site", "--height", "--tilt", "--angle", "-b", "--basis",
            "--format", "-o", "--output", "--view", "-n", "--no-browser",
        },
        "elements": {
            "-h", "--help", "-b", "--basis",
        },
        "build": {
            "-h", "--help", "-b", "--basis", "-u", "--units", "-t", "--title",
            "--spins", "--net-spin", "--localized-vb", "-s", "--auto-spin", "-o", "--output",
        },
        "scan": {
            "-h", "--help", "-b", "--bond", "-a", "--angle", "-c", "--coord",
            "-r", "--range", "--bond2", "--coord2", "--range2", "-o", "--output",
            "-p", "--plot", "--no-warm-restart",
        },
        "opt": {
            "-h", "--help", "-o", "--output", "-t", "--trajectory", "-p", "--plot",
            "--max-steps", "--grad-tol", "--energy-tol", "--no-warm-restart",
        },
        "vib": {
            "-h", "--help", "-s", "--step", "-m", "--method", "-T", "--temp",
            "-P", "--pressure", "--no-project", "-o", "--output", "--view",
        },
        "md": {
            "-h", "--help", "-n", "--steps", "--dt", "-T", "--temp", "--thermostat",
            "--tau", "--no-com-removal", "--no-warm-restart", "-o", "--output",
            "--xyz", "-p", "--plot", "--view",
        },
        "neb": {
            "-h", "--help", "-n", "--images", "-k", "--spring",
            "--max-iter", "--force-tol", "--no-climb", "--no-warm-restart",
            "-o", "--output", "--xyz", "-p", "--plot", "--view",
        },
        "dimer": {
            "-h", "--help", "-d", "--dimer-dist", "-n", "--max-cycles",
            "--force-tol", "--rot-tol", "-o", "--output", "--xyz", "--view",
        },
        "irc": {
            "-h", "--help", "-s", "--step", "-n", "--max-steps",
            "--direction", "--grad-tol", "--diff-step", "-o", "--output",
            "--xyz", "-p", "--plot", "--view",
        },
        "view": {
            "-h", "--help", "-o", "--output", "-s", "--auto-spin",
            "-e", "--edit", "-n", "--no-browser",
        },
        "convert": {
            "-h", "--help", "-o", "--output",
        },
        "chemisorption": {
            "-h", "--help", "--site", "--c4v", "--atom", "--sites",
            "--lattice", "--vib", "--scls", "--all", "-o", "--output",
            "--json-stdout",
        },
        "library": {
            "-h", "--help", "--library-dir", "--atom", "--site-class",
            "--element", "--basis", "--tier", "--role", "--match-policy",
            "--basis-mismatch", "--r-nn", "--facet", "--crystal-structure",
            "--deck", "-o", "--output", "--entry-id", "--owner",
            "--allow-perturbed", "--invalid", "--tag", "--json",
        },
        "eom": {
            "-h", "--help", "-s", "--spacing", "-T", "--temp",
            "--probe-wavelengths", "-o", "--output", "-p", "--plot",
            "--html", "--view",
        },
        "assemble": {
            "-h", "--help", "-r", "--root", "--hybridization", "-c", "--cap",
            "--localized-vb", "-o", "--output", "--interactive", "--view", "-n", "--no-browser",
        },
        "serve": {
            "-h", "--help", "--host", "--port", "--data-dir",
        },
        "worker": {
            "-h", "--help", "--job-id", "--data-dir",
        },
        "root": {
            "-h", "--help", "-o", "--output", "--json-stdout",
        },
    }
    # Register aliases
    subcommand_options["localized-vb"] = subcommand_options["vb"]
    subcommand_options["masked-vb"] = subcommand_options["vb"]
    subcommand_options["pes"] = subcommand_options["scan"]
    subcommand_options["optimize"] = subcommand_options["opt"]
    subcommand_options["freq"] = subcommand_options["vib"]
    subcommand_options["vibrations"] = subcommand_options["vib"]
    subcommand_options["bomd"] = subcommand_options["md"]
    subcommand_options["dynamics"] = subcommand_options["md"]
    subcommand_options["ci-neb"] = subcommand_options["neb"]
    subcommand_options["path"] = subcommand_options["neb"]
    subcommand_options["grid"] = subcommand_options["cube"]
    subcommand_options["volumetric"] = subcommand_options["cube"]
    subcommand_options["properties"] = subcommand_options["eom"]
    subcommand_options["ads"] = subcommand_options["chemisorption"]
    subcommand_options["chemi"] = subcommand_options["chemisorption"]
    subcommand_options["assembler"] = subcommand_options["assemble"]
    subcommand_options["build-hybrid"] = subcommand_options["assemble"]

    commands_checked = 0
    for md_file in get_doc_files():
        content = md_file.read_text(encoding="utf-8")
        matches = re.finditer(r"```(?:bash|sh|console)\n(.*?)```", content, re.DOTALL)
        for idx, m in enumerate(matches):
            for line in m.group(1).splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Strip inline comment
                line = re.sub(r"\s+#.*$", "", line).strip()
                tokens = line.split()
                if not tokens:
                    continue

                # Locate phatpsy invocation
                phatpsy_idx = -1
                for i, tok in enumerate(tokens):
                    if tok == "phatpsy" or tok.endswith("/phatpsy"):
                        phatpsy_idx = i
                        break
                if phatpsy_idx == -1:
                    continue

                args = tokens[phatpsy_idx + 1:]
                if not args:
                    continue

                subcmd = "root"
                if args and not args[0].startswith("-"):
                    if args[0] in subcommand_options:
                        subcmd = args[0]
                        args = args[1:]

                allowed = subcommand_options[subcmd]
                commands_checked += 1

                for arg in args:
                    if arg.startswith("-") and arg != "-":
                        # Extract flag name (strip =value if present)
                        flag = arg.split("=")[0]
                        if flag not in allowed:
                            pytest.fail(
                                f"Unknown flag '{flag}' for subcommand '{subcmd}' documented in "
                                f"{md_file.relative_to(REPO_ROOT)}: '{line}'"
                            )

    assert commands_checked > 0, "No CLI commands verified in docs/"


# ==============================================================================
# 4. Documentation Prose Style and Lint Verification
# ==============================================================================

def test_docs_style_lint():
    """Verify that all markdown documentation files satisfy prose lint standards:
    no GitHub-style alerts, no untagged code blocks, no out-of-tree links, and
    no internal provenance tokens in user-facing prose."""
    from tools.lint_docs import lint_docs
    res = lint_docs()
    assert res == 0, "Documentation style lint failed; see stderr for details."


def test_docs_provenance_lint_flags_seeded_tokens(tmp_path):
    """Verify lint_docs flags PR #/ROADMAP/Stage/Phase in scoped pages."""
    from tools.lint_docs import lint_docs

    docs_dir = tmp_path / "docs"
    (docs_dir / "user").mkdir(parents=True)
    (docs_dir / "science").mkdir(parents=True)

    (docs_dir / "index.md").write_text("# Home\n\nSee PR #107 for details.\n", encoding="utf-8")
    (docs_dir / "user" / "guide.md").write_text("# Guide\n\nTracked in ROADMAP.\n", encoding="utf-8")
    (docs_dir / "science" / "theory.md").write_text(
        "# Theory\n\nStage 2b and Phase 17 results.\n", encoding="utf-8"
    )

    assert lint_docs(docs_dir=docs_dir, repo_root=tmp_path) == 1


def test_docs_provenance_lint_exemptions(tmp_path):
    """Verify code blocks, inline code, allowlist comments, auto-generated
    reference pages, and docs/development/** are exempt from provenance checks."""
    from tools.lint_docs import PROVENANCE_ALLOW_COMMENT, lint_docs

    docs_dir = tmp_path / "docs"
    (docs_dir / "user").mkdir(parents=True)
    (docs_dir / "development").mkdir(parents=True)

    (docs_dir / "user" / "ok.md").write_text(
        "\n".join([
            "# OK",
            "",
            "Dataset `pair_domain_pt2_stage3c_validation.json` and `PR #42` in inline code.",
            "",
            "```text",
            "Stage 3c and Phase 18 inside a fenced code block.",
            "```",
            "",
            f"Historical mention of Phase 1 {PROVENANCE_ALLOW_COMMENT}",
            "",
            PROVENANCE_ALLOW_COMMENT,
            "Historical mention of Stage 2 on the next line.",
            "",
        ]),
        encoding="utf-8",
    )
    (docs_dir / "user" / "generated.md").write_text(
        "# Ref\n\n<!-- Auto-generated from OpenAPI -->\n\nOpt-in Stage 3c option.\n",
        encoding="utf-8",
    )
    (docs_dir / "development" / "plan.md").write_text(
        "# Plan\n\nPhase 18 Stage 3 tracked in ROADMAP (PR #110).\n",
        encoding="utf-8",
    )

    assert lint_docs(docs_dir=docs_dir, repo_root=tmp_path) == 0


def test_docs_provenance_lint_notebooks(tmp_path):
    """Verify lint_docs checks notebook markdown cells while exempting code cells,
    inline code, fenced code blocks, and allowlist comments."""
    import json
    from tools.lint_docs import PROVENANCE_ALLOW_COMMENT, lint_docs

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir(parents=True)

    clean_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Clean Notebook\n",
                    "Loads `data/stage1_gas_benchmarks.json` and `PR #42`.\n",
                    "```text\n",
                    "Stage 3c and Phase 18 inside a fenced block.\n",
                    "```\n",
                    f"Legacy note for Phase 1 {PROVENANCE_ALLOW_COMMENT}\n",
                    f"{PROVENANCE_ALLOW_COMMENT}\n",
                    "Legacy note for Stage 2 on next line.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["# Phase 18 Stage 3 PR #99 in code cell is exempt\n"],
            },
        ],
    }
    (nb_dir / "clean.ipynb").write_text(json.dumps(clean_nb), encoding="utf-8")
    assert lint_docs(docs_dir=docs_dir, repo_root=tmp_path) == 0

    bad_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Stage 2 Results (PR #107)\n"],
            },
        ],
    }
    (nb_dir / "bad.ipynb").write_text(json.dumps(bad_nb), encoding="utf-8")
    assert lint_docs(docs_dir=docs_dir, repo_root=tmp_path) == 1


def test_docs_math_and_table_lint_flags_broken_constructs(tmp_path):
    """Verify lint_docs catches display math without blank lines, table pipe
    splits in math, and unbalanced `$` delimiters across all doc scopes."""
    from tools.lint_docs import lint_docs

    def _run(rel: str, content: str) -> int:
        case_dir = tmp_path / rel.replace("/", "_")
        docs_dir = case_dir / "docs"
        target = docs_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return lint_docs(docs_dir=docs_dir, repo_root=case_dir)

    # 1. Display math missing blank line before
    assert _run("science/a.md", "Energy:\n$$E = mc^2$$\n") == 1
    # 2. Display math missing blank line after
    assert _run("science/b.md", "Energy:\n\n$$E = mc^2$$\nwhere $m$ is mass.\n") == 1
    # 3. Consecutive $$ lines without blank line between them
    assert _run("development/c.md", "\n$$a = 1$$\n$$b = 2$$\n") == 1
    # 4. Trailing punctuation after closing $$
    assert _run("development/d.md", "\n$$a = 1$$)\n") == 1
    # 5. Unclosed multi-line $$
    assert _run("science/e.md", "\n$$\na = 1\n") == 1
    # 6. Table header split by unescaped `|` inside math
    assert _run(
        "science/f.md",
        "| System | $|E_1 - E_2|$ |\n| :--- | :---: |\n| H2 | 0.0 |\n",
    ) == 1
    # 7. Table body row split by unescaped `|` inside math
    assert _run(
        "user/g.md",
        "| Metric | Formula |\n| :--- | :--- |\n| Err | $|a - b|$ |\n",
    ) == 1
    # 8. Unbalanced single `$`
    assert _run("user/h.md", "Total cost is $50 in prose.\n") == 1
    # 9. Display math indented by non-multiple of 4 spaces (breaks arithmatex in lists)
    assert _run("science/i.md", "- Item:\n\n  $$E = mc^2$$\n") == 1


def test_docs_math_and_table_lint_accepts_valid_constructs(tmp_path):
    """Verify lint_docs accepts blank-line-delimited display math, backtick
    pipes in tables, LaTeX \\lvert/\\rvert/\\mid in tables, escaped \\$, and
    allow-math comments."""
    from tools.lint_docs import MATH_ALLOW_COMMENT, lint_docs

    docs_dir = tmp_path / "docs"
    (docs_dir / "science").mkdir(parents=True)
    (docs_dir / "user").mkdir(parents=True)

    (docs_dir / "science" / "valid.md").write_text(
        "\n".join([
            "# Valid Science Page",
            "",
            "Inline math $E = mc^2$ and escaped currency \\$100.",
            "",
            "$$E_{\\text{tot}} = T + V$$",
            "",
            "Multi-line display math:",
            "",
            "$$",
            "f(x) = \\begin{cases}",
            "1 & x > 0 \\\\",
            "0 & x \\le 0",
            "\\end{cases}",
            "$$",
            "",
            "| Field | Type | Formula |",
            "| :--- | :--- | :---: |",
            "| `opt` | `integer | null` | $\\lvert E_1 - E_2 \\rvert < 10^{-6}$ |",
            "| `ket` | `string | null` | $\\langle \\phi_i \\mid \\phi_j \\rangle = 0$ |",
            "",
            "```bash",
            "echo $HOME $$not_math$$",
            "```",
            "",
            f"Raw dollar $50 {MATH_ALLOW_COMMENT}",
            "",
        ]),
        encoding="utf-8",
    )

    assert lint_docs(docs_dir=docs_dir, repo_root=tmp_path) == 0


def test_docs_math_macro_allowlist_flags_and_accepts(tmp_path):
    """Verify Check 9 flags unloaded/undefined LaTeX macros, unsupported
    environments, and alphabetic macros inside \\text{...} in both docs and
    notebooks, while accepting allowlisted macros and allow-math exemptions."""
    import json
    from tools.lint_docs import MATH_ALLOW_COMMENT, lint_docs

    def _run_doc(name: str, content: str) -> int:
        case_dir = tmp_path / name
        docs_dir = case_dir / "docs"
        target = docs_dir / "science" / "page.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return lint_docs(docs_dir=docs_dir, repo_root=case_dir)

    # 1. \AA inside \text{...} (textmacros not loaded -> renders literal \AA)
    assert _run_doc("aa_in_text", "Bond length $1.594\\text{ \\AA}$.\n") == 1
    # 2. Unloaded / undefined macro (\bm)
    assert _run_doc("bm_macro", "Vector $\\bm{r}$.\n") == 1
    # 3. Unloaded autoload macro (\ket from braket)
    assert _run_doc("ket_macro", "State $\\ket{0}$.\n") == 1
    # 4. Unsupported environment (CD from amscd)
    assert _run_doc("cd_env", "\n$$\\begin{CD} A @>>> B \\end{CD}$$\n") == 1

    # 5. Valid: \boldsymbol (configured in mathjax.js), Unicode Å in \text{}, allow-math
    assert _run_doc(
        "valid_macros",
        "\n".join([
            "Tangent $\\hat{\\boldsymbol{\\tau}}_i$ and length $1.594\\text{ Å}$.",
            "",
            f"Intentional exemption $\\bm{{x}}$ {MATH_ALLOW_COMMENT}",
            "",
        ]),
    ) == 0

    # 6. Notebook markdown cell check: flags \AA inside \text{}, accepts Unicode Å
    nb_case = tmp_path / "nb_case"
    (nb_case / "docs").mkdir(parents=True)
    nb_dir = nb_case / "notebooks"
    nb_dir.mkdir(parents=True)
    bad_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["Distance $R = 1.15\\text{ \\AA}$ and $\\bm{v}$.\n"],
            },
        ],
    }
    (nb_dir / "bad.ipynb").write_text(json.dumps(bad_nb), encoding="utf-8")
    assert lint_docs(docs_dir=nb_case / "docs", repo_root=nb_case) == 1

    good_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["Distance $R = 1.15\\text{ Å}$ and $\\boldsymbol{\\mu}$.\n"],
            },
        ],
    }
    (nb_dir / "bad.ipynb").write_text(json.dumps(good_nb), encoding="utf-8")
    assert lint_docs(docs_dir=nb_case / "docs", repo_root=nb_case) == 0


def test_docs_math_autoload_rejection_and_actionable_errors(tmp_path, capsys):
    """Verify Check 9 deterministically rejects MathJax autoload macros/envs
    (\\ket, \\ce, CD) and documents how to configure them in error messages."""
    from tools.lint_docs import lint_docs

    docs_dir = tmp_path / "docs"
    target = docs_dir / "science" / "autoload.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "\n".join([
            "# Autoload Test",
            "",
            "State $\\ket{0}$ and molecule $\\ce{H2O}$.",
            "",
            "$$",
            "\\begin{CD} A @>>> B \\end{CD}",
            "$$",
            "",
        ]),
        encoding="utf-8",
    )

    assert lint_docs(docs_dir=docs_dir, repo_root=tmp_path) == 1
    err = capsys.readouterr().err
    assert "\\ket" in err
    assert "\\ce" in err
    assert "'CD'" in err
    assert "autoload" in err
    assert "docs/javascripts/mathjax.js" in err
    assert "loader.load" in err
    assert "tex.packages" in err
    assert "MATHJAX_CONFIGURED_MACROS" in err
    assert "MATHJAX_CONFIGURED_ENVS" in err


def test_docs_math_multiline_inline_spans_and_paragraph_parity(tmp_path, capsys):
    """Verify Check 8 uses paragraph-block parity and Check 9 inspects
    multi-line inline `$...$` spans within a paragraph without bleeding across
    paragraph boundaries."""
    from tools.lint_docs import lint_docs

    def _run(name: str, content: str) -> tuple[int, str]:
        case_dir = tmp_path / name
        docs_dir = case_dir / "docs"
        target = docs_dir / "science" / "page.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rc = lint_docs(docs_dir=docs_dir, repo_root=case_dir)
        return rc, capsys.readouterr().err

    # 1. Valid multi-line inline math within a paragraph passes Check 8 and Check 9
    rc, err = _run(
        "valid_multiline",
        "The total energy $E = T + V\n+ \\boldsymbol{\\mu} \\cdot \\mathbf{F}$ is variational.\n",
    )
    assert rc == 0, err

    # 2. Invalid macro on continuation line of multi-line inline math is caught with exact line number
    rc, err = _run(
        "bad_multiline_macro",
        "The vector $a +\n\\bm{x}$ is invalid.\n",
    )
    assert rc == 1
    assert "page.md:2:" in err
    assert "\\bm" in err

    # 3. Alphabetic macro inside \text{...} split across lines is caught by Check 9a
    rc, err = _run(
        "bad_multiline_text_macro",
        "Distance $1.594\\text{\n\\AA}$ in prose.\n",
    )
    assert rc == 1
    assert "\\AA" in err

    # 4. Unbalanced `$` in paragraph 1 is caught by Check 8 and does not swallow paragraph 2
    rc, err = _run(
        "unbalanced_para_boundary",
        "Unclosed $a + b\non next line.\n\nSecond paragraph $\\bm{y}$ here.\n",
    )
    assert rc == 1
    assert "page.md:1:" in err
    assert "Unbalanced '$'" in err
    assert "page.md:4:" in err
    assert "\\bm" in err


def test_docs_math_docstring_scanning(tmp_path, capsys):
    """Verify Check 9 scans Python docstrings (Markdown `$...$` and RST `:math:` /
    `.. math::`) under phatpsy/."""
    from tools.lint_docs import lint_docs

    case_dir = tmp_path / "docstrings"
    docs_dir = case_dir / "docs"
    docs_dir.mkdir(parents=True)
    py_dir = case_dir / "phatpsy"
    py_dir.mkdir(parents=True)

    (py_dir / "good_mod.py").write_text(
        'def stewart_fit():\n'
        '    """Minimizes\n\n'
        '    .. math::\n'
        '        1 - \\\\mathbf{b}(\\\\boldsymbol{\\\\alpha})^T \\\\mathbf{G}(\\\\boldsymbol{\\\\alpha})^{-1}\n\n'
        '    in :math:`L^2(\\\\mathbb{R}^3)` and inline $E = mc^2$.\n'
        '    """\n'
        '    return 0\n',
        encoding="utf-8",
    )
    assert lint_docs(docs_dir=docs_dir, repo_root=case_dir) == 0

    (py_dir / "bad_mod.py").write_text(
        'def broken_math():\n'
        '    """Uses bad macros.\n\n'
        '    .. math::\n'
        '        \\\\bm{x} = 0\n\n'
        '    and :math:`\\\\ket{0}` plus $\\\\ce{H2O}$.\n'
        '    """\n'
        '    return 1\n',
        encoding="utf-8",
    )
    assert lint_docs(docs_dir=docs_dir, repo_root=case_dir) == 1
    err = capsys.readouterr().err
    assert "bad_mod.py:broken_math:" in err
    assert "\\bm" in err
    assert "\\ket" in err
    assert "\\ce" in err


def test_mathjax_configured_macros_match_mathjax_js():
    """Verify bidirectional consistency between docs/javascripts/mathjax.js and
    MATHJAX_CONFIGURED_MACROS / MATHJAX_CONFIGURED_ENVS, and ensure unused
    non-loaded macros (e.g. \\mathscr, \\vspace) are excluded from the allowlist."""
    from tools.lint_docs import (
        ALLOWED_MATH_MACROS,
        BASE_MATH_MACROS,
        validate_mathjax_config,
    )

    mathjax_js = (REPO_ROOT / "docs" / "javascripts" / "mathjax.js").read_text(encoding="utf-8")
    issues = validate_mathjax_config(mathjax_js)
    assert issues == [], f"MathJax config inconsistency: {issues}"
    assert r"\mathscr" not in BASE_MATH_MACROS
    assert r"\mathscr" not in ALLOWED_MATH_MACROS
    assert r"\vspace" not in BASE_MATH_MACROS
    assert r"\vspace" not in ALLOWED_MATH_MACROS


def test_mathjax_config_consistency_catches_drift_both_directions():
    """Verify validate_mathjax_config catches drift in both directions:
    allowlist -> mathjax.js, mathjax.js -> allowlist, loader.load <-> tex.packages,
    and BASE_MATH_MACROS overlap."""
    from tools.lint_docs import validate_mathjax_config

    base_js = (
        'window.MathJax = {\n'
        '  loader: { load: ["[tex]/boldsymbol"] },\n'
        '  tex: { packages: {"[+]": ["boldsymbol"]} }\n'
        '};\n'
    )
    assert validate_mathjax_config(base_js, {r"\boldsymbol": "[tex]/boldsymbol"}, {}) == []

    # Forward drift: macro configured in lint_docs but missing in mathjax.js
    fwd_issues = validate_mathjax_config(
        base_js,
        {r"\boldsymbol": "[tex]/boldsymbol", r"\ket": "[tex]/braket"},
        {},
    )
    assert any("[tex]/braket" in msg for msg in fwd_issues)
    assert any("'braket'" in msg for msg in fwd_issues)

    # Forward drift (env): env configured in lint_docs but missing in mathjax.js
    env_issues = validate_mathjax_config(
        base_js,
        {r"\boldsymbol": "[tex]/boldsymbol"},
        {"CD": "[tex]/amscd"},
    )
    assert any("[tex]/amscd" in msg for msg in env_issues)

    # Reverse drift: package loaded in mathjax.js with no macro/env in MATHJAX_CONFIGURED_*
    extra_pkg_js = (
        'window.MathJax = {\n'
        '  loader: { load: ["[tex]/boldsymbol", "[tex]/braket"] },\n'
        '  tex: { packages: {"[+]": ["boldsymbol", "braket"]} }\n'
        '};\n'
    )
    rev_issues = validate_mathjax_config(extra_pkg_js, {r"\boldsymbol": "[tex]/boldsymbol"}, {})
    assert any("[tex]/braket" in msg and "no entry" in msg for msg in rev_issues)

    # Internal mathjax.js mismatch: loader.load without tex.packages["[+]"]
    half_js = (
        'window.MathJax = {\n'
        '  loader: { load: ["[tex]/boldsymbol", "[tex]/braket"] },\n'
        '  tex: { packages: {"[+]": ["boldsymbol"]} }\n'
        '};\n'
    )
    half_issues = validate_mathjax_config(half_js, {r"\boldsymbol": "[tex]/boldsymbol"}, {})
    assert any("missing from tex.packages" in msg for msg in half_issues)

    # Overlap drift: macro already in BASE_MATH_MACROS listed in MATHJAX_CONFIGURED_MACROS
    overlap_issues = validate_mathjax_config(
        base_js,
        {r"\boldsymbol": "[tex]/boldsymbol", r"\alpha": "[tex]/boldsymbol"},
        {},
    )
    assert any("BASE_MATH_MACROS" in msg for msg in overlap_issues)
