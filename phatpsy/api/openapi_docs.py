"""Generate ``docs/user/api/reference.md`` directly from the live OpenAPI schema.

Run from the repository root::

    .venv/bin/python -m phatpsy.api.openapi_docs

This script is invoked at development time and its output is committed under
``docs/user/api/reference.md`` (because ``tools/docs_gen.py`` is AST-static
and must not import ``phatpsy`` during the MkDocs build). Drift between the
committed reference and the live OpenAPI schema is enforced by
``tests/test_api_stage6.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def _resolve_schema(schema: Dict[str, Any], components: Dict[str, Any]) -> Dict[str, Any]:
    if "$ref" in schema:
        ref_name = schema["$ref"].split("/")[-1]
        return components.get("schemas", {}).get(ref_name, {})
    return schema


def _format_type(prop: Dict[str, Any]) -> str:
    if "type" in prop:
        if prop["type"] == "array":
            item_t = _format_type(prop.get("items", {}))
            return f"array[{item_t}]"
        return str(prop["type"])
    if "anyOf" in prop:
        parts = []
        for sub in prop["anyOf"]:
            t = _format_type(sub)
            if t not in parts:
                parts.append(t)
        return " | ".join(parts)
    if "$ref" in prop:
        return prop["$ref"].split("/")[-1]
    return "any"


def render_openapi_reference_markdown(openapi_schema: Dict[str, Any]) -> str:
    """Render a deterministic Markdown reference from a FastAPI OpenAPI dict."""
    paths: Dict[str, Any] = openapi_schema.get("paths", {})
    components: Dict[str, Any] = openapi_schema.get("components", {})

    method_order = ("get", "post", "put", "patch", "delete")
    ordered_ops: List[tuple[str, str, Dict[str, Any]]] = []
    summary_rows: List[str] = []
    for path in sorted(paths.keys()):
        methods = paths[path]
        for method in method_order:
            if method in methods:
                op = methods[method]
                ordered_ops.append((method.upper(), path, op))
                summary = str(op.get("summary", "")).replace("|", "\\|")
                summary_rows.append(f"| `{method.upper()}` | `{path}` | {summary} |")

    lines: List[str] = [
        "# REST API Reference",
        "",
        "<!-- Auto-generated from the live FastAPI OpenAPI schema by phatpsy/api/openapi_docs.py. -->",
        "",
        f"This reference documents all {len(ordered_ops)} `/api/v1` endpoints exposed by `phatpsy serve`.",
        "Every response includes a `provenance` block (`engine_version`, `build_commit`,",
        "and calculation metadata where applicable), and supports content negotiation via",
        "`?format=json|yaml|html` or the `Accept` header.",
        "",
        "## Standard Error Contract",
        "",
        "All 4xx/5xx responses return JSON with the uniform error envelope:",
        "",
        "```json",
        "{",
        '  "error": {',
        '    "code": "VALIDATION_ERROR",',
        '    "message": "Human-readable error description",',
        '    "field": "offending_field_or_null"',
        "  },",
        '  "provenance": {',
        '    "engine_version": "2.0.0-dev",',
        '    "build_commit": "<git-sha>"',
        '  },',
        "}",
        "```",
        "",
        "## Endpoint Summary",
        "",
        "| Method | Path | Summary |",
        "| :--- | :--- | :--- |",
        *summary_rows,
    ]

    lines.extend(["", "## Endpoints", ""])

    for method, path, op in ordered_ops:
        lines.append(f"### `{method} {path}`")
        lines.append("")
        if op.get("summary"):
            lines.append(str(op["summary"]))
            lines.append("")

        params = op.get("parameters", [])
        if params:
            lines.append("**Parameters:**")
            lines.append("")
            lines.append("| Name | In | Required | Default | Description |")
            lines.append("| :--- | :--- | :--- | :--- | :--- |")
            for p in params:
                sch = _resolve_schema(p.get("schema", {}), components)
                req = "yes" if p.get("required") else "no"
                default_val = f"`{sch['default']!r}`" if "default" in sch else "—"
                desc = str(p.get("description", "")).replace("|", "\\|")
                lines.append(f"| `{p['name']}` | {p.get('in', 'query')} | {req} | {default_val} | {desc} |")
            lines.append("")

        req_body = op.get("requestBody", {})
        json_content = req_body.get("content", {}).get("application/json", {})
        if "schema" in json_content:
            body_schema = _resolve_schema(json_content["schema"], components)
            props = body_schema.get("properties", {})
            req_fields = set(body_schema.get("required", []))
            if props:
                lines.append("**Request Body (`application/json`):**")
                lines.append("")
                lines.append("| Field | Type | Required | Default | Description |")
                lines.append("| :--- | :--- | :--- | :--- | :--- |")
                for fname, fprop in props.items():
                    ftype = _format_type(fprop)
                    freq = "yes" if fname in req_fields else "no"
                    fdef = f"`{fprop['default']!r}`" if "default" in fprop else "—"
                    fdesc = str(fprop.get("description", "")).replace("|", "\\|")
                    lines.append(f"| `{fname}` | `{ftype}` | {freq} | {fdef} | {fdesc} |")
                lines.append("")

        responses = op.get("responses", {})
        if responses:
            codes = ", ".join(f"`{code}`" for code in sorted(responses.keys()))
            lines.append(f"**Responses:** {codes}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_api_reference(output_path: Path | None = None) -> Path:
    from phatpsy.api import create_app

    app = create_app()
    md = render_openapi_reference_markdown(app.openapi())
    target = (
        output_path
        if output_path is not None
        else Path(__file__).resolve().parents[2] / "docs" / "user" / "api" / "reference.md"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(md, encoding="utf-8")
    return target


if __name__ == "__main__":
    out = generate_api_reference()
    print(f"Generated {out}")
