"""Read-only Hy authoring tools and explicit trusted-source translation.

Copyright 2026 Eduardo J. Barrios. SPDX-License-Identifier: Apache-2.0.
"""
from __future__ import annotations

import ast
from importlib.resources import files
from pathlib import Path
import re

from . import __version__
from .compiler import LispynError, check_source, compile_hy


def macro_schema(name: str | None = None) -> dict:
    """Read public definitions from installed Hy source without importing it."""
    source = files("lispyn").joinpath("macros.hy").read_text(encoding="utf-8")
    definitions = re.finditer(r'(?m)^\(defmacro\s+([a-z][\w-]*)\s+(\[[^\n]*\])\s*\n\s*"([^"]*)"', source)
    macros = [
        {"name": match[1], "signature": match[2], "description": " ".join(match[3].split())}
        for match in definitions
    ]
    if name is not None:
        macros = [macro for macro in macros if macro["name"] == name]
        if not macros:
            raise LispynError(f"Unknown public macro: {name}")
    return {"lispyn": __version__, "macros": macros}


def source_structure(source: Path) -> dict:
    """Read ordinary Hy syntax with the stock reader; do not expand macros.

    This is syntax inspection, not a sandbox or a complete semantic linter.
    Custom reader macros are not loaded from the inspected source.
    """
    import hy
    from hy.models import Expression, Symbol

    path = check_source(source)
    result = {"source": path.name, "ok": True, "issues": [], "forms": []}
    try:
        forms = list(hy.read_many(path.read_text(encoding="utf-8")))
    except Exception as exc:
        result["ok"] = False
        result["issues"].append(str(exc))
        return result
    for form in forms:
        head = str(form[0]) if isinstance(form, Expression) and form and isinstance(form[0], Symbol) else type(form).__name__
        result["forms"].append({"line": form.start_line, "end_line": form.end_line, "head": head})
    return result


def inspect_source(source: Path) -> dict:
    """Compile trusted Hy into inspectable notebook cells without running Python."""
    from .notebooks import build_notebook

    path = check_source(source)
    notebook = build_notebook(path)
    return {
        "source": path.name,
        "source_sha256": notebook.metadata.lispyn.source_sha256,
        "cells": [
            {"index": index, "type": cell.cell_type, "source": cell.source}
            for index, cell in enumerate(notebook.cells)
        ],
    }


def export_python(source: Path, output: Path | None = None) -> Path:
    """Translate a trusted complete Hy script, not independently compiled cells.

    Do not execute the generated script. Existing files are never overwritten.
    Generated Python may still import Hy, Lispyn or other original dependencies.
    """
    source = check_source(source)
    target = Path(output or source.with_suffix(".py")).expanduser().resolve()
    if target.suffix != ".py":
        raise LispynError("Python export output must have a .py suffix")
    if target.exists():
        raise LispynError(f"Output already exists: {target}")
    translated = compile_hy(source)
    try:
        ast.parse(translated, filename=str(target))
    except SyntaxError as exc:
        raise LispynError(f"Generated Python is invalid: {exc}") from exc
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(translated)
    return target
