"""Non-executing notebook reports. Ignore active HTML and JavaScript outputs."""
import difflib
from html import escape
import json
from pathlib import Path
import tempfile
import textwrap

import nbformat

from .compiler import LispynError
from .storage import atomic_file, destination


def _text(nb, include_code):
    for cell in nb.cells:
        if cell.cell_type != "code" or include_code:
            yield cell.source
        for item in cell.get("outputs", []):
            value = item.get("text") or item.get("data", {}).get("text/plain")
            if item.output_type == "error":
                value = f"{item.ename}: {item.evalue}"
            if value:
                yield str(value)


def _page(title, body):
    return ('<!doctype html><meta charset="utf-8"><title>' + escape(title) +
            '</title><style>body{max-width:70rem;margin:3rem auto;font:16px system-ui;'
            'padding:1rem;color:#153352}pre{white-space:pre-wrap;overflow-wrap:anywhere;'
            'background:#eef5fa;padding:1rem}img{max-width:100%}table{border-collapse:collapse;width:100%}th,td{padding:.6rem;text-align:left;border-bottom:1px solid #ccc}th{background:#eef5fa}</style><h1>' +
            escape(title) + '</h1>' + body)


def export_report(source, kind, output=None, include_code=True):
    suffix = {"html": ".html", "latex": ".tex", "pdf": ".pdf", "quarto": ".qmd",
              "colab": ".ipynb"}[kind]
    default = source.with_suffix(".colab.ipynb" if kind == "colab" else suffix)
    target = destination(output or default, suffix, source)
    if target.exists():
        raise LispynError(f"Report already exists: {target}")
    nb = nbformat.read(source, as_version=4)
    with atomic_file(target) as tmp:
        if kind == "colab":
            if not include_code:
                raise LispynError("Colab export requires code")
            nb.metadata.colab = {"name": target.name}
            nb.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python")
            nbformat.write(nb, tmp)
        elif kind == "quarto":
            from .notebook_export import export_markdown
            with tempfile.TemporaryDirectory() as work:
                md = Path(work) / "report.md"
                export_markdown(source, md, include_code=include_code)
                body = md.read_text(encoding="utf-8")
                import base64
                for image in (md.parent / "report_assets").glob("*"):
                    mime = "image/png" if image.suffix == ".png" else "image/jpeg"
                    url = "data:" + mime + ";base64," + base64.b64encode(image.read_bytes()).decode()
                    body = body.replace("report_assets/" + image.name, url)
                tmp.write_text("---\nformat: html\nexecute: false\n---\n\n" + body, encoding="utf-8")
        elif kind == "html":
            body = []
            for cell in nb.cells:
                for value in _text(nbformat.v4.new_notebook(cells=[cell]), include_code):
                    body.append("<pre>" + escape(value) + "</pre>")
                for item in cell.get("outputs", []):
                    for mime in ("image/png", "image/jpeg"):
                        if mime in item.get("data", {}):
                            body.append(f'<img alt="Figure" src="data:{mime};base64,' +
                                        escape(item.data[mime]) + '">')
                            break
            tmp.write_text(_page(source.stem, "".join(body)), encoding="utf-8")
        elif kind == "latex":
            raw = "\n\n".join(_text(nb, include_code))
            # Use escaped text, never interpolate raw TeX from a notebook.
            table = {c: chr(92) + c for c in "#$%&_{}"}
            table.update({"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"})
            lines = ["".join(table.get(c, c) for c in line) for line in raw.splitlines()]
            tmp.write_text(r"""\documentclass{article}
\begin{document}
\raggedright\ttfamily
""" + "\n\\par\n".join(lines) + "\n\\end{document}\n", encoding="utf-8")
        else:
            from matplotlib.backends.backend_pdf import PdfPages
            from matplotlib.figure import Figure
            lines = [row for line in "\n\n".join(_text(nb, include_code)).splitlines()
                     for row in (textwrap.wrap(line, 88, replace_whitespace=False) or [""])] or [""]
            with PdfPages(tmp) as pdf:
                for offset in range(0, len(lines), 54):
                    fig = Figure(figsize=(8.27, 11.69))
                    fig.text(.06, .95, "\n".join(lines[offset:offset+54]), va="top",
                             family="monospace", fontsize=9, parse_math=False, usetex=False)
                    pdf.savefig(fig)
    return target


def comparison_html(paths, target, summary=None):
    target = destination(target, ".html", *paths)
    if target.exists():
        raise LispynError(f"Report already exists: {target}")
    blocks = []
    if summary is not None:
        blocks.append("<h2>" + escape(summary["split"] + " " + summary["metric"]) + "</h2>")
        blocks.append(_table(summary["runs"]))
        for directory in paths:
            manifest = directory / "manifest.json"
            if manifest.is_file():
                data = json.loads(manifest.read_text(encoding="utf-8"))
                details = {key: data[key] for key in ("config", "environment", "device", "model",
                           "summary", "seed", "dependencies") if key in data}
                blocks.append("<h2>" + escape(directory.name) + "</h2><pre>" +
                              escape(json.dumps(details, indent=2)) + "</pre>")
    else:
        from .parameterization import list_parameters
        if len(paths) < 2:
            raise LispynError("Provide at least two notebooks")
        for index, path in enumerate(paths):
            nb = nbformat.read(path, as_version=4)
            data = {"parameters": list_parameters(nb), "lispyn": nb.metadata.get("lispyn", {}),
                    "kernel": nb.metadata.get("kernelspec", {}),
                    "language": nb.metadata.get("language_info", {})}
            code = "\n".join(c.source for c in nb.cells if c.cell_type == "code").splitlines()
            if index == 0:
                baseline = code
            delta = "\n".join(difflib.unified_diff(baseline, code, paths[0].name, path.name, lineterm=""))
            blocks.append("<h2>" + escape(path.name) + "</h2><pre>" +
                          escape(json.dumps(data, indent=2) + "\n" + delta + "\n" +
                                 "\n".join(_text(nbformat.v4.new_notebook(
                                     cells=[c for c in nb.cells if c.cell_type == "code"]), False))) + "</pre>")
    with atomic_file(target) as tmp:
        tmp.write_text(_page("Lispyn comparison", "".join(blocks)), encoding="utf-8")
    return target


def _table(rows):
    if not rows:
        return "<p>No records yet.</p>"
    keys = list(dict.fromkeys(key for row in rows for key in row))
    def cells(values, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"
    return ("<table><thead>" + cells(keys, "th") + "</thead><tbody>" +
            "".join(cells([row.get(k, "") for k in keys], "td") for row in rows) + "</tbody></table>")


def dashboard(database, output):
    from .tracking import runs
    output = destination(output, ".html", database)
    if output.exists():
        raise LispynError(f"Report already exists: {output}")
    records = runs(database)
    body = [_table([{k: v for k, v in row.items() if k != "metrics"} for row in records])]
    for record in records:
        body.append("<h2>" + escape(record["name"]) + " · " + str(int(record["id"])) + "</h2>")
        body.append(_table(record["metrics"]))
    with atomic_file(output) as stage:
        stage.write_text(_page("Lispyn experiments", "".join(body)), encoding="utf-8")
    return output
