"""Command-line interface for Lispyn.

Copyright 2026 Eduardo J. Barrios. SPDX-License-Identifier: Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from . import __version__
from .storage import atomic_file, destination
from .compiler import LispynError, check_source, run_hy
from .notebooks import build_notebook, execute_notebook, write_notebook
from .reproducibility import summarize_run
from .scaffold import create_experiment
from .gallery import generate_gallery
from .doctor import inspect_environment, format_report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lispyn", description="Create AI notebooks from Hy using native Python and PyTorch."
    )
    p.add_argument("--version", action="version", version=f"lispyn {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    schema = sub.add_parser("schema", help="List public macro signatures as JSON without expansion")
    schema.add_argument("--macro", help="Return only the named public macro")
    for name, description in (
        ("lint", "Check Hy reader syntax without compilation"),
        ("explain", "Describe top-level Hy forms without macro expansion"),
        ("inspect", "Inspect generated Python notebook cells from trusted Hy"),
    ):
        action = sub.add_parser(name, help=description)
        action.add_argument("source", type=Path)
        action.add_argument("--json", action="store_true", help="Machine-readable output")
    python_export = sub.add_parser("export-python", help="Translate trusted Hy to a Python script")
    python_export.add_argument("source", type=Path)
    python_export.add_argument("-o", "--output", type=Path, help="New .py file; defaults to source.py")
    health = sub.add_parser("doctor", help="Inspect installation and optional tools without modifying anything")
    health.add_argument("--json", action="store_true", help="Print machine-readable environment summary")
    for name, help_text in [
        ("build", "Generate a Python Jupyter notebook without executing it"),
        ("execute", "Generate, execute, and save the Jupyter notebook"),
        ("run", "Run the Hy file directly without creating a notebook"),
    ]:
        action = sub.add_parser(name, help=help_text)
        action.add_argument("source", type=Path, help="Trusted .hy source file")
        if name != "run":
            action.add_argument("-o", "--output", type=Path, default=None)
            action.add_argument("--force", action="store_true", help="Allow replacing an unrelated notebook")
            action.add_argument(
                "--params", type=Path, dest="params_file",
                help="JSON object of experiment-params overrides",
            )
            action.add_argument(
                "--set", dest="set_values", action="append", default=[],
                metavar="NAME=JSON",
                help="Override a Hy parameter with a strict JSON literal (repeatable)",
            )
        if name == "execute":
            action.add_argument("--resume", action="store_true", help="Enable auto-resume in cooperating training code")
            action.add_argument("--timeout", type=int, default=900, help="Per-cell timeout in seconds")
            action.add_argument("--kernel", default="python3", help="Installed Jupyter kernel name")
    parameters = sub.add_parser(
        "parameters", help="List Hy experiment-params without running notebook code"
    )
    parameters.add_argument("source", type=Path, help="Trusted Hy source")
    parameters.add_argument("--json", action="store_true", help="Machine-readable defaults")
    sweep = sub.add_parser(
        "sweep", help="Generate reproducible parameter-grid notebooks without executing them"
    )
    sweep.add_argument("source", type=Path, help="Trusted Hy experiment source")
    sweep.add_argument("--grid", required=True, type=Path, help="JSON object of parameter arrays")
    sweep.add_argument(
        "-o", "--output-dir", required=True, type=Path,
        help="New directory for variant notebooks and sweep.json",
    )
    export = sub.add_parser(
        "export", help="Export a Jupyter notebook to shareable Markdown without execution"
    )
    export.add_argument("notebook", type=Path, help="Existing .ipynb (executed or unexecuted)")
    export.add_argument("-o", "--output", type=Path, help="Markdown output; defaults to notebook.md")
    export.add_argument(
        "--hide-code", action="store_true",
        help="Include Markdown and results without Python source cells",
    )
    audit = sub.add_parser(
        "audit", help="Check notebook execution, errors and Hy source provenance without execution"
    )
    audit.add_argument("notebook", type=Path, help="Existing Jupyter .ipynb file")
    audit.add_argument("--source", type=Path, help="Original .hy source for SHA-256 verification")
    audit.add_argument("--json", action="store_true", help="Output machine-readable audit summary")
    capsule = sub.add_parser(
        "capsule", help="Package a completed Hy experiment and Jupyter notebook into a verified ZIP"
    )
    capsule.add_argument("source", type=Path, help="Original Hy source .hy")
    capsule.add_argument("notebook", type=Path, help="Fully executed Jupyter .ipynb")
    capsule.add_argument("-o", "--output", required=True, type=Path, help="New .zip output")
    capsule.add_argument("--run", type=Path, help="Optional completed run directory (JSON metrics only)")
    capsule.add_argument("--reproducible", action="store_true", help="Record packaging environment and RO-Crate metadata")
    capsule.add_argument("--lockfile", type=Path, help="Explicit reviewed dependency lockfile")
    capsule.add_argument("--dataset", action="append", default=[], metavar="ID=PATH", help="Hash dataset file without archiving it")
    capsule.add_argument("--git-commit", help="Full source commit ID, supplied by author")
    capsule.add_argument("--checkpoint", type=Path, help="Explicit opaque checkpoint, max 64 MiB")
    reproduce = sub.add_parser("reproduce", help="Verify and restore a capsule; never execute automatically")
    reproduce.add_argument("archive", type=Path)
    reproduce.add_argument("-o", "--output", required=True, type=Path)
    verify = sub.add_parser(
        "verify-capsule", help="Verify an experiment ZIP offline without extraction or execution"
    )
    verify.add_argument("archive", type=Path, help="Previously created Lispyn capsule .zip")
    verify.add_argument("--json", action="store_true", help="Print machine-readable integrity findings")
    verify.add_argument("--dataset", action="append", metavar="ID=PATH", help="Verify every declared external dataset (repeatable)")
    gallery = sub.add_parser(
        "gallery", help="Compile examples into example_generated_notebooks/ without execution"
    )
    gallery.add_argument("--source-dir", type=Path, default=Path("examples"))
    gallery.add_argument("--output-dir", type=Path, default=Path("example_generated_notebooks"))
    leaderboard = sub.add_parser(
        "leaderboard", help="Rank saved Lispyn experiments automatically (no training)"
    )
    leaderboard.add_argument("directory", type=Path, help="Parent directory of saved run histories")
    leaderboard.add_argument("--metric", default="loss", help="Unprefixed metric (loss, accuracy)")
    leaderboard.add_argument("--split", choices=("train", "val"), default="val")
    leaderboard.add_argument("--mode", choices=("min", "max"), default=None)
    leaderboard.add_argument("--rank-by", choices=("best", "final"), default="best")
    leaderboard.add_argument("--top", type=int, default=10, help="Show the top 1–100 runs")
    leaderboard.add_argument("--strict", action="store_true", help="Fail on invalid/incomplete runs")
    leaderboard.add_argument("--json", action="store_true", help="Print machine-readable summary")
    leaderboard.add_argument("-o", "--output", type=Path, help="Save .md, .csv, or .json report")
    compare = sub.add_parser("compare", help="Compare two or more saved Lispyn runs")
    compare.add_argument("directories", nargs="+", type=Path, help="Run directories with history.json")
    compare.add_argument("--metric", default="loss", help="Metric name without train_/val_ prefix")
    compare.add_argument("--split", choices=("train", "val"), default="val")
    compare.add_argument("--mode", choices=("min", "max"), default=None)
    compare.add_argument("--baseline", help="Run directory name for relative best/final gains")
    compare.add_argument("--output", type=Path, help="Export summary as .md, .csv, or .json")
    compare.add_argument("--plot", type=Path, help="Save combined PNG/SVG plot (requires plots extra)")
    compare.add_argument("--theme", default="docusaurus-dark",
                         choices=("clean", "paper", "dark", "docusaurus-dark"))
    compare.add_argument("--palette", default="turquoise-spectrum",
                         choices=("turquoise-spectrum",))
    cv = sub.add_parser("cv-summary", help="Summarize numeric cross-validation fold scores")
    cv.add_argument("scores", nargs="+", type=float, help="One metric score per validation fold")
    cv.add_argument("--metric", default="score", help="Metric name, e.g. val_accuracy")
    cv.add_argument("--output", type=Path, help="Optional .json summary output")
    starter = sub.add_parser("new", help="Create a ready-to-edit Hy/Jupyter experiment")
    starter.add_argument("source", type=Path, help="Path for a new .hy file")
    report = sub.add_parser("report", help="Summarize a saved Lispyn experiment")
    report.add_argument("directory", type=Path, help="Directory with manifest.json")
    report.add_argument("--plot", type=Path, help="Save an optional PNG/SVG metric plot")
    report.add_argument("--metric", default="loss", help="Metric to plot (default: loss)")
    report.add_argument("--theme", default="clean", choices=["clean", "dark", "paper", "docusaurus-dark"])
    report.add_argument("--title", help="Custom plot title")
    report.add_argument("--subtitle", help="Optional secondary title")
    report.add_argument("--palette", choices=["turquoise-spectrum"],
                        help="Named color palette for the curves")
    report.add_argument("--linewidth", type=float, default=2.2)
    report.add_argument("--fill-alpha", type=float, default=0.0)
    report.add_argument("--xlabel", default="Epoch", help="Horizontal axis label")
    report.add_argument("--ylabel", help="Vertical axis label")
    report.add_argument("--train-color", help="Matplotlib training-curve color")
    report.add_argument("--val-color", help="Matplotlib validation-curve color")
    sub.add_parser("mcp", help="Serve macro schema and inline lint over stdio (agents extra)")
    health.add_argument("--hardware", action="store_true")
    network = sub.add_parser("inspect-network", help="Inspect literal defnetwork shapes and memory")
    network.add_argument("source", type=Path)
    network.add_argument("--json", action="store_true")
    compare.add_argument("--html", action="store_true", help="Write comparison.html or --output")
    formats = export.add_mutually_exclusive_group()
    for kind in ("html", "latex", "pdf", "quarto", "colab"):
        formats.add_argument("--" + kind, dest="format", action="store_const", const=kind)
    sweep.add_argument("--execute", action="store_true")
    sweep.add_argument("--jobs", type=int, default=1)
    sweep.add_argument("--resume", action="store_true")
    live = sub.add_parser("watch", help="Rebuild trusted Hy when its contents change")
    live.add_argument("source", type=Path)
    live.add_argument("-o", "--output", type=Path)
    live.add_argument("--execute", action="store_true")
    live.add_argument("--interval", type=float, default=1)
    dashboard = sub.add_parser("dashboard", help="Export the local tracker to standalone HTML")
    dashboard.add_argument("--database", type=Path, default=Path("lispyn.sqlite"))
    dashboard.add_argument("-o", "--output", type=Path, default=Path("dashboard.html"))
    history = sub.add_parser("runs", help="Show local SQLite experiment records")
    history.add_argument("--database", type=Path, default=Path("lispyn.sqlite"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "mcp":
            from .agent_tools import serve
            serve()
            return 0
        if args.command == "dashboard":
            from .reports import dashboard
            print(dashboard(args.database, args.output))
            return 0
        if args.command == "runs":
            from .tracking import runs
            print(json.dumps(runs(args.database), indent=2))
            return 0
        if args.command == "inspect-network":
            from .diagnostics import inspect_network
            models = inspect_network(args.source)
            if args.json:
                print(json.dumps(models, indent=2))
            else:
                for model in models:
                    print(model["name"], model["parameters"], "parameters,", model["parameter_bytes"], "bytes")
                    for layer in model["layers"]:
                        print(layer["layer"], layer["input"], "->", layer["output"], layer["parameters"])
            return 0
        if args.command in ("schema", "lint", "explain", "inspect", "export-python"):
            from .developer_tools import macro_schema, source_structure, inspect_source, export_python
            if args.command == "schema":
                print(json.dumps(macro_schema(args.macro), indent=2))
                return 0
            if args.command == "export-python":
                path = export_python(args.source, args.output)
                print(f"Exported Python: {path}")
                return 0
            if args.command == "inspect":
                report = inspect_source(args.source)
                if args.json:
                    print(json.dumps(report, indent=2))
                else:
                    for cell in report["cells"]:
                        print(f"# Cell {cell['index']} ({cell['type']})")
                        print(cell["source"])
                return 0
            report = source_structure(args.source)
            if args.command == "lint" and report["ok"]:
                from .diagnostics import warnings
                report["warnings"] = warnings(args.source)
                if not args.json:
                    for warning in report["warnings"]:
                        print(warning["code"], "line", warning["line"], warning["message"])
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(f"{report['source']}: {'valid syntax' if report['ok'] else 'syntax error'}")
                for issue in report["issues"]:
                    print(issue)
                if args.command == "explain":
                    for form in report["forms"]:
                        print(f"Line {form['line']}: {form['head']}")
            return 0 if report["ok"] else 1
        if args.command == "doctor":
            report = inspect_environment()
            if args.hardware:
                from .diagnostics import hardware
                report["hardware"] = hardware()
                if not args.json:
                    print(json.dumps(report["hardware"], indent=2))
            print(json.dumps(report, indent=2) if args.json else format_report(report))
            return 0
        if args.command == "leaderboard":
            from .leaderboard import (
                discover_leaderboard, format_leaderboard, save_leaderboard
            )
            summary = discover_leaderboard(
                args.directory, metric=args.metric, split=args.split, mode=args.mode,
                rank_by=args.rank_by, top=args.top, strict=args.strict,
            )
            print(json.dumps(summary, indent=2) if args.json else format_leaderboard(summary))
            if args.output is not None:
                print(f"Leaderboard saved: {save_leaderboard(summary, args.output)}",
                      file=sys.stderr if args.json else sys.stdout)
            return 0
        if args.command == "compare":
            if args.html:
                from .reports import comparison_html
                if all(path.suffix == ".ipynb" for path in args.directories):
                    print(comparison_html(args.directories, args.output or Path("comparison.html")))
                    return 0
            from .comparison import compare_experiments, format_comparison, save_comparison
            summary = compare_experiments(args.directories, metric=args.metric,
                                          split=args.split, mode=args.mode, baseline=args.baseline)
            print(format_comparison(summary))
            if args.html:
                print(comparison_html(args.directories, args.output or Path("comparison.html"), summary))
            elif args.output is not None:
                print(f"Summary saved: {save_comparison(summary, args.output)}")
            if args.plot is not None:
                from .plots import plot_comparison
                import matplotlib.pyplot as plt
                sources = {path.name: path / "history.json" for path in args.directories}
                fig = plot_comparison(sources, metric=args.metric, split=args.split,
                                      theme=args.theme, palette=args.palette,
                                      save=args.plot)
                plt.close(fig)
                print(f"Plot saved: {args.plot.expanduser().resolve()}")
            return 0
        if args.command == "cv-summary":
            from .cross_validation import summarize_cv_scores
            summary = summarize_cv_scores(args.scores, metric=args.metric)
            report = json.dumps(summary, indent=2)
            print(report)
            if args.output is not None:
                path = args.output.expanduser()
                if path.suffix.lower() != ".json":
                    raise LispynError("CV summary output must be .json")
                path.parent.mkdir(parents=True, exist_ok=True)
                with atomic_file(destination(path, ".json")) as staged:
                    staged.write_text(report + "\n", encoding="utf-8")
                print(f"Summary saved: {path}")
            return 0
        if args.command == "capsule":
            from .capsule import create_capsule
            datasets = []
            for item in args.dataset:
                if "=" not in item:
                    raise LispynError("--dataset must use ID=PATH")
                datasets.append(item.split("=", 1))
            output = create_capsule(
                args.source, args.notebook, args.output, run=args.run,
                reproducible=args.reproducible, lockfile=args.lockfile,
                datasets=datasets, git_commit=args.git_commit, checkpoint=args.checkpoint,
            )
            print(f"Created verified-source experiment capsule: {output}")
            print("Review notebook cells and outputs for sensitive data before sharing.")
            return 0
        if args.command == "reproduce":
            from .capsule import reproduce_capsule
            reproduce_capsule(args.archive, args.output)
            print(f"Verified capsule restored to {args.output}")
            print("Review source, notebook, dependencies and checkpoint before running.")
            return 0
        if args.command == "verify-capsule":
            from .capsule import verify_capsule
            datasets = None
            if args.dataset is not None:
                datasets = []
                for item in args.dataset:
                    if "=" not in item:
                        raise LispynError("--dataset must use ID=PATH")
                    datasets.append(item.split("=", 1))
            report = verify_capsule(args.archive, datasets=datasets)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(
                    f"Capsule verified: {report['files_verified']} files; "
                    f"{report['executed_code_cells']} executed cells; "
                    f"source SHA-256 {report['source_sha256']}"
                )
                if "datasets_verified" in report:
                    print(f"External datasets verified: {report['datasets_verified']}")
                print("SHA-256 is an integrity check, not proof of authorship or research accuracy.")
            return 0
        if args.command == "audit":
            from .notebook_audit import audit_notebook
            audit = audit_notebook(args.notebook, source=args.source)
            if args.json:
                print(json.dumps(audit, indent=2))
            else:
                verdict = "READY" if audit["ready_to_share"] else "NOT READY"
                print(f"Notebook audit: {verdict} ({audit['notebook']})")
                print(
                    f"Code executed: {audit['executed_code_cells']}/{audit['code_cells']}; "
                    f"error cells: {audit['error_cells']}"
                )
                if audit["source_verified"] is True:
                    print("Hy source hash: verified")
                elif audit["source_verified"] is None:
                    print("Hy source hash: not independently verified (use --source)")
                else:
                    print("Hy source hash: mismatch")
                if audit["issues"]:
                    print("Issues: " + ", ".join(audit["issues"]))
            return 0 if audit["ready_to_share"] else 1
        if args.command == "export":
            if args.format:
                from .reports import export_report
                print(export_report(args.notebook, args.format, args.output, not args.hide_code))
                return 0
            from .notebook_export import export_markdown
            output = args.output or args.notebook.with_suffix(".md")
            path = export_markdown(args.notebook, output, include_code=not args.hide_code)
            print(f"Exported notebook report: {path}")
            return 0
        if args.command == "gallery":
            paths = generate_gallery(args.source_dir, args.output_dir)
            for path in paths:
                print(f"Generated: {path}")
            return 0
        if args.command == "new":
            print(f"Created: {create_experiment(args.source)}")
            return 0
        if args.command == "report":
            print(summarize_run(args.directory))
            if args.plot is not None:
                from .plots import plot_history
                fig = plot_history(args.directory / "history.json",
                                   metric=args.metric, save=args.plot,
                                    theme=args.theme, title=args.title, subtitle=args.subtitle,
                                   palette=args.palette, linewidth=args.linewidth,
                                   fill_alpha=args.fill_alpha,
                                   xlabel=args.xlabel, ylabel=args.ylabel,
                                   train_color=args.train_color,
                                   val_color=args.val_color)
                import matplotlib.pyplot as plt
                plt.close(fig)
                print(f"Plot saved: {args.plot.expanduser().resolve()}")
            return 0
        source = check_source(args.source)
        if args.command == "run":
            return run_hy(source)
        output = getattr(args, "output", None) or source.with_suffix(".ipynb")
        if args.command in ("build", "execute", "watch"):
            output = destination(output, ".ipynb", source, getattr(args, "params_file", None))
        if args.command == "watch":
            from .experiments import watch
            return watch(source, output, args.execute, args.interval, main)
        notebook = build_notebook(source)
        if args.command in ("parameters", "sweep", "build", "execute"):
            from .parameterization import (
                apply_overrides, build_sweep, list_parameters,
                load_json_object, merge_overrides,
            )
        if args.command == "parameters":
            parameters = list_parameters(notebook)
            if args.json:
                print(json.dumps({
                    "source": source.name,
                    "source_sha256": notebook.metadata.lispyn.source_sha256,
                    "parameters": parameters,
                }, indent=2))
            elif not parameters:
                print("No experiment parameters declared")
            else:
                for parameter in parameters:
                    default = (repr(parameter["default"]) if parameter["literal"]
                               else parameter["expression"] + " [expression]")
                    print(f'{parameter["name"]} = {default}')
            return 0
        if args.command == "sweep":
            if args.execute or args.resume:
                from .experiments import run_sweep
                print(json.dumps(run_sweep(notebook, load_json_object(args.grid),
                                          args.output_dir, source.parent, args.jobs, args.resume)))
                return 0
            if args.jobs != 1:
                raise LispynError("--jobs requires --execute or --resume")
            manifest = build_sweep(
                notebook, load_json_object(args.grid), args.output_dir
            )
            print(f"Generated parameter sweep: {manifest}")
            return 0
        overrides = merge_overrides(
            load_json_object(args.params_file) if args.params_file is not None else {},
            args.set_values,
        )
        if overrides:
            apply_overrides(notebook, overrides)
        if output.exists() and not args.force:
            try:
                import nbformat
                prior = nbformat.read(output, as_version=4)
                related = prior.metadata.get("lispyn", {}).get("source") == source.name
            except (ValueError, AttributeError, OSError, nbformat.reader.NotJSONError):
                related = False
            if not related and args.command == "build":
                raise LispynError("Unrelated notebook exists. Choose another output or use --force")
        else:
            related = True
        if args.command == "build":
            print(f"Generated: {write_notebook(notebook, output)}")
            return 0
        if args.timeout < -1:
            raise LispynError("--timeout must be -1 (unlimited) or a nonnegative number")
        try:
            execute_notebook(notebook, cwd=source.parent, timeout=args.timeout, kernel=args.kernel, resume=args.resume)
        except Exception:
            recovery = output
            try:
                if output.exists():
                    with tempfile.NamedTemporaryFile(
                        dir=output.parent, prefix=output.stem + ".failed-",
                        suffix=".ipynb", delete=False,
                    ) as handle:
                        recovery = Path(handle.name)
                write_notebook(notebook, recovery)
                print(f"Partial notebook saved: {recovery}", file=sys.stderr)
            except Exception as error:
                if recovery != output:
                    recovery.unlink(missing_ok=True)
                print(f"Could not save partial notebook: {error}", file=sys.stderr)
            raise
        if not related:
            with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.stem + ".executed-",
                                             suffix=".ipynb", delete=False) as handle:
                output = Path(handle.name)
            print("Preserved unrelated output. Use --force to replace it.", file=sys.stderr)
        write_notebook(notebook, output)
        print(f"Executed and saved: {Path(output).resolve()}")
        return 0
    except (LispynError, OSError) as exc:
        print(f"lispyn: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # A failed notebook should not be reported as a successful run.
        print(f"lispyn: execution failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
