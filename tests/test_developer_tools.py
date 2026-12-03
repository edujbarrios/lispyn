"""Developer tools must preserve the compile/execute trust boundary."""
import json
import re

import pytest

from lispyn import __version__
from lispyn.cli import main
from lispyn.compiler import LispynError
from lispyn.developer_tools import macro_schema, source_structure, inspect_source, export_python


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"lispyn {__version__}"


def test_schema_matches_all_macros(capsys):
    from importlib.resources import files
    text = files("lispyn").joinpath("macros.hy").read_text(encoding="utf-8")
    expected = set(re.findall(r"(?m)^\(defmacro\s+([a-z][\w-]*)\b", text))
    actual = macro_schema()["macros"]
    assert {m["name"] for m in actual} == expected
    assert len(actual) == len(expected) >= 106
    assert main(["schema", "--macro", "defmodel"]) == 0
    assert json.loads(capsys.readouterr().out)["macros"][0]["name"] == "defmodel"
    with pytest.raises(LispynError):
        macro_schema("not-a-macro")


def test_read_only_tools(tmp_path, capsys):
    source = tmp_path / "study.hy"
    marker = tmp_path / "must-not-exist"
    source.write_text(f'(import pathlib)\n(.write_text (pathlib.Path {json.dumps(str(marker))}) "oops")\n', encoding="utf-8")
    assert main(["lint", str(source), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["explain", str(source), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["forms"][0]["head"] == "import"
    assert not marker.exists()
    report = inspect_source(source)
    assert any("write_text" in cell["source"] for cell in report["cells"])
    assert not marker.exists()
    output = export_python(source)
    assert output.suffix == ".py" and "write_text" in output.read_text(encoding="utf-8")
    assert not marker.exists()
    with pytest.raises(LispynError, match="already exists"):
        export_python(source)


def test_lint_invalid_syntax(tmp_path, capsys):
    source = tmp_path / "bad.hy"
    source.write_text("(print 1", encoding="utf-8")
    assert not source_structure(source)["ok"]
    assert main(["lint", str(source)]) == 1
    assert "syntax error" in capsys.readouterr().out


def test_device_and_profiler_macros_compile(tmp_path):
    from lispyn.compiler import compile_hy
    source = tmp_path / "devices.hy"
    source.write_text('(require lispyn.macros [with-device with-profiler])\n(import torch)\n(with-device [device "cpu"] (print device))\n(with-profiler [prof [torch.profiler.ProfilerActivity.CPU]] (torch.ones 8))\n', encoding="utf-8")
    result = compile_hy(source)
    assert "resolve_device" in result and "from torch.profiler import profile" in result


def test_device_and_profiler_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    from lispyn.devices import resolve_device
    from lispyn.compiler import compile_hy
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type in ("cpu", "cuda", "mps")
    with pytest.raises(ValueError):
        resolve_device("meta")
    source = tmp_path / "profile.hy"
    source.write_text('(require lispyn.macros [with-device with-profiler])\n(import torch)\n(setv result (with-device [device "cpu"] (torch.ones 8 :device device)))\n(setv prof (with-profiler [p [torch.profiler.ProfilerActivity.CPU]] (torch.ones 8)))\n', encoding="utf-8")
    ns = {}
    exec(compile(compile_hy(source), str(source), "exec"), ns)
    assert ns["result"].device.type == "cpu"
    assert len(ns["prof"].key_averages()) > 0
