"""Keep the concise landing page grounded in a runnable example."""
from pathlib import Path
import re
import pytest
from lispyn.compiler import compile_hy
from lispyn.notebooks import build_notebook

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/readme_quickstart.hy"


def test_readme_links_and_length():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    catalog = (ROOT / "supported_macros/README.md").read_text(encoding="utf-8")
    assert len(readme) < 4500
    assert "142 supported macros" in readme and "142 macros" in catalog
    for target in ("examples/quickstart.hy", "examples/showcase.hy",
                   "examples/hello.hy", "supported_macros/README.md",
                   "REPRODUCIBILITY.md", "AGENTS.md", "MACRO_AUTHORING.md"):
        assert target in readme
        assert (ROOT / target).exists()
    assert "pip install lispyn" in readme
    assert "pip install -r requirements.txt" in readme
    assert "PyTorch is installed separately" in readme
    assert all(command in readme for command in ("lispyn run study.hy", "lispyn build study.hy", "lispyn execute study.hy"))
    assert "only build trusted Hy" in readme


def test_readme_example_is_verbatim_and_compiles():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    snippet, = re.findall(r"```hy\n(.*?)```", readme, re.S)
    assert snippet == EXAMPLE.read_text(encoding="utf-8")
    assert "make_network" in compile_hy(EXAMPLE)
    assert any("make_network" in c.source for c in build_notebook(EXAMPLE).cells)


def test_readme_example_runs_on_cpu():
    pytest.importorskip("torch")
    ns = {}
    exec(compile(compile_hy(EXAMPLE), str(EXAMPLE), "exec"), ns)
    assert len(ns["losses"]) == 20
    assert ns["model"].network_output_shape == (1,)
