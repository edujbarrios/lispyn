"""Regression cases for scientific integrity and opt-in workflows."""
import errno
import json
from pathlib import Path
from unittest.mock import patch

import nbformat
import pytest

from lispyn import cli, notebooks
from lispyn.capsule import reproduce_capsule
from lispyn.diagnostics import inspect_network, warnings
from lispyn.parameterization import apply_overrides, build_sweep
from lispyn.tracking import experiment, runs


def notebook():
    return nbformat.v4.new_notebook(
        metadata={"lispyn": {"source": "test.hy", "source_sha256": "a" * 64}},
        cells=[nbformat.v4.new_code_cell("seed=1\nepochs=2", metadata={"tags": ["parameters"]}),
               nbformat.v4.new_code_cell("print(epochs)", execution_count=2, outputs=[
                   nbformat.v4.new_output("stream", name="stdout", text="2")])])


def test_override_invalidates_outputs_and_keeps_history():
    nb = notebook()
    apply_overrides(nb, {"epochs": 20})
    apply_overrides(nb, {"seed": 12})
    assert nb.metadata.lispyn.overridden_parameters == ["epochs", "seed"]
    assert all(not c.outputs and c.execution_count is None for c in nb.cells)


def test_config_protected(tmp_path):
    source = tmp_path / "test.hy"
    source.write_text("(print 1)")
    params = tmp_path / "params.json"
    params.write_text("{}")
    assert cli.main(["build", str(source), "--params", str(params), "-o", str(params)]) == 1
    assert params.read_text() == "{}"


def test_snapshot(tmp_path):
    path = tmp_path / "test.hy"
    path.write_text("(print 1)")

    def compiler(snapshot, cwd):
        path.write_text("(print 2)")
        assert snapshot.read_text() == "(print 1)"
        assert cwd == path.parent
        return "print(1)"

    with patch.object(notebooks, "compile_hy", compiler):
        assert notebooks.build_notebook(path).cells[-1].source == "print(1)"


def test_portable_sweep(tmp_path):
    with patch.object(Path, "hardlink_to", side_effect=OSError(errno.EOPNOTSUPP, "unsupported")):
        manifest = build_sweep(notebook(), {"epochs": [1, 2]}, tmp_path)
    assert len(json.loads(manifest.read_text())["variants"]) == 2


def test_restore_rolls_back(tmp_path):
    with patch("lispyn.capsule._verify_capsule", return_value=({}, {"x": b"1", "x/y": b"2"})):
        with pytest.raises(OSError):
            reproduce_capsule("dummy", tmp_path / "restored")
    assert not list(tmp_path.iterdir())


def test_sweep_resume(tmp_path):
    from lispyn.experiments import run_sweep
    with patch("lispyn.experiments.execute_notebook") as execute:
        args = (notebook(), {"epochs": [1, 2]}, tmp_path / "grid", tmp_path)
        assert run_sweep(*args, jobs=2)["completed"] == 2
        # The same notebook instance has stable cell IDs.
        assert run_sweep(*args, resume=True)["skipped"] == 2
        assert execute.call_count == 2


def test_reader_warnings(tmp_path):
    source = tmp_path / "test.hy"
    source.write_text('(print "(train-for)")\n(.backward loss)')
    assert [w["code"] for w in warnings(source)] == ["LP104"]


def test_inspection(tmp_path):
    pytest.importorskip("torch")
    source = tmp_path / "model.hy"
    source.write_text('(raise (RuntimeError))\n(defnetwork net [2] (linear 8) (relu) (linear 1))')
    assert inspect_network(source)[0]["parameters"] == 33


@pytest.mark.parametrize("kind,suffix", [("pdf", ".pdf"), ("latex", ".tex"), ("quarto", ".qmd"),
                                          ("html", ".html"), ("colab", ".colab.ipynb")])
def test_export(tmp_path, kind, suffix):
    source = tmp_path / "report.ipynb"
    nbformat.write(notebook(), source)
    assert cli.main(["export", str(source), "--" + kind]) == 0
    assert (tmp_path / ("report" + suffix)).stat().st_size


def test_tracking(tmp_path):
    path = tmp_path / "log.db"
    with experiment("example", database=path, epochs=3) as log:
        log("loss", .2, 1)
    assert runs(path)[0]["metrics"][0]["value"] == .2
    with pytest.raises(RuntimeError):
        with experiment("failure", database=path):
            raise RuntimeError
    assert runs(path)[0]["status"] == "failed"


def test_comparison(tmp_path):
    paths = [tmp_path / name for name in ("a.ipynb", "b.ipynb")]
    for path in paths:
        nbformat.write(notebook(), path)
    target = tmp_path / "report.html"
    assert cli.main(["compare", *map(str, paths), "--html", "--output", str(target)]) == 0
    assert "epochs" in target.read_text()


def test_inline_lint():
    from lispyn.agent_tools import lint_text
    assert lint_text("(print 1)")["ok"]
    assert not lint_text("(print")["ok"]


def test_hardware_cli(capsys):
    assert cli.main(["doctor", "--hardware", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["hardware"]["device"]


def test_checkpoint_sampler(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from lispyn.training_state import auto_resume, save_training_state

    class Sampler:
        position = 3

        def state_dict(self):
            return {"position": self.position}

        def load_state_dict(self, state):
            self.position = state["position"]

    sampler = Sampler()
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    path = tmp_path / "training.pt"
    save_training_state(model, optimizer, path, epoch=2, sampler=sampler)
    sampler.position = 0
    monkeypatch.setenv("LISPYN_RESUME", "1")
    assert auto_resume(model, optimizer, path, sampler=sampler)["epoch"] == 2
    assert sampler.position == 3
