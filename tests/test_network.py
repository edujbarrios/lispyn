from pathlib import Path
import pytest
from lispyn.compiler import compile_hy
from lispyn.notebooks import build_notebook

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/declarative_network.hy"


def test_network_compiles_without_torch():
    assert "make_network" in compile_hy(EXAMPLE)
    assert any("make_network" in c.source for c in build_notebook(EXAMPLE).cells)


def test_native_network_cpu_and_gradients():
    torch = pytest.importorskip("torch")
    namespace = {}
    exec(compile(compile_hy(EXAMPLE), str(EXAMPLE), "exec"), namespace)
    model = namespace["model"]
    assert isinstance(model, torch.nn.Sequential)
    assert model.network_output_shape == (10,)
    assert "skip" in model.network_dot
    namespace["logits"].sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert namespace["image_classifier"]() is not model


def test_shape_validation():
    pytest.importorskip("torch")
    from lispyn.network import make_network
    with pytest.raises(ValueError, match="residual shape mismatch"):
        make_network([3, 8, 8], [["residual", ["conv2d", 4, ":padding", 1]]])
    with pytest.raises(ValueError, match="nonpositive"):
        make_network([3, 2, 2], [["conv2d", 4, ":kernel", 5]])
    with pytest.raises(ValueError, match="flat"):
        make_network([3, 8, 8], [["linear", 10]])
    with pytest.raises(ValueError, match="duplicate"):
        make_network([3, 8, 8], [["conv2d", 4, ":kernel", 3, ":kernel", 1]])


def test_projected_residual_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    source = tmp_path / "projection.hy"
    source.write_text(
        '(require lispyn.macros [defnetwork])\n'
        '(defnetwork projected [3 8 8]\n'
        '  (residual (projection (conv2d 8 :kernel 1 :stride 2))\n'
        '    (conv2d 8 :kernel 3 :padding 1 :stride 2) (relu))\n'
        '  (global-average-pool) (linear 4))\n'
        '(setv model (projected))\n', encoding="utf-8")
    ns = {}
    exec(compile(compile_hy(source), str(source), "exec"), ns)
    model = ns["model"]
    result = model(torch.ones(2, 3, 8, 8))
    assert tuple(result.shape) == (2, 4)
    assert model.network_shapes[0]["projection"][0]["output"] == [8, 4, 4]
    assert "projection" in model.network_dot
    result.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    from lispyn.network import make_network
    with pytest.raises(ValueError, match="residual shape mismatch"):
        make_network([3, 8, 8], [["residual", ["projection", ["identity"]], ["conv2d", 8]]])


def test_inspection(tmp_path):
    from lispyn.diagnostics import inspect_network
    pytest.importorskip("torch")
    source = tmp_path / "model.hy"
    source.write_text('(raise (RuntimeError))\n(defnetwork net [2] (linear 8) (relu) (linear 1))')
    assert inspect_network(source)[0]["parameters"] == 33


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
