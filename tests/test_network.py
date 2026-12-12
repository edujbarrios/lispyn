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
