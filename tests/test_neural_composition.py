"""Native PyTorch composition and versioned epoch-boundary continuation."""
from pathlib import Path
import random
import subprocess
import sys

import pytest

from lispyn.compiler import compile_hy
from lispyn.notebooks import build_notebook

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "neural_composition.hy"


def test_neural_example_compiles():
    code = compile_hy(EXAMPLE)
    assert "make_mlp" in code and "make_transformer" in code
    nb = build_notebook(EXAMPLE)
    assert any("make_attention" in cell.source for cell in nb.cells if cell.cell_type == "code")


def test_neural_example_runs_cpu(tmp_path):
    pytest.importorskip("torch")
    source = tmp_path / EXAMPLE.name
    source.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "lispyn.cli", "run", str(source)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "Native neural composition passed:" in result.stdout


def test_architectures_and_backward():
    torch = pytest.importorskip("torch")
    from lispyn.architectures import make_mlp, make_cnn, Residual, make_attention, make_transformer
    model = make_mlp(input=4, hidden=[8], output=2)
    other = make_mlp(input=4, hidden=[8], output=2)
    assert model[0] is not other[0]
    output = model(torch.ones(3, 4))
    assert output.shape == (3, 2)
    output.sum().backward()
    assert model[0].weight.grad is not None
    assert make_cnn(in_channels=1, channels=[4], classes=3)(torch.ones(2, 1, 5, 5)).shape == (2, 3)
    with pytest.raises(ValueError, match="shapes"):
        Residual(torch.nn.Linear(4, 1))(torch.ones(2, 4))
    with pytest.raises(ValueError):
        make_mlp(input=0, hidden=[8], output=2)
    x = torch.ones(2, 3, 8)
    assert make_attention(8, 2)(x, x, x)[0].shape == x.shape
    assert make_transformer(8, 2, layers=1, dim_feedforward=16)(x).shape == x.shape


def test_pipeline_validate_before_running():
    from lispyn.experiment_tools import run_pipeline
    seen = []
    def record(x):
        seen.append(x)
        return x + 1
    with pytest.raises(ValueError):
        run_pipeline(1, [("x", record), ("x", record)])
    assert not seen
    result = run_pipeline(1, [("one", record), ("two", record)])
    assert seen == [1, 2]
    assert result == {"result": 3, "stages": {"one": 2, "two": 3}}


def test_hooks_capture_cleanup_and_limits():
    torch = pytest.importorskip("torch")
    from lispyn.experiment_tools import forward_hooks, activation_capture
    model = torch.nn.Linear(4, 2)
    before = len(model._forward_hooks)
    with pytest.raises(RuntimeError):
        with forward_hooks([(model, lambda *args: None)]):
            assert len(model._forward_hooks) == before + 1
            raise RuntimeError("fail")
    assert len(model._forward_hooks) == before
    with activation_capture([("layer", model)]) as captured:
        out = model(torch.ones(1, 4))
    assert torch.equal(out.detach(), captured["layer"][0])
    assert not captured["layer"][0].requires_grad
    assert len(model._forward_hooks) == before
    with pytest.raises(ValueError, match="budget"):
        with activation_capture([("layer", model)], max_elements=1):
            model(torch.ones(1, 4))
    assert len(model._forward_hooks) == before


def test_training_state_exact_cpu_continuation(tmp_path):
    torch = pytest.importorskip("torch")
    import numpy as np
    from lispyn.training_state import save_training_state, resume_training

    random.seed(12)
    np.random.seed(12)
    torch.manual_seed(12)
    model = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.Dropout(0.2))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)

    def update(m, o, s):
        o.zero_grad()
        x = torch.rand(3, 4)
        loss = m(x).square().mean()
        loss.backward()
        o.step()
        s.step()
        return float(loss.detach())

    first = update(model, opt, scheduler)
    path = save_training_state(model, opt, tmp_path / "state.pt", epoch=1,
                               scheduler=scheduler, history=[first])
    expected_python, expected_np = random.random(), float(np.random.random())
    expected_loss = update(model, opt, scheduler)
    expected_weights = {key: value.clone() for key, value in model.state_dict().items()}
    restored = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.Dropout(0.2))
    opt2 = torch.optim.Adam(restored.parameters(), lr=0.01)
    scheduler2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=1, gamma=0.9)
    with pytest.raises(ValueError, match="scheduler"):
        resume_training(restored, opt2, path)
    progress = resume_training(restored, opt2, path, scheduler=scheduler2)
    assert progress == {"epoch": 1, "history": [first]}
    assert random.random() == expected_python
    assert float(np.random.random()) == expected_np
    assert update(restored, opt2, scheduler2) == expected_loss
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in expected_weights.items())
    assert opt2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]


def test_remaining_macro_paths(tmp_path):
    pytest.importorskip("torch")
    source = tmp_path / "more.hy"
    source.write_text(
        '(require lispyn.macros [with-mixed-precision with-hooks save-training-state resume-training defmetric])\n'
        '(import torch)\n'
        '(setv model (torch.nn.Linear 4 2))\n'
        '(setv opt (torch.optim.SGD (.parameters model) :lr 0.1))\n'
        '(setv seen [])\n'
        '(setv value (with-hooks [[model (fn [m i o] (.append seen 1) None)]]\n'
        '  (with-mixed-precision "cpu" torch.bfloat16 (model (torch.ones [2 4])))))\n'
        '(assert (= seen [1]))\n'
        '(assert (= value.dtype torch.bfloat16))\n'
        '(defmetric mean-score [x] (.mean x))\n'
        '(assert (= (float (mean-score (torch.ones 2))) 1.0))\n'
        '(save-training-state model opt "state.pt" :epoch 0)\n'
        '(assert (= (get (resume-training model opt "state.pt") "epoch") 0))\n'
        '(print "remaining-macros-passed")\n', encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "lispyn.cli", "run", str(source)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "remaining-macros-passed" in result.stdout
