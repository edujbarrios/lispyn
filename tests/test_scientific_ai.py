"""Known-answer scientific metrics, graphics and native PyTorch explanations."""
from pathlib import Path
import math
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from lispyn.scientific import binary_curves, calibration_report, bootstrap_ci, paired_comparison, confidence_curve
from lispyn import scientific_plots as plots
from lispyn.compiler import compile_hy
from lispyn.notebooks import build_notebook

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "scientific_ai.hy"


def test_binary_curves_known_answers_and_ties():
    assert binary_curves([0, 1, 0, 1], [.1, .9, .3, .8])["roc_auc"] == 1
    assert binary_curves([0, 1, 0, 1], [.1, .9, .3, .8])["average_precision"] == 1
    tied = binary_curves([0, 1, 0, 1], [.5, .5, .5, .5])
    assert tied["roc_auc"] == .5 and tied["average_precision"] == .5
    reverse = binary_curves([0, 0, 1, 1], [4, 3, 2, 1])
    assert reverse["roc_auc"] == 0
    assert reverse["average_precision"] == pytest.approx((1/3 + 2/4)/2)
    for y, s in [([0, 0], [1, 2]), ([0, 2], [1, 2]), ([0, 1], [float("nan"), 1]), ([0, 1], [1])]:
        with pytest.raises(ValueError):
            binary_curves(y, s)


def test_calibration_exact_and_empty_bins():
    report = calibration_report([0, 1], [0, 1], bins=10)
    assert report["brier"] == report["ece"] == 0
    assert sum(row["count"] for row in report["rows"]) == 2
    assert len(report["rows"]) == 2
    report = calibration_report([0, 1], [.25, .75], bins=2)
    assert report["brier"] == .0625 and report["ece"] == .25
    with pytest.raises(ValueError):
        calibration_report([0, 1], [-.1, 1.1])


def test_bootstrap_seed_constant_and_paired_differences():
    result = bootstrap_ci([1, 2, 3, 4], seed=7)
    assert result == bootstrap_ci([1, 2, 3, 4], seed=7)
    assert result["lower"] <= 2.5 <= result["upper"]
    constant = bootstrap_ci([3, 3, 3])
    assert constant["lower"] == constant["mean"] == constant["upper"] == 3
    comparison = paired_comparison([1, 2, 3], [2, 3, 4])
    assert comparison["lower"] == comparison["mean"] == comparison["upper"] == 1
    curve = confidence_curve([[1, 2], [3, 4], [5, 6]])
    assert curve["mean"] == [3, 4] and len(curve["lower"]) == 2
    for bad in ([1], [1, float("inf")]):
        with pytest.raises(ValueError):
            bootstrap_ci(bad)
    with pytest.raises(ValueError):
        paired_comparison([1, 2], [1])
    with pytest.raises(ValueError):
        bootstrap_ci([1, 2], resamples=1)


def test_all_plot_functions_and_formats(tmp_path):
    original = set(plt.get_fignums())
    y, p = [0, 1, 0, 1], [.1, .9, .4, .8]
    calls = [
        (plots.plot_roc, (y, p), "roc.svg"),
        (plots.plot_pr, (y, p), "pr.pdf"),
        (plots.plot_calibration, (y, p), "calibration.png"),
        (plots.plot_confidence, ([[1, 2], [2, 3]],), "confidence.png"),
        (plots.plot_embeddings, ([[0, 1], [1, 0]],), "embedding.png"),
        (plots.plot_loss_landscape, ([0, 1], [0, 1], [[0, 1], [1, 2]]), "landscape.png"),
        (plots.plot_attention, ([[.5, .5], [.1, .9]],), "attention.png"),
        (plots.plot_activations, (np.ones((2, 3, 4)),), "activation.png"),
        (plots.plot_grad_cam, (np.ones((3, 4)),), "cam.png"),
        (plots.plot_feature_importance, ([[1, -2], [2, 1]],), "importance.png"),
    ]
    for func, args, filename in calls:
        path = tmp_path / filename
        fig = func(*args, save=path)
        assert path.stat().st_size > 100 and fig.axes
        plt.close(fig)
    assert (tmp_path / "pr.pdf").read_bytes().startswith(b"%PDF")
    assert set(plt.get_fignums()) == original
    with pytest.raises(ValueError):
        plots.plot_roc(y, p, save=tmp_path / "bad.txt")
    with pytest.raises(ValueError):
        plots.plot_loss_landscape([0, 1], [0, 1], [[1, 2]])
    assert set(plt.get_fignums()) == original


def test_native_explainability_known_linear_gradient():
    torch = pytest.importorskip("torch")
    from lispyn.explainability import integrated_gradients
    model = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2., -1., 3.], [1., 1., 1.]]))
    model.train()
    model.weight.grad = torch.ones_like(model.weight)
    before = model.weight.grad.clone()
    x = torch.tensor([[2., 4., 1.]])
    result = integrated_gradients(model, x, 0, steps=8)
    assert torch.allclose(result, torch.tensor([[4., -4., 3.]]))
    assert torch.equal(model.weight.grad, before) and model.training
    assert x.grad is None
    with pytest.raises(ValueError):
        integrated_gradients(model, x, 9)
    assert model.training


def test_grad_cam_hooks_modes_and_zero_case():
    torch = pytest.importorskip("torch")
    from lispyn.explainability import grad_cam
    conv = torch.nn.Conv2d(1, 1, 1, bias=False)
    model = torch.nn.Sequential(conv, torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    with torch.no_grad():
        conv.weight.fill_(1)
    model.train()
    conv.eval()
    flags = [m.training for m in model.modules()]
    before = len(conv._forward_hooks)
    x = torch.tensor([[[[1., 2.], [3., 4.]]]])
    heat = grad_cam(model, conv, x, 0)
    assert torch.allclose(heat, x[0, 0] / 4)
    assert conv.weight.grad is None and x.grad is None
    assert [m.training for m in model.modules()] == flags
    assert len(conv._forward_hooks) == before
    assert torch.equal(grad_cam(model, conv, torch.zeros_like(x), 0), torch.zeros(2, 2))
    with pytest.raises(ValueError):
        grad_cam(model, conv, x, 2)
    assert len(conv._forward_hooks) == before
    assert [m.training for m in model.modules()] == flags


def test_example_compiles_and_runs(tmp_path):
    code = compile_hy(EXAMPLE)
    assert "binary_curves" in code and "integrated_gradients" in code
    nb = build_notebook(EXAMPLE)
    assert any("grad_cam" in cell.source for cell in nb.cells if cell.cell_type == "code")
    pytest.importorskip("torch")
    source = tmp_path / EXAMPLE.name
    source.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "lispyn.cli", "run", str(source)],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert "Scientific AI showcase passed" in result.stdout
    for file in ("roc.svg", "pr.pdf", "calibration.png", "confidence.svg", "cam.png"):
        assert (tmp_path / file).stat().st_size > 100
