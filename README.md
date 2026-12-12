# Lispyn — Lisp-powered AI notebooks

**For humans and AI agents. Write AI experiments as Hy macros. Run them directly, compile them to readable Python, or execute them as Jupyter notebooks.** Lispyn helps you define native PyTorch models, train and evaluate them, create Matplotlib figures, validate datasets and publish reproducible results. **No new tensor framework or opaque training runtime.**

[![PyPI version](https://img.shields.io/pypi/v/lispyn?label=PyPI%20version)](https://pypi.org/project/lispyn/) [![CI on main](https://github.com/edujbarrios/lispyn/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/edujbarrios/lispyn/actions/workflows/tests.yml?query=branch%3Amain) [![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

## Why use Lispyn for AI notebooks?

Real Hy syntax from the [runnable CPU showcase](examples/showcase.hy).

### 1. Declare a dependency cell in your notebook

```hy
(require lispyn.macros [pip-install])
(pip-install "matplotlib>=3.8")
```

`pip-install` produces an isolated Jupyter dependency cell. **Nothing is executed during `lispyn build`**; the packages are checked/installed only when you run the Hy script or execute the notebook. Matplotlib is already in the default Lispyn package. Install the appropriate PyTorch CPU/GPU build **separately**—don't assume `pip-install "torch"` selects the right accelerator.

### 2. Create a real PyTorch model, optimizer and training loop

```hy
(require lispyn.macros [defmodel defoptimizer deftrain-step collect-epochs])
(import torch)
(torch.manual_seed 42)

(defmodel make-mlp [features hidden]
  (torch.nn.Linear features hidden)
  (torch.nn.ReLU)
  (torch.nn.Linear hidden 1))
(setv model (make-mlp 2 8))
(defoptimizer make-adam [model rate] torch.optim.Adam :weight-decay 0.01)
(setv optimizer (make-adam model 0.05))
(setv criterion (torch.nn.MSELoss))
(setv samples (torch.tensor [[0.0 0.0] [0.0 1.0] [1.0 0.0] [1.0 1.0]]))
(setv targets (torch.tensor [[0.0] [1.0] [1.0] [2.0]]))
(deftrain-step train-one model optimizer criterion)
(setv losses (collect-epochs epoch 4
  (train-one samples targets)))
```

`defmodel` creates a new `torch.nn.Sequential` model each call; `defoptimizer` creates a standard `torch.optim.Adam`. Compose them with `deftrain-step`, `collect-epochs`, `with-training` and `with-eval`. For custom architectures, use ordinary `torch.nn.Module`.

### 3. Make an original plot with a reusable macro

```hy
(require lispyn.macros [defplot with-figure])
(import matplotlib.pyplot :as plt)

(defplot loss-chart [losses] [fig ax]
  (.plot ax (range (len losses)) losses :label "Training loss" :marker "o")
  (.set_title ax "Training progress")
  (.set_xlabel ax "Epoch")
  (.set_ylabel ax "MSE")
  (.legend ax))
(setv figure (loss-chart losses))
(.savefig figure "showcase-loss.png")
(plt.close figure)
```

`defplot` generates a reusable Python function that returns a Matplotlib figure. `with-figure` builds a one-off chart with access to the actual `fig` and `ax` objects. For recorded training metrics, `curve` and `defcurve` provide prepared themes, comparison plots and PNG/SVG exports.

![Verified PyTorch training and validation curves produced from a Lispyn notebook](example_generated_notebooks/assets/quickstart_training_curves.png)

*Real output from the [executed PyTorch quickstart](example_generated_notebooks/quickstart_executed.ipynb), not a mockup.*

**Try the complete example:** `lispyn run examples/showcase.hy`, or use `build` and `execute` to create a shareable notebook. The four-sample synthetic experiment demonstrates mechanics, not predictive performance.

## What else can Lispyn do?

| Your goal | Hy macros and examples |
| --- | --- |
| **Notebook composition** | `md`, `pip-install`, `experiment-params` — [notebook cells](examples/markdown_cells.hy) |
| **PyTorch control** | `with-seed`, `with-autocast`, `clip-gradients`, `save-model`, `load-model` — [CPU controls](examples/pytorch_controls.hy) |
| **Data quality and safe evaluation** | `assert-shape`, `assert-finite`, `assert-disjoint`, `assert-probabilities` — [evaluation guards](examples/evaluation_guards.hy) |
| **Validation and research** | `train-val-test`, `cross-validate`, `train-until`, `class-weights` — [real quickstart](examples/quickstart.hy) |
| **Plots and reports** | `curve`, `defcurve`, `confusion-matrix`, `report-run`, `metric-table` — [curve designs](examples/curve_designs.hy) |
| **Inspect and extend the language** | `deftrain-step`, `defeval-step`, `defpredict-step`, `collect-batches`, `defmodel`, `defplot` — [macro authoring](MACRO_AUTHORING.md) |

All **124 supported macros** have [Hy examples in the reference](supported_macros/README.md). The [executed quickstart notebook](example_generated_notebooks/quickstart_executed.ipynb) shows real PyTorch results.


## For humans and AI agents

**Human researchers and developers** author and debug native Python/PyTorch through Hy. **AI coding agents** use the same documented macros, notebooks and tests.

Start with [macro composition](examples/macro_composition.hy) and [agent guidance](AGENTS.md). Use `hy2py`, `lispyn build` and `pytest` to inspect and test. Forms include `defeval-step`, `defpredict-step`, `collect-batches`, `with-torch-seed` and `with-clean-gradients`.

Treat generated AI code as **untrusted until reviewed**: Hy macro expansion
can execute Python at compile time. Never run unknown sources or install
dependencies without reviewing them.

## Install

```bash
pip install lispyn
```

Python 3.10+ is required. The base install includes Hy, notebook compilation/execution, NumPy via Matplotlib, and Matplotlib itself; pandas is optional (`pip install "lispyn[data]"`). **PyTorch is installed separately** using [PyTorch's official platform-specific instructions](https://pytorch.org/get-started/locally/).

For the checked-in examples, clone the repository:

```bash
git clone https://github.com/edujbarrios/lispyn.git
cd lispyn
# Optional, larger research environment:
pip install -r requirements.txt
```

## One Hy source → three workflows

To reproduce the full native PyTorch walkthrough, run `lispyn execute examples/quickstart.hy` after installing torch.

The tiny [hello example](examples/hello.hy) requires no PyTorch:

```bash
lispyn run examples/hello.hy
lispyn build examples/hello.hy -o hello.ipynb
lispyn execute examples/hello.hy -o hello-executed.ipynb
```

- **`run`:** run Hy directly, without creating a notebook.
- **`build`:** compile unexecuted, inspectable Python and Markdown cells; **Nothing is executed** at runtime.
- **`execute`:** run Jupyter and save the executed cells and real outputs.

Each notebook code cell compiles independently; repeat `require` in any new cell using macros.

Explore expansion with `hy2py examples/showcase.hy`. Use `lispyn new study.hy` to scaffold a notebook or `lispyn gallery` for a set of compiled examples.

## Declarative networks and reproducible research

```hy
(require lispyn.macros [defnetwork])
(defnetwork classifier [3 32 32]
  (conv2d 16 :padding 1)
  (relu)
  (global-average-pool)
  (linear 10))
(setv model (classifier))
```

Native PyTorch, validated dimensions and Graphviz DOT. [Network example](examples/declarative_network.hy).

```bash
lispyn execute examples/hello.hy -o hello-executed.ipynb
lispyn capsule examples/hello.hy hello-executed.ipynb -o study.zip --reproducible
lispyn verify-capsule study.zip
lispyn reproduce study.zip -o restored
```

Optional lockfile, dataset hashes, commit ID and checkpoint; RO-Crate metadata. Restoration never executes code. [Details](REPRODUCIBILITY.md).

Pre-1.0 API. [Developer tools](DEVELOPER_TOOLS.md) · [Scientific AI](SCIENTIFIC_AI.md).

**Security and limits:** Hy macros execute Python at compile time. Compile only trusted `.hy` sources, including during `build`; it is not sandboxed. Notebook `pip-install` runs only when executed, and package installation requires trusted dependencies. No macro guarantees determinism, absence of leakage, or improved model accuracy.

[**Macro catalog**](supported_macros/README.md) · [**Macro-authoring guide**](MACRO_AUTHORING.md) · [**Notebook gallery**](example_generated_notebooks/README.md) · [**Changelog**](CHANGELOG.md) · [**Citation**](CITATION.cff)

*Created by Eduardo J. Barrios · Apache-2.0 licensed.*
