# Lispyn — Lisp-powered AI notebooks

**Write AI experiments in Lisp. Run them in Python. Share them as Jupyter notebooks.**

Lispyn is a library of composable [Hy](https://hylang.org/) macros for AI research, for humans and AI agents. It reduces repetitive experiment code while keeping PyTorch, NumPy, pandas and Matplotlib native. No new tensor framework or hidden training engine.

[![PyPI version](https://img.shields.io/pypi/v/lispyn)](https://pypi.org/project/lispyn/) [![Tests](https://github.com/edujbarrios/lispyn/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/edujbarrios/lispyn/actions/workflows/tests.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

## Install

```bash
pip install lispyn
```

Python 3.10+. Includes Hy, Jupyter execution and Matplotlib. PyTorch is installed separately using the [official instructions](https://pytorch.org/get-started/locally/).

## Quick start

Save as `study.hy` (requires PyTorch):

```hy
(require lispyn.macros [defnetwork deftrain-step collect-epochs])
(import torch)
(torch.manual_seed 42)

(defnetwork regressor [2]
  (linear 8)
  (relu)
  (linear 1))

(setv model (regressor))
(setv optimizer (torch.optim.Adam (.parameters model) :lr 0.05))
(setv criterion (torch.nn.MSELoss))
(setv x (torch.tensor [[0.0 0.0] [0.0 1.0] [1.0 0.0] [1.0 1.0]]))
(setv y (torch.tensor [[0.0] [1.0] [1.0] [2.0]]))

(deftrain-step train-one model optimizer criterion)
(setv losses (collect-epochs epoch 20 (train-one x y)))
(print losses)
```

One source, three workflows:

```bash
lispyn run study.hy
lispyn build study.hy -o study.ipynb
lispyn execute study.hy -o study-executed.ipynb
```

- `run`: execute Hy directly.
- `build`: generate readable Python and Markdown cells without running them.
- `execute`: run the notebook and save the executed cells and outputs.

This uses a native PyTorch model and optimizer on synthetic data, not a performance benchmark.

## What you can do

For humans and AI agents: compose `defpredict-step`, `collect-batches`, `with-torch-seed` and `with-clean-gradients` for explicit prediction, iteration and state management.

| Task | Examples |
| --- | --- |
| Define neural networks | `defnetwork`, `defmodel`, `deftransformer` |
| Train and evaluate | `deftrain-step`, `defeval-step`, `cross-validate` |
| Validate data | `assert-disjoint`, `assert-finite`, `assert-probabilities` |
| Analyze and visualize | `curve`, `defplot`, `bootstrap-ci`, `grad-cam` |
| Reproduce research | `capsule`, `verify-capsule`, `reproduce` (CLI) |

[142 supported macros](supported_macros/README.md) with Hy examples. Write your own macros using the [macro-authoring guide](MACRO_AUTHORING.md).

## Share reproducible experiments

```bash
lispyn capsule study.hy study-executed.ipynb -o study.zip --reproducible
lispyn verify-capsule study.zip
lispyn reproduce study.zip -o restored
```

Optionally include a lockfile, dataset hashes, commit ID and checkpoint. Verify external datasets using `verify-capsule --dataset ID=PATH`. [Reproducibility guide](REPRODUCIBILITY.md).

## Explore

[Experiment tools, reports and checkpoint recovery](EXPERIMENTS.md)

- [Training and evaluation](examples/quickstart.hy) · [CPU showcase](examples/showcase.hy) · [Neural networks](examples/declarative_network.hy)
- [Executed notebook and real results](example_generated_notebooks/quickstart_executed.ipynb) · [Notebook gallery](example_generated_notebooks/README.md)
- [Scientific AI](SCIENTIFIC_AI.md) · [Developer tools](DEVELOPER_TOOLS.md) · [AI coding agents](AGENTS.md) · [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)

To run the repository examples locally:

```bash
git clone https://github.com/edujbarrios/lispyn.git
cd lispyn
lispyn execute examples/hello.hy
# Full PyTorch experiment (requires torch):
lispyn execute examples/quickstart.hy
# Optional full research environment:
pip install -r requirements.txt
```

**Limits:** Pre-1.0 API. Each notebook cell compiles independently; repeat macro `require` in each cell that uses them. Macro expansion can execute arbitrary Python during compilation: only build trusted Hy. Capsule restoration does not execute code or install dependencies. Reproducibility and model quality are not guaranteed.

*Created by Eduardo J. Barrios · Apache-2.0.*
