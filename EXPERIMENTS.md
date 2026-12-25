# Experiment tools in Lispyn 0.49

Install with `python -m pip install -U lispyn`. Install PyTorch separately for
network inspection and checkpoint recovery. Only build, watch or execute
trusted Hy. Macro expansion runs Python even during compilation.

## Inspect before training

```bash
lispyn lint study.hy --json
lispyn doctor --hardware --json
lispyn inspect-network study.hy --json
lispyn watch study.hy --interval 1
```

Lint checks syntax and emits advisory warnings for missing seeds (LP101),
identical expressions in a split check (LP102), evaluation mode (LP103),
gradient resets (LP104), unused parameters (LP106) and checkpoint saves
(LP107). It cannot prove a dataset is leakage-free. Warnings use file-wide
heuristics and do not set a failure status. Network inspection reads top-level
literal defnetwork forms and constructs PyTorch meta modules. LP105 identifies
invalid layers or shapes. Byte counts cover parameters only. Hardware inspection
imports optional PyTorch only when requested. Unavailable probes may be null.

Watch checks source contents, including on startup. Add `--execute` to run a
fresh notebook on each change. Stop with Ctrl+C. Changes to imported files
alone do not trigger rebuilds. Build and execute require .ipynb destinations.
The source and parameter file are always protected. Builds can refresh a
notebook attributed to the same source filename. Use a distinct output when
working with different studies of the same name. To replace an unrelated file
use `--force`. Otherwise a successful execution saves a separate copy.

## Run bounded grids

For a study declaring an `epochs` experiment parameter, put
`{"epochs":[2,4]}` in grid.json and run:

```bash
lispyn sweep study.hy --grid grid.json -o variants --execute --jobs 2
lispyn sweep study.hy --grid grid.json -o variants --resume --jobs 2
```

Each variant runs in its own kernel. The source directory, files and devices
are shared. Use distinct checkpoint paths per variant and choose concurrency
for available RAM and GPU memory. The default is one kernel, maximum 16.
Resumption rebuilds trusted inputs, verifies the grid and skips completed
variants with the matching input digest. Start a new directory after changing
dependencies or datasets. A failed variant is retried from its beginning.
Applying overrides clears outputs and execution counters for the whole notebook.

## Resume at an epoch boundary

Use the following pattern after building the model, optimizer and train-one-epoch
function. Save the number of completed epochs. Pass matching scheduler, scaler
and sampler objects on both calls when used. Samplers must supply state_dict
and load_state_dict compatible with PyTorch weights-only loading.

```hy
(require lispyn.macros [with-auto-resume save-training-state])
(with-auto-resume [state model optimizer "training.pt"]
  (setv history (or (get state "history") []))
  (for [epoch (range (get state "epoch") 10)]
    (.append history (float (train-one-epoch)))
    (save-training-state model optimizer "training.pt"
      :epoch (+ epoch 1) :history history)))
```

Run `lispyn execute study.hy` first, then `lispyn execute study.hy --resume`
for a trusted checkpoint. The flag sets LISPYN_RESUME=1 in the new kernel.
Scripts must opt in as shown. Setup code runs again. Missing checkpoints raise
an error. A normal run starts at zero and can replace a checkpoint. Pass
`:include-cuda-rng True` when saving if the original CUDA devices will be
available on restore. Worker-local state and external effects are not restored.

## Track and compare

```hy
(import lispyn.tracking [experiment])
(with [log (experiment "baseline" :seed 42)]
  (log "loss" 0.32 1)
  (log "loss" 0.18 2))
```

```bash
lispyn runs --database lispyn.sqlite
lispyn dashboard -o dashboard.html
lispyn compare baseline.ipynb improved.ipynb --html --output diff.html
lispyn compare runs/a runs/b --metric loss --baseline a --html --output loss.html
```

Tracking is opt-in. The dashboard is a standalone snapshot. Saved run directories
use history.json and optional manifest.json. Notebook comparison displays
parameter declarations, metadata, generated code differences from the first
file and text outputs. It does not infer a metric from arbitrary printed text.
Review saved settings and outputs before sharing.

## Export and agents

```bash
lispyn export study.ipynb --html
lispyn export study.ipynb --pdf
lispyn export study.ipynb --latex
lispyn export study.ipynb --quarto
lispyn export study.ipynb --colab
python -m pip install 'lispyn[agents]'
lispyn mcp
```

HTML includes escaped text and raster figures. PDF and LaTeX are text reports.
Quarto exports a static Markdown document with embedded raster figures. Review
trusted content before rendering. Colab produces a Python notebook with metadata
for upload and leaves dependencies to the user. Exports never execute cells.
The optional stdio MCP server exposes macro_schema and lint_text for inline
Hy. It has no execution or filesystem browsing tools.

See [the offline research example](examples/research_tools.hy) and
[macro reference](supported_macros/README.md) for retrieval, prompts,
optimization, feature analysis and walk-forward evaluation.
