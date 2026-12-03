# Native neural experiments in Lispyn

Version 0.44 adds composable Hy macros on top of PyTorch, not a new training runtime.

```hy
(require lispyn.macros [defmlp defexperiment])
(import torch)
(defmlp classifier :input 4 :hidden [8 4] :output 2 :activation torch.nn.GELU)
(defexperiment study [seed] [device "cpu"] seed
  (setv model (.to (classifier) device))
  (model (torch.ones [2 4] :device device)))
(print (study 42))
```

- Factories create independent native modules when supplied fresh constructors. CNN and Transformer presets are deliberately small; use ordinary PyTorch for specialized models. Positional information, masks and task heads are not implicit.
- Experiment functions seed global RNGs and return the final body expression. Sequential pipelines return intermediate results (not snapshots) and do not cache or parallelize.
- Mixed precision wraps forward computation only; use explicit GradScaler and optimizer operations outside autocast. Hooks are scoped, and activation capture has hard call/element limits.
- Versioned training-state checkpoints restore compatible model/optimizer/scheduler/scaler state, Python/NumPy global and torch CPU RNG, plus optional CUDA RNG. Use trusted checkpoints at completed epoch boundaries. The caller reconstructs compatible objects, passes matching scheduler/scaler options, and restarts the data loop at the returned completed epoch. Sampler, data-loader worker, arbitrary generator, in-flight gradient, early stopping and external state are not captured. Do not promise bitwise reproducibility across environments. Existing checkpoints are unchanged.
- Prefer state_dict serialization, not whole-model pickle. Review source before compilation or execution.

See [the macro catalog](supported_macros/README.md) and [the runnable CPU example](examples/neural_composition.hy).
