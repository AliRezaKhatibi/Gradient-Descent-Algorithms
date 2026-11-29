# API

- Optimizer(x, method, lr, beta1, beta2, eps, weight_decay, backend, dtype):
  stateful optimizer for a 1D float32 or float64 vector.
- gradient_point(lr): Nesterov look-ahead point or current vector.
- step(gradient, lr): update in-place and return owned parameter array.
  Copy it to store snapshots. Do not mutate internal state.
- minimize(fun, grad, x0, steps, tol, record_path, lr_schedule, projection,
  proximal, **optimizer_kwargs): returns a Result with final parameters, losses,
  gradient norms, optional path, updates, gradient calls, status and backend.
- minimize_batches(component_gradient, objective, x0, n_samples, batch_size,
  epochs, seed, **optimizer_kwargs): samples without replacement per epoch.
  Callback returns a batch-mean gradient. Losses are recorded per epoch;
  gradient_evaluations counts components, including the final partial batch.
- schedule(kind, lr, total, gamma, interval, warmup, minimum): zero-based callable.
- second_order.newton / quasi_newton: damped Newton and SciPy adapter.
- torch_backend.make_optimizer: device-native Torch optimizer factory.

Instances are stateful, not intended for concurrent mutation. Auto selection
never downloads dependencies.

## 1.0.0.1 additions

- Optimizer(..., compact=True, isa="auto"): stateless GD memory savings and
  explicit runtime ISA selection. Set backend="benchmark" to time available backends.
- MatrixOptimizer(x, method, lr): factored, curvature-aware or matrix preconditioned updates.
- save_checkpoint / load_checkpoint: vector or matrix moment state, pickle-free.
  Caller-managed data sampler, objective and schedule are not persisted.
- numerical.solve, numerical.line_search, numerical.sparse_least_squares:
  numerical adapters and verified line-search conditions.
- global_search.global_minimize / multiobjective / pareto_mask: bounded black-box search.
- advisor.advise / benchmark_backend / hardware: local numerical diagnostics and timings.
- research.tune / repeated / summarize / export_report: repeatable grid evaluation.
- expressions.objective / finite_gradient / finite_hessian: restricted expressions.
- device.minimize_tensor: optional CPU/CUDA tensor-resident optimization.
