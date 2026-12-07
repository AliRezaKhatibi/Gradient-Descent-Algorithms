# Experimental protocol

This is the reproducible experiment subsystem of Optimization Lab. It provides
protocol-defined comparisons, not an assertion of scientific approval or
algorithm superiority. The public smoke test establishes execution and audit
correctness, not research-grade accuracy or runtime evidence.

## Workflow

```bash
python -m pip install -e ".[research]"
optimization-experiment run protocols/cpu_smoke.json --output results/local/smoke --phase tuning
optimization-experiment audit results/local/smoke --tuning-only
optimization-experiment run protocols/cpu_smoke.json --output results/local/smoke --phase final
optimization-experiment audit results/local/smoke
optimization-experiment report results/local/smoke --output results/local/smoke-report
```

Review the protocol before starting; freeze the target, primary metric, budgets,
seeds, model, split, candidate grids, software, hardware, precision, and analysis.
Changing any of these requires a new archive. A run is never silently overwritten.

The `results/local/smoke` path above is an example for one experiment. Use a new output directory for an independent repetition (for example `results/local/smoke-repeat-02`), and use that same directory for both its tuning and final phases. Keep the report output separate from the run archive. Do not delete incomplete-attempt receipts just to make a previously accessed holdout appear unused.

## Fairness controls

| Control | Implementation |
|---|---|
| Hyperparameter search | Equal number of candidate configurations per label, same tuning seeds and budget |
| Selection | Mean best validation metric across all tuning seeds; incomplete/diverged trial invalid |
| Holdout | Training, validation and test disjoint by sample, supplied group and exact content hash |
| Pairing | Same model initialization hash and independently seeded full-batch stream per phase/seed |
| Run order | Deterministic randomized candidate order within each seed block; immutable plans and actual start timestamps |
| Compute | Prespecified updates, examples or wall time; record actual updates, examples and time |
| Schedule | Common constant/cosine rule; explicit optimizer-specific starting rates |
| Evaluation | Initial and scheduled validation, final validation, test once from selected checkpoint |
| Environment | Dataset and source hashes, package versions, git state, device, precision, threads |
| Failure | Retain invalid/failed runs; no imputed successful latency |
| Resources | Sampled CPU RSS, optimizer tensor-state bytes, CUDA allocated/reserved maxima |

**Data:** Training-only normalization fits statistics before evaluation. Supply
actual group IDs for grouped data; absent IDs mean independent records, not an
inferred patient or subject identity. Exact duplicates are joined before splitting;
official test partitions remain fixed and matching training records are excluded.
The manifest includes full index/group/content lists, class counts and excluded
counts. This does not detect near-duplicates, temporal leakage or incorrectly
supplied metadata. Audit those separately for domain-specific datasets.

**Timing:** Synchronized wall clock begins after initialization, includes data
transfer, validation and validation checkpoint copies during final runs, ends
before final test. In time-budget mode a step/validation may cross the deadline;
only observations within the deadline count for target and checkpoint selection.
GPU timing and optimizer-only timing are distinct: per-step synchronization for
profiling adds overhead, so benchmark profiled and unprofiled modes separately.
No CPU fallback on requested CUDA. Determinism is best effort within a fixed
software/hardware environment; unsupported deterministic CUDA operations fail
explicitly. Run benchmarks on isolated hardware, repeat independent seeds, record
power/thermal configuration externally where applicable.

**Checkpoints:** The best validation state is kept on CPU for final test.
Final inference weights are persisted as pickle-free NPZ by default and their
file and tensor hashes are checked during audit. Disable persistence explicitly
in the protocol only if storage constraints require it.
The archive resumes completed runs; an incomplete final-attempt receipt blocks
silent retry of potentially accessed held-out data. This is not a step-level
training resume mechanism. Preserve failed archives.

## Workloads and presets

| Template | Model / data |
|---|---|
| cpu_smoke | Synthetic MLP, inexpensive CI check |
| digits_mlp / digits_cnn | scikit-learn handwritten digits |
| wine_mlp | scikit-learn tabular classification |
| synthetic_regression | Synthetic scalar regression |
| sequence_transformer | Synthetic sequence classification |
| mnist / fashion_mnist | Official-test CNN image classification |
| cifar10 / cifar100 | ResNet18, 32×32 inputs, official test |
| digits_muon | Official Torch Muon + AdamW auxiliary parameters vs AdamW |
| digits_time_budget / digits_examples_budget | Alternative budget regimes |
| numeric | Numerical objective runs with disjoint tuning/evaluation starts |

Research templates use 3 tuning seeds, 10 evaluation seeds and 6 candidate
configurations per baseline. Targets and grids are example presets, not validated
thresholds. Do not interpret small synthetic tasks as generalization evidence.
Use real workloads and independent held-out evaluation for substantive conclusions.

For vision datasets, explicitly install `.[vision]` and use `--download` only
when data acquisition is intended. CUDA templates require a working GPU and
compatible Torch/CUDA installation. Actual GPU execution is not covered by
the CPU-only hosted CI.

## Statistics and reporting

Reports include all per-seed validation and interval training-loss trajectories,
terminal held-out metrics (classification accuracy, macro F1, balanced accuracy,
macro precision/recall; regression MSE, MAE and RMSE), counts,
mean/sample SD, time/updates/examples to the first observed target, failure
counts, optimizer-state memory, and diagnostics PDF/PNG. Target crossing is
interval-censored by the evaluation schedule; no interpolation. Missing-target
runs are retained in the denominator, and successful-only medians are descriptive.
For a declared wall budget an explicit horizon-penalty utility score is also
reported; it is not an estimate of actual completion time.

Paired terminal effects are method minus reference on matched valid seeds.
The bootstrap 95% interval and sign-flip permutation p-value are reported only
with at least five complete pairs. The sign-flip test assumes exchangeability
under the null; assess that assumption. Holm adjusts p-values across method
comparisons for the primary metric. Intervals are unadjusted. Avoid post-hoc
metric selection, repeated test evaluation, and significance claims from
incomplete pairs or smoke data.

For a descriptive cross-workload profile:

```bash
optimization-experiment profile results/local/run-a results/local/run-b --output results/local/profile.json
optimization-experiment numeric protocols/numeric.json --output results/local/numeric
```

The profile requires matching method labels and hardware/software/timing mode.
Failures have infinite relative time; all-failed instances remain in the
denominator. It is not an official external leaderboard result.

## Extension contract

Register a source-file-backed optimizer factory with
`register_optimizer(name, factory)`, where factory accepts
`(model, lr, kwargs)` and exposes Torch-style `param_groups`,
`zero_grad(set_to_none=True)`, `step()`, and `state_dict()`.
Custom factories are loaded explicitly by trusted local Python scripts, not a
dynamic execution facility in JSON. Use distinct labels for ablation arms with
equal candidate counts. Register a workload with
`register_workload(name, factory)`, whose factory returns a Workload with
SplitData and a source-backed model factory. Custom code must be versioned;
source hashes are recorded but cannot establish all transitive dependencies.

The supplied Muon adapter uses official Torch Muon when available, applies it
to eligible non-embedding matrices and uses AdamW on other parameters.
The AdaBelief/Yogi adapters follow the fixed-beta reference conventions; the
test suite checks numerical parity. Compare explicit settings rather than
assuming all framework defaults are identical.

## Methodological references

- [MLCommons AlgoPerf](https://mlcommons.org/benchmarks/algorithms/): wall-clock
  time-to-target and separate tuning regimes.
- [Schmidt et al., ICML 2021](https://proceedings.mlr.press/v139/schmidt21a.html):
  standardized comparisons and task-dependent optimizer performance.
- [Dolan & Moré, performance profiles](https://arxiv.org/abs/cs/0102001):
  relative runtime profiling across problem instances.
