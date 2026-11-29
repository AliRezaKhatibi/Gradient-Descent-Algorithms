# Reproducibility checklist

Before starting a benchmark:

- [ ] Freeze the primary metric, threshold and minimum meaningful improvement.
- [ ] Identify representative workloads, model architectures and independent splits.
- [ ] Verify dataset provenance, group IDs and exact/near duplicate policy.
- [ ] Declare tuning/evaluation seed sets and identical search budget per method.
- [ ] Declare update, example and wall-time regimes separately; do not mix rankings.
- [ ] Declare optimization defaults, parameter grouping, scheduling and precision.
- [ ] Declare hardware, software versions, reproducibility flags and timing protocol.
- [ ] Validate the reference implementations on analytic quadratic objectives.
- [ ] Declare planned ablations and the reference method before evaluation.
- [ ] Plan sample size and effect size; report uncertainty and multiplicity correction.
- [ ] Run the smoke test; verify that audit rejects injected leakage/budget corruption.

After execution:

- [ ] Preserve the immutable protocol, dataset, environment, frozen selection and all runs.
- [ ] Retain failure and nonachievement counts; do not drop difficult workloads.
- [ ] Run the structural audit, verify paired seeds/model hashes/batch hashes.
- [ ] Inspect convergence curves by both updates and wall-clock time.
- [ ] Report per-seed values, means, dispersion, confidence intervals and paired effects.
- [ ] Distinguish optimizer-only update cost, total runtime and peak memory.
- [ ] Validate GPU and deterministic settings on the actual target platform.
- [ ] Assess near-duplicate, temporal and group leakage outside exact-content audit.
- [ ] Report limitations, unsuccessful ablations and deviations from the frozen protocol.

Passing checks establishes the recorded controls only. It does not certify an
experimental conclusion or guarantee acceptance by a venue.
