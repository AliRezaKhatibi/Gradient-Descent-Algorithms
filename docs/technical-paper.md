# A layered numerical optimization laboratory: architecture and verification

**Alireza Khatibi / XVARNA — technical report, v1.0.0.1**

## Abstract

The project combines readable optimizer references, native gradient-update kernels,
matrix-specific methods, and reproducible evaluation. It separates optimizer
updates from objective evaluation, enabling direct numerical parity and throughput
comparisons while preserving composable user objectives.

## Architecture

The Python vector API validates dtype, shape and finiteness. Explicit NumPy/Rust
selection remains available; benchmark selection warms and times equal work,
rejecting a backend when final parameters differ beyond tolerance. Rust GD uses
runtime CPU ISA dispatch (AVX2, AVX-512F, ARM NEON, scalar), unaligned loads and
scalar tails. Stateful native updates use specialized fused loops and a bounded
Rayon pool. Matrix-aware advanced methods use NumPy operations rather than flattening.
Torch keeps parameters and optimizer state on the selected device.

## Experimental protocol

The extended benchmark includes 22 analytic function families and their rotated,
shifted, and scaled instances (85 entries; one saddle excluded from minimization
benchmark). Finite differences independently validate derivatives at three points.
Identical initial seeds, step budgets and learning rates are shared across
optimizers. SIMD timing uses three repetitions after warmup; reported memory
counts owned state arrays, not process peak RSS. Raw results are committed.

## Verification and limitations

Checkpoint tests compare a resumed sequence with uninterrupted execution exactly.
Native checks compare supported instruction sets and NumPy in both precisions
including non-multiple vector sizes. CPU throughput does not establish training
speed, hardware-specific GPU speedup, or optimizer dominance. The advisor uses
local diagnostics only. Fixed-diagonal Sophia, educational Muon/Shampoo and
weighted-sum Pareto search have the limitations described in the method guide.

## Reproduction

See the [performance guide](performance.md) and [research guide](research.md).
All experiments are independent of PyPI publication.
