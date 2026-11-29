# Performance engineering

The Rust extension operates on contiguous NumPy buffers. It dispatches once per
step to a specialized loop compiled with release optimization and thin LTO,
enabling compiler auto-vectorization of stateful methods. GD also uses explicit
runtime-dispatched AVX2, AVX-512F and ARM NEON kernels, with scalar fallback
and tails; explicit ISA selection is available for timing. A bounded Rayon
parallel loop is used for stateful methods on vectors of at least 262,144
elements. Set RAYON_NUM_THREADS before startup to control oversubscription.
GD compact mode avoids allocation of three unused state vectors. Python validates
gradient shape and finiteness and copies noncontiguous or aliased gradients when
necessary. The native kernel holds the GIL; no Python callback runs inside it.

Auto selection is a heuristic; backend="benchmark" measures equal work on the
current machine and caches validated timings by optimizer, dimension and dtype.
Objective evaluation, backpropagation and
plotting do not become faster merely because the parameter update is native.

The throughput benchmark holds gradients fixed, warms up five steps, reports
the median of three runs, and compares equal update counts and dtypes.
state_bytes is four owned arrays, excluding temporary and process memory.
The objective benchmark controls initialization and gradient-call budget but
uses a shared learning rate, not a tuned best-of-each comparison.

The PyTorch adapter keeps model tensors on their device. Choose CUDA for an
appropriate installed PyTorch distribution and GPU; no tensor transfers to
Rust are made. CPU/GPU speedups must be measured separately.

Reference results record the environment and raw timing data; they do not
guarantee the same ratios on other hardware.
