![Gradient Descent & Optimization Lab](assets/banner.svg)

# Gradient Descent & Optimization Lab

[![CI](https://github.com/AliRezaKhatibi/Gradient-Descent-Algorithms/actions/workflows/ci.yml/badge.svg)](https://github.com/AliRezaKhatibi/Gradient-Descent-Algorithms/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Rust](https://img.shields.io/badge/Native-Rust-DEA584)
![Version](https://img.shields.io/badge/version-1.0.0-16735b)
[![License](https://img.shields.io/badge/license-MIT-gold)](LICENSE)

An educational and research-oriented numerical optimization laboratory:
readable NumPy implementations, an optional high-performance Rust extension,
device-native PyTorch optimizers, reproducible benchmarks and interactive
visualizations. Developed by Alireza Khatibi / XVARNA.

**[Quick start](#quick-start) · [Algorithms](#algorithms) · [Notebooks](#learning-path) ·
[Applications](#applications) · [Performance](#performance) · [Playground](#interactive-playground)**

## Quick start

Clone and install (Python 3.10+). No GPU or Rust compiler is required for NumPy.

```bash
git clone https://github.com/AliRezaKhatibi/Gradient-Descent-Algorithms.git
cd Gradient-Descent-Algorithms
python -m pip install -e ".[science]"
optimization-lab --function rosenbrock --method adam --lr 0.01 --steps 1000
```

For the native wheel, install a stable Rust toolchain and then:

```bash
python -m pip install ./native
```

```python
import numpy as np
from optimization_lab import minimize, schedule

result = minimize(
    lambda x: np.sum(x**2), lambda x: 2*x, [3., -2.],
    method="adam", lr=0.05,
    lr_schedule=schedule("cosine", 0.05, total=500),
    steps=500, backend="auto", record_path=True,
)
print(result.x, result.losses[-1], result.backend)
```

![Actual optimization trajectories on Rosenbrock](assets/paths.png)

![Animated descent trajectories](assets/trajectory.gif)

## Algorithms

| Family | Implementations | Backend |
|---|---|---|
| Classical | GD, SGD, mini-batch GD | NumPy / Rust |
| Momentum | Momentum, Nesterov | NumPy / Rust |
| Adaptive | AdaGrad, RMSProp, AdaDelta | NumPy / Rust |
| Modern | Adam, AdamW, Adamax, Nadam, RAdam, Lion, signSGD, AMSGrad | NumPy / Rust |
| Second order | Newton, BFGS, L-BFGS-B | NumPy / SciPy |
| Constrained | Projected GD, proximal gradient | NumPy / Rust + Python map |
| Schedules | Constant, step, exponential, cosine, warmup | Python |

$$x_{t+1}=x_t-\eta_t d_t$$

The direction depends on the optimizer's gradient statistics. SGD and mini-batch
GD share the same update rule but use different gradient estimates.
See [mathematics](docs/mathematics.md) for exact conventions and primary references.
Framework defaults may differ. The Torch adapter uses device-native tensors.

## Learning path

| Lesson | Notebook |
|---|---|
| Gradient descent | [01](notebooks/01_gradient_descent.ipynb) |
| Finite-sum batches | [02](notebooks/02_finite_sum.ipynb) |
| Momentum and Nesterov | [03](notebooks/03_momentum.ipynb) |
| Adaptive optimizers | [04](notebooks/04_adaptive.ipynb) |
| Adam family | [05](notebooks/05_adam.ipynb) |
| Schedules | [06](notebooks/06_schedules.ipynb) |
| Nonconvex landscapes | [07](notebooks/07_landscapes.ipynb) |
| Newton and quasi-Newton | [08](notebooks/08_newton.ipynb) |
| Constraints | [09](notebooks/09_constraints.ipynb) |
| Linear regression | [10](notebooks/10_linear_regression.ipynb) |
| Logistic regression | [11](notebooks/11_logistic_regression.ipynb) |
| Manual backpropagation | [12](notebooks/12_neural_network.ipynb) |
| Inverse problems | [13](notebooks/13_inverse_problems.ipynb) |
| Scientific applications | [14](notebooks/14_scientific_apps.ipynb) |
| Rust benchmark | [15](notebooks/15_native_benchmark.ipynb) |

Open locally after installing `.[notebooks]`, or start with
[lesson 01 in Colab](https://colab.research.google.com/github/AliRezaKhatibi/Gradient-Descent-Algorithms/blob/main/notebooks/01_gradient_descent.ipynb).
The Colab setup clones the repository and installs its NumPy reference.
The [original scalar experiment](p_t_4.ipynb) is preserved with a true finite-sum
mini-batch gradient, seeded sampling and regression checks.

## Applications

All demos are small, reproducible and CPU-runnable. They illustrate optimization
rather than claim production predictive quality.

| Task | Command suffix | Objective |
|---|---|---|
| Linear regression | linear | MSE |
| Logistic regression | logistic | Binary cross entropy |
| Neural network | neural | Manual gradient MSE |
| CNN | cnn | Handwritten digits, held-out cross entropy |
| Image denoising | denoise | Fidelity + smoothness |
| Sparse reconstruction | reconstruction | Fidelity + L1 proximal map |
| Matrix factorization | matrix_factorization | Masked reconstruction MSE |
| RBF regression | rbf | Basis expansion MSE |
| Curve fitting | curve | Nonlinear least squares |
| Signal estimation | signal | Least squares |

```bash
python -m applications.tasks linear
python -m applications.tasks denoise
python -m pip install -e ".[torch]"
python -m applications.tasks cnn
```

For a CNN optimizer comparison with identical initialization and batch ordering
(same learning rate, not independently tuned):

```bash
python -m applications.cnn_compare --dataset digits --epochs 3
python -m pip install -e ".[mnist]"
python -m applications.cnn_compare --dataset mnist --epochs 3
```

MNIST downloads only when explicitly selected.

## Performance

Rust/PyO3 specializes each loop, uses contiguous float32/64 buffers, fuses
state operations and uses Rayon for large stateful updates. NumPy remains
supported without compilation. The Torch adapter supports CPU and GPU tensors.

```bash
python -m benchmarks.benchmark --output results/local
```

Ten bounded-below objectives (Sphere, Rosenbrock, Rastrigin, Ackley, Himmelblau,
Beale, Booth, Ellipsoid, Zakharov and Quartic), plus an unbounded saddle, have
analytic gradients checked by finite differences.

Raw [throughput](results/reference/throughput.csv),
[objective results](results/reference/objectives.csv), and
[environment](results/reference/environment.json) are included.
See [benchmark methodology](docs/performance.md) before interpreting results.
Hardware, thread count and optimizer can change observed ratios; the benchmark
does not establish universal superiority or equal computational cost.

Example measured median update times for 262,144 parameters, four Rayon threads:

| Method / precision | NumPy | Rust | Speedup |
|---|---:|---:|---:|
| Adam / float32 | 1.259 ms | 0.241 ms | 5.22× |
| Adam / float64 | 2.988 ms | 0.479 ms | 6.24× |
| GD / float64 | 0.151 ms | 0.108 ms | 1.40× |

These are measured parameter-update times including Python validation, not
end-to-end model training times.

## Interactive playground

```bash
python -m pip install -e ".[playground]"
streamlit run playground/app.py
```

Choose objectives, optimizers, starting coordinates, learning rates and budgets.
Inspect 2D paths, 3D surfaces, objective and gradient norm charts; divergence is reported.

## Repository layout

| Path | Purpose |
|---|---|
| src/optimization_lab/ | Python API and reference |
| native/ | Rust / PyO3 extension |
| notebooks/ | Tutorials |
| examples/, applications/ | Runnable demos |
| benchmarks/, results/ | Reproducible measurements |
| visualizations/, assets/ | Plot scripts and figures |
| playground/ | Streamlit application |
| tests/, .github/workflows/ | Automated quality checks |
| docs/ | Mathematics and API |

## Development and citation

```bash
python -m pip install -e ".[dev]"
python -m pytest --cov=optimization_lab
python scripts/check_notebooks.py
```

See [API](docs/api.md), [contributions](CONTRIBUTING.md), [changelog](CHANGELOG.md)
and [citation metadata](CITATION.cff). Not currently published to PyPI; install
from this repository.
