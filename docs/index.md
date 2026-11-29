# Gradient Descent & Optimization Lab

Version **1.0.0.2** combines a Python API, NumPy/SciPy reference implementations,
runtime SIMD Rust kernels and optional PyTorch CUDA execution.

```bash
git clone https://github.com/AliRezaKhatibi/Gradient-Descent-Algorithms.git
cd Gradient-Descent-Algorithms
python -m pip install -e ".[science]"
python -m pip install ./native
optimization-lab --function sphere --method adam --backend benchmark
```

For native builds install Rust first. The repository supports 34 notebooks,
25 applications and 85 benchmark instances (22 function families).
Explore [the API](api.md), [advanced optimizers](advanced.md), and
[reproducible research](research.md). For paired, frozen-protocol experiments,
read the [experimental protocol](experimental-protocol.md) and
[reproducibility checklist](reproducibility-checklist.md).
