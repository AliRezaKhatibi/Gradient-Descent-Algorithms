# Contributing

Use a feature branch and PR into main. Keep NumPy readable and add native parity
tests for numerical changes. Document differences from published equations.
Use fixed seeds and report hardware and computation budgets for benchmarks.

```bash
python -m pip install -e ".[dev]"
python -m pip install ./native
python -m pytest --cov=optimization_lab --cov-fail-under=90
python scripts/build_notebooks.py
python scripts/check_notebooks.py
```

Do not commit datasets, compiled wheels, credentials or caches. Preserve the
historical notebook. Merge only after required checks pass.
