# Research and deployment

- `repeated` gives each method/rate the same initial seeds and update budget.
- `summarize` reports n, valid count, mean, sample standard deviation and median time.
  Divergence is retained in raw rows and excluded from means.
- `tune` ranks the grid, not a statistically independent test set.
- `paired_comparison` uses matching seeds, a bootstrap 95% interval and a
  paired Wilcoxon test for terminal objective differences (exploratory if the
  same data was used to select hyperparameters).
- `sensitivity` generates learning-rate response curves.
- `export_report` writes CSV, strict JSON and a PDF summary.
- `multiobjective` scalarizes weighted objectives and filters dominance; unsupported
  portions of nonconvex Pareto fronts may be missed.
- `advise` uses local curvature and gradient type; no universal solver guarantee.

```bash
python -m benchmarks.extended --output results/local
python -m applications.scientific energy_dispatch
python -m pip install -e ".[docs]"
mkdocs build --strict
mkdocs serve
docker build -t optimization-lab:1.0.0.1 .
docker run --rm optimization-lab:1.0.0.1 --method adam --backend rust
```

On Colab, use the provided notebook links. On Kaggle, upload any numbered
notebook, enable internet for the setup clone, and select GPU if desired.
Use the device module or Torch example for CUDA. Native wheels are CI artifacts,
not uploaded to any package index.
