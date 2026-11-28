# Gradient Descent Algorithms

An educational comparison of full-batch gradient descent, mini-batch gradient descent, Momentum, AdaGrad and Adam on the scalar objective `f(x) = x^4 - 3x^3 + 2`.

## Run the notebook

```bash
python -m pip install numpy matplotlib jupyter
jupyter notebook
```

Open [p_t_4.ipynb](p_t_4.ipynb) and run the cells in order.

## What the experiment demonstrates

The exact global minimizer is `x = 9/4`. To demonstrate actual mini-batch sampling without changing the original objective, the notebook defines a finite sum of 100 component functions `f_i(x) = f(x) + b_i*x`, where the offsets have mean zero. Each mini-batch samples component indices without replacement using a fixed seed.

Regression checks confirm that using all components recovers the deterministic gradient trajectory, smaller batches change the trajectory, and the same seed reproduces the result. The notebook preserves individual optimization-path plots and adds a shared objective-gap plot.

The comparison uses fixed learning rates and equal update counts for illustration; it is **not** an equal-compute benchmark, a tuned optimizer comparison, or evidence of universal optimizer superiority.
