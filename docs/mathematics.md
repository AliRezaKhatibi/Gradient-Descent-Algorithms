# Optimization mathematics

Let g be the objective gradient and η the step size.

| Method | Update / state |
|---|---|
| GD | x ← x − ηg |
| SGD / mini-batch | Replace g by a mean of sampled component gradients |
| Momentum | m ← β₁m + g, then subtract ηm |
| Nesterov | Evaluate gradient at x − ηβ₁m, then apply momentum |
| AdaGrad | Accumulate squared gradients; normalize by their root |
| RMSProp | Exponential rather than cumulative squared gradients |
| AdaDelta | RMS of previous updates divided by RMS of gradients; global step multiplier |
| Adam | Exponential first and second moments with bias correction |
| AdamW | Adam plus multiplicative, decoupled parameter decay |
| Adamax | Infinity-norm exponential accumulator |
| Nadam | Fixed-beta Nesterov-style bias-corrected Adam, not PyTorch's scheduled-momentum variant |
| RAdam | Rectification when effective variance length exceeds four |
| Lion | Sign of interpolated first moment; decoupled weight decay |
| signSGD | Elementwise sign of gradient |
| AMSGrad | Adam with nondecreasing uncorrected second-moment maximum |
| Newton | Solve H d = −g, use Armijo backtracking |
| BFGS / L-BFGS-B | SciPy curvature approximation; optional box bounds for L-BFGS-B |
| Projected GD | Apply projection after a gradient step |
| Proximal GD | Apply proximal map after a smooth objective gradient step |

All moment operations are elementwise. Defaults beta1=0.9, beta2=0.999 and epsilon=1e-8 are shared for simplicity; tune them per algorithm. They do not match every framework default.
Constrained runs record the smooth objective rather than the composite objective, and use a fixed step budget; raw gradient norm is not a stationarity certificate.

## Papers

- [Adam (Kingma & Ba)](https://arxiv.org/abs/1412.6980)
- [Decoupled Weight Decay](https://arxiv.org/abs/1711.05101)
- [RAdam](https://arxiv.org/abs/1908.03265)
- [Lion](https://arxiv.org/abs/2302.06675)
- [AdaDelta](https://arxiv.org/abs/1212.5701)
- [AdaGrad](https://jmlr.org/papers/v12/duchi11a.html)
- [AMSGrad](https://openreview.net/forum?id=ryQu7f-RZ)
- [signSGD](https://arxiv.org/abs/1802.04434)
