# Advanced optimizer semantics

The new NumPy vector methods use the same stateful interface as the original:

| Method | Direction |
|---|---|
| AdaBelief | Bias-corrected momentum divided by RMS of gradient-minus-momentum residuals |
| Yogi | Second moment updated by signed difference between squared gradient and accumulator |
| Rprop | Elementwise step grows for consistent gradient signs, shrinks and suppresses update on reversal |
| LARS | Momentum of gradient scaled by layer norm (trust coefficient 0.001) |
| LAMB | Adam direction plus weight decay, scaled by parameter/direction norm |
| RAdamW | RAdam with decoupled weight decay |
| AdaMod | Clamp adaptive step by exponentially averaged step |
| Normalized GD | Gradient divided by its global norm |

MatrixOptimizer supports factored Adafactor, a fixed-diagonal clipped Sophia
variant (caller must estimate curvature), Newton-Schulz Muon, and dense Shampoo.
These are explicit educational formulations, not a claim of bitwise equality
with external libraries. Shampoo is expensive in memory and eigendecomposition;
use small matrices. Muon is appropriate for matrices, not flattened vectors.
Adafactor's global learning rate is explicit, without the paper's relative-step schedule.

Numerical solvers wrap SciPy: CG, trust-ncg, trust-exact, Newton-CG, Nelder-Mead,
Powell, SLSQP, COBYLA, TNC, BFGS and L-BFGS-B. The black-box module exposes
PSO, SciPy differential evolution and the maintained cma implementation.
Armijo and Wolfe checks are explicit; the Wolfe routine uses SciPy's stronger
Wolfe search and verifies the requested condition.

References for reproducibility:

- [AdaBelief](https://arxiv.org/abs/2010.07468)
- [Yogi](https://papers.nips.cc/paper/2018/hash/90365351ccc7437a1309dc64e4db32a3-Abstract.html)
- [LAMB](https://arxiv.org/abs/1904.00962)
- [LARS](https://arxiv.org/abs/1708.03888)
- [Adafactor](https://arxiv.org/abs/1804.04235)
- [Sophia](https://arxiv.org/abs/2305.14342)
- [Shampoo](https://proceedings.mlr.press/v80/gupta18a.html)
- [Muon](https://github.com/KellerJordan/Muon)
