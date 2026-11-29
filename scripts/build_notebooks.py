"""Generate concise, self-contained tutorials with executable assertions."""
from pathlib import Path
import nbformat as nb

LESSONS = [
("01_gradient_descent","Gradient descent from first principles",
 "For a differentiable objective, update x ← x − η∇f(x). On a quadratic, 0 < η < 1 for f(x)=x².",
 "from optimization_lab import minimize\nf=lambda x: (x*x).sum()\ng=lambda x: 2*x\nr=minimize(f,g,[3.,-2.],method='gd',lr=.1,steps=100,record_path=True)\nassert r.losses[-1]<1e-10\nprint(r.x)"),
("02_finite_sum","Batch, stochastic and mini-batch descent",
 "A genuine mini-batch gradient averages gradients of sampled components. Compare equal epochs; update counts differ.",
 "import numpy as np\nfrom optimization_lab import minimize_batches\ny=np.arange(32.)\nf=lambda x: np.mean((x[0]-y)**2)\ng=lambda x,i: np.array([2*np.mean(x[0]-y[i])])\nfor b in [1,8,32]:\n r=minimize_batches(g,f,[0.],len(y),batch_size=b,epochs=10,lr=.03)\n print(b,r.steps,r.gradient_evaluations,r.losses[-1])\n assert r.gradient_evaluations==320"),
("03_momentum","Momentum and Nesterov",
 "Momentum accumulates velocity; Nesterov evaluates at a look-ahead point. Compare paths rather than claiming universal superiority.",
 "from examples.compare import compare\nfor m,r in compare(methods=('gd','momentum','nesterov')).items():\n print(m,r.losses[-1])\n assert len(r.path)==r.steps+1"),
("04_adaptive","AdaGrad, RMSProp and AdaDelta",
 "Adaptive methods maintain squared-gradient histories. AdaGrad sums them; RMSProp and AdaDelta use exponential averages.",
 "from examples.compare import compare\nfor m,r in compare(methods=('adagrad','rmsprop','adadelta'),lr=.05).items():\n print(m,r.losses[-1])"),
("05_adam","Adam family and decoupled weight decay",
 "Adam normalizes bias-corrected first moments by second moments; AdamW decouples weight decay from the gradient.",
 "from optimization_lab import Optimizer\nimport numpy as np\nfor m in ('adam','adamw','adamax','nadam','radam','lion','amsgrad','signsgd'):\n o=Optimizer([1.,2.],m,weight_decay=.1)\n for i in range(30): o.step(2*o.gradient_point())\n print(m,o.x)\n assert np.isfinite(o.x).all()"),
("06_schedules","Learning-rate schedules",
 "A schedule maps an update index to a learning rate. Visualize decay, cosine annealing and linear warmup.",
 "from optimization_lab import schedule\nimport matplotlib.pyplot as plt\nfor k in ('constant','step','exponential','cosine','warmup'):\n s=schedule(k,.1,total=100)\n plt.plot([s(i) for i in range(100)],label=k)\nplt.legend(); plt.show()"),
("07_landscapes","Nonconvex landscapes and saddle points",
 "A small gradient need not indicate a global minimum. Rosenbrock has a curved valley; Rastrigin has many local minima.",
 "from optimization_lab.functions import FUNCTIONS\nfrom optimization_lab import minimize\nfor name in ('rosenbrock','rastrigin','ackley','saddle'):\n f=FUNCTIONS[name]\n r=minimize(f.fun,f.grad,[.1,.2],steps=100,lr=.002)\n print(name,r.status,r.losses[-1])"),
("08_newton","Newton and quasi-Newton",
 "Newton solves a Hessian system rather than inverting the matrix. BFGS and L-BFGS approximate curvature.",
 "import numpy as np\nfrom optimization_lab.second_order import newton,quasi_newton\nf=lambda x:x@x; g=lambda x:2*x\nx,l=newton(f,g,lambda x:2*np.eye(len(x)),[2,3])\nassert l[-1]==0\nfor m in ('bfgs','lbfgs'):\n r=quasi_newton(f,g,[2,3],method=m); print(m,r.fun); assert r.success"),
("09_constraints","Projection and proximal methods",
 "Projection enforces a feasible box; a soft-thresholding proximal map handles an L1 regularizer.",
 "import numpy as np\nfrom optimization_lab import minimize\nf=lambda x:np.sum((x-3)**2); g=lambda x:2*(x-3)\na=minimize(f,g,[0.],method='gd',lr=.1,projection=lambda x:np.clip(x,-1,1))\nb=minimize(f,g,[0.],method='gd',lr=.1,proximal=lambda x,lr:np.sign(x)*np.maximum(abs(x)-lr,0))\nassert np.allclose(a.x,1) and np.allclose(b.x,2.5)\nprint(a.x,b.x)"),
("10_linear_regression","Regression with mini-batches",
 "Minimize mean squared error using finite-sum gradients. Seeded synthetic data make this reproducible.",
 "from applications.tasks import linear\nl=linear()\nassert l[-1]<l[0]\nprint(l[[0,-1]])"),
("11_logistic_regression","Stable logistic regression",
 "Use logaddexp for the binary cross-entropy objective to avoid log(0).",
 "from applications.tasks import logistic\nl=logistic()\nassert l[-1]<l[0]\nprint(l[[0,-1]])"),
("12_neural_network","Backpropagation from scratch",
 "A one-hidden-layer tanh network exposes manual gradients for every parameter. Inspect applications/tasks.py for the derivation in code.",
 "from applications.tasks import neural\nimport matplotlib.pyplot as plt\nl=neural(); assert l[-1]<l[0]\nplt.semilogy(l); plt.title('Training MSE'); plt.show()"),
("13_inverse_problems","Image denoising and sparse reconstruction",
 "Quadratic smoothness regularizes noisy images; proximal gradient combines data fidelity with sparse priors.",
 "from applications.tasks import denoise,reconstruction\nfor f in (denoise,reconstruction):\n l=f(); assert l[-1]<l[0]; print(f.__name__,l[[0,-1]])"),
("14_scientific_apps","RBF, matrix factorization and signal processing",
 "Gradient methods solve parameter estimation problems beyond neural networks.",
 "from applications.tasks import rbf,matrix_factorization,signal,curve\nfor f in (rbf,matrix_factorization,signal,curve):\n l=f(); assert l[-1]<l[0]; print(f.__name__,l[[0,-1]])"),
("15_native_benchmark","Benchmark Rust against NumPy",
 "Benchmark identical updates and dtype, warm up each backend, and report median runtime; avoid comparing different algorithms or stopping criteria.",
 "from time import perf_counter\nimport numpy as np\nfrom optimization_lab import Optimizer,native_available\nx=np.linspace(-1,1,4096)\nfor b in ['numpy']+['rust']*native_available():\n o=Optimizer(x,backend=b)\n for _ in range(5): o.step(x)\n t=perf_counter()\n for _ in range(50): o.step(x)\n print(b,(perf_counter()-t)/50)"),
]


def main():
    target=Path(__file__).resolve().parents[1]/"notebooks"
    target.mkdir(exist_ok=True)
    for filename,title,description,code in LESSONS:
        setup = """# Local: install the project and start Jupyter at the repository root.
# Colab: clone the public project and install reference dependencies.
import os, sys
if 'google.colab' in sys.modules:
    import subprocess
    root = '/content/Gradient-Descent-Algorithms'
    if not os.path.isdir(root):
        subprocess.run(['git','clone','https://github.com/AliRezaKhatibi/Gradient-Descent-Algorithms.git',root],check=True)
    os.chdir(root)
    subprocess.run([sys.executable,'-m','pip','install','-q','-e','.[science]'],check=True)
"""
        cells=[nb.v4.new_markdown_cell("# "+title+"\n\n"+description+"\n\nRun from the repository root after installing the project, or use Colab."),
               nb.v4.new_code_cell(setup),
               nb.v4.new_code_cell(code),
               nb.v4.new_markdown_cell("**Investigate:** Change the learning rate or initial condition. Explain the observed behavior and whether the comparison controls the computation budget.")]
        for index,cell in enumerate(cells): cell.id=f"lesson-{index}"
        notebook=nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
        nb.write(notebook,target/(filename+".ipynb"))


if __name__=="__main__":
    main()
