"""Generate advanced tutorials; runnable on local Jupyter, Colab and Kaggle."""
from pathlib import Path
import nbformat as nb

LESSONS=[
("16_adaptive_advanced","Advanced adaptive methods","AdaBelief accumulates residuals of first moments; Yogi changes second moments by a signed update.",
"from optimization_lab import minimize\nimport numpy as np\nf=lambda x:x@x; g=lambda x:2*x\nfor m in ('adabelief','yogi','radamw','adamod','rprop'):\n r=minimize(f,g,[1.,2.],method=m,lr=.03,steps=100); print(m,r.losses[-1]); assert r.losses[-1]<r.losses[0]"),
("17_layerwise","Layerwise trust ratios","LARS scales momentum by parameter/gradient norm; LAMB scales Adam-like updates.",
"from optimization_lab import minimize\nfor m in ('lars','lamb','normalized_gd'):\n r=minimize(lambda x:x@x,lambda x:2*x,[1.,2.],method=m,lr=.1,steps=100); print(m,r.losses[-1]); assert r.losses[-1]<5"),
("18_adafactor","Factored second moments","Adafactor estimates a matrix second moment using row and column statistics, reducing state storage.",
"import numpy as np\nfrom optimization_lab.advanced import MatrixOptimizer\no=MatrixOptimizer(np.ones((6,4)),'adafactor')\nfor _ in range(30): o.step(2*o.x)\nprint(o.row.shape,o.col.shape,o.x.mean()); assert np.linalg.norm(o.x)<np.sqrt(24)"),
("19_sophia","Curvature-aware clipped updates","The diagonal Sophia variant requires external nonnegative curvature; it is not an automatic Sophia-G estimator.",
"import numpy as np\nfrom optimization_lab.advanced import MatrixOptimizer\no=MatrixOptimizer(np.ones((3,4)),'sophia')\nfor _ in range(20): o.step(2*o.x,curvature=np.ones((3,4))*2)\nprint(o.x); assert np.linalg.norm(o.x)<np.sqrt(12)"),
("20_matrix_methods","Muon and Shampoo","Muon orthogonalizes momentum with Newton–Schulz; Shampoo accumulates row and column Gram matrices.",
"import numpy as np\nfrom optimization_lab.advanced import MatrixOptimizer\nfor m in ('muon','shampoo'):\n o=MatrixOptimizer(np.ones((4,3)),m,lr=.03)\n for _ in range(20): o.step(2*o.x)\n assert np.linalg.norm(o.x)<np.sqrt(12); print(m,np.linalg.norm(o.x))"),
("21_line_search","Armijo and Wolfe","Armijo checks sufficient decrease; strong Wolfe also controls directional derivative magnitude.",
"import numpy as np\nfrom optimization_lab.numerical import line_search\nx=np.array([1.,2.]); f=lambda x:x@x; g=lambda x:2*x\nfor m in ('armijo','wolfe','strong_wolfe'):\n a=line_search(f,g,x,-g(x),m); print(m,a); assert f(x-a*g(x))<f(x)"),
("22_trust_region","Trust region and conjugate gradients","Trust-region subproblems use local curvature; conjugate gradient is a first-order nonlinear solver here.",
"import numpy as np\nfrom optimization_lab.numerical import solve\nfor m in ('cg','trust_region','trust_exact','newton_cg'):\n r=solve(lambda x:x@x,[1.,2.],m,grad=lambda x:2*x,hess=lambda x:2*np.eye(2)); assert r.fun<1e-6; print(m,r.fun)"),
("23_global","Black-box global search","Compare seed-controlled PSO, differential evolution and CMA-ES using bounded search domains.",
"from optimization_lab.global_search import global_minimize\nfor m in ('pso','de','cmaes'):\n r=global_minimize(lambda x:sum((x-.2)**2),[(-2,2)]*2,m,iterations=30); print(m,r.loss); assert r.loss<.1"),
("24_pareto","Multiobjective optimization","Weighted scalarization generates candidates; dominance filtering keeps nondominated solutions.",
"from optimization_lab.global_search import multiobjective,pareto_mask\nx,v=multiobjective([lambda x:sum((x-1)**2),lambda x:sum((x+1)**2)],[(-2,2)]*2,[[1,0],[.5,.5],[0,1]])\nassert pareto_mask(v).all(); print(v)"),
("25_sparse","Sparse least squares","Sparse LSMR uses matrix-vector products without materializing a dense Hessian.",
"from applications.scientific import sparse_tomography\nl=sparse_tomography(); print(l); assert l[-1]<l[0]"),
("26_checkpoint","Exact checkpoint and resume","Atomic NPZ checkpoints preserve vector state and step count; no pickle is required.",
"from optimization_lab import Optimizer\nfrom optimization_lab.checkpoint import save_checkpoint,load_checkpoint\nimport tempfile, pathlib,numpy as np\na=Optimizer([1.,2.],backend='numpy'); a.step(2*a.x)\nwith tempfile.TemporaryDirectory() as d:\n p=pathlib.Path(d)/'model.npz'; save_checkpoint(a,p); b=load_checkpoint(p,backend='numpy')\n a.step(2*a.x); b.step(2*b.x); np.testing.assert_array_equal(a.x,b.x)"),
("27_advisor","Hardware advisor and empirical backend choice","The advisor uses local curvature and optional timing; recommendations are heuristics.",
"import numpy as np\nfrom optimization_lab.advisor import advise,benchmark_backend,hardware\nprint(hardware()); print(benchmark_backend('adam',1024)); print(advise(lambda x:2*x,[1.,2.],lambda x:2*np.eye(2)))"),
("28_research","Repeated experiments and reports","Use shared initial seeds, measure variability and export raw observations and summary.",
"from optimization_lab.research import tune,export_report\nimport tempfile\nr=tune(lambda x:x@x,lambda x:2*x,2,steps=50); print(r['best'])\nwith tempfile.TemporaryDirectory() as d:\n files=export_report(r['runs'],d); assert len(files)==3"),
("29_industry","Engineering, energy and sparse image reconstruction","These simple synthetic applications demonstrate constraints and inverse problems.",
"from applications.scientific import super_resolution,energy_dispatch,engineering_calibration,nonlinear_system,feature_selection\nfor f in (super_resolution,energy_dispatch,engineering_calibration,nonlinear_system,feature_selection):\n l=f(); print(f.__name__,l[[0,-1]]); assert l[-1]<l[0]"),
("30_gpu_transformer","Device-native tensor optimization and Transformer","Use CUDA when available, otherwise CPU. A toy sequence task demonstrates training only.",
"import importlib.util\nif importlib.util.find_spec('torch'):\n import torch\n from optimization_lab.device import minimize_tensor\n from applications.scientific import transformer_toy\n torch.set_num_threads(2)\n x,l=minimize_tensor(lambda x:(x*x).sum(),[1.,2.],steps=30); print(x.device,l[-1]); assert l[-1]<l[0]\n loss=transformer_toy(); assert loss[-1]<loss[0]\nelse:\n print('Optional: install the torch extra to execute this lesson.')"),
]

SETUP="""# Local: start Jupyter from repository root and install .[science].
import sys,os
if 'google.colab' in sys.modules or os.environ.get('KAGGLE_KERNEL_RUN_TYPE'):
    import subprocess
    root='/content/Gradient-Descent-Algorithms' if 'google.colab' in sys.modules else '/kaggle/working/Gradient-Descent-Algorithms'
    if not os.path.isdir(root):
        subprocess.run(['git','clone','https://github.com/AliRezaKhatibi/Gradient-Descent-Algorithms.git',root],check=True)
    os.chdir(root)
    sys.path.insert(0,root)
    subprocess.run([sys.executable,'-m','pip','install','-q','-e','.[science]'],check=True)
"""

def main():
    target=Path(__file__).resolve().parents[1]/"notebooks"
    for fname,title,description,code in LESSONS:
        cells=[nb.v4.new_markdown_cell(f"# {title}\n\n{description}\n\n**Prerequisites:** Python and vector calculus. Local, Colab or Kaggle (network for setup)."),
               nb.v4.new_code_cell(SETUP),nb.v4.new_code_cell(code),
               nb.v4.new_markdown_cell("**Experiment:** vary the initial point and hyperparameters; compare equal budgets and document which guarantees are local.")]
        for i,c in enumerate(cells): c.id=f"lesson-{i}"
        nb.write(nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}),target/(fname+".ipynb"))

if __name__=="__main__": main()
