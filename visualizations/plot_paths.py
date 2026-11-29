"""Generate a real optimizer path chart using the same objective for each run."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from examples.compare import compare
from optimization_lab.functions import FUNCTIONS


def plot(output="assets/paths.png"):
    f=FUNCTIONS["rosenbrock"]
    runs=compare()
    x=np.linspace(-1.5,1.5,200); y=np.linspace(-.5,1.8,200)
    X,Y=np.meshgrid(x,y); Z=100*(Y-X**2)**2+(1-X)**2
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained",facecolor="#f7f3e6")
    ax[0].contour(X,Y,Z,levels=np.geomspace(.01,1000,20),norm=LogNorm(),cmap="YlGn")
    colors=["#16735b","#b58b3b","#663b85","#245d8b"]
    for (name,r),c in zip(runs.items(),colors):
        ax[0].plot(*r.path.T,label=name,color=c)
        ax[1].semilogy(np.maximum(r.losses,1e-12),label=name,color=c)
    for a in ax:
        a.legend(); a.grid(alpha=.15)
    ax[0].set(title="Rosenbrock • optimization tracks",xlabel="x",ylabel="y")
    ax[1].set(title="Objective value",xlabel="Update",ylabel="Loss")
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=100); plt.close(fig)


def animate(output="assets/trajectory.gif"):
    from matplotlib.animation import FuncAnimation, PillowWriter
    runs=compare(steps=240)
    x=np.linspace(-1.5,1.5,100); y=np.linspace(-.5,1.8,100)
    X,Y=np.meshgrid(x,y); Z=100*(Y-X**2)**2+(1-X)**2
    fig,ax=plt.subplots(figsize=(5,3.5),facecolor="#f7f3e6")
    ax.contour(X,Y,Z,levels=np.geomspace(.01,1000,13),norm=LogNorm(),cmap="YlGn")
    lines={m:ax.plot([],[],label=m,lw=2)[0] for m in runs}
    ax.legend(loc="upper left",fontsize=7); ax.set(xlim=(-1.5,1.5),ylim=(-.5,1.8))
    def frame(i):
        for m,r in runs.items(): lines[m].set_data(*r.path[:i+1].T)
        ax.set_title(f"Optimizer paths · step {i}",fontsize=10)
    FuncAnimation(fig,frame,frames=range(0,241,12)).save(output,writer=PillowWriter(fps=6),dpi=70)
    plt.close(fig)


if __name__=="__main__":
    plot()
    animate()
