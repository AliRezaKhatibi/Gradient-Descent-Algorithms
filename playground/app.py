"""Run with streamlit run playground/app.py."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import tempfile
from optimization_lab.suite import SUITE
from optimization_lab.expressions import objective, finite_gradient, finite_hessian
from optimization_lab.advisor import advise, hardware
from optimization_lab.research import sensitivity,repeated,export_report,resource_snapshot
from optimization_lab.functions import Function
from optimization_lab import minimize
from optimization_lab.core import METHODS
from optimization_lab.functions import FUNCTIONS

st.set_page_config(page_title="Optimization Lab",layout="wide")
st.title("Gradient Descent & Optimization Lab")
name=st.sidebar.selectbox("Objective",list(SUITE)+["custom"])
if name=="custom":
    formula=st.sidebar.text_input("f(x,y)","(x-1)**2+4*(y+1)**2")
    try:
        custom=objective(formula)
        f=Function(custom,lambda z:finite_gradient(custom,z),(-3,3))
    except (ValueError,SyntaxError) as e:
        st.error(str(e)); st.stop()
else:
    f=SUITE[name]
methods=st.sidebar.multiselect("Optimizers",list(METHODS),default=["gd","adam"])
lr=st.sidebar.number_input("Learning rate",min_value=.000001,max_value=1.,value=.005,format="%.6f")
steps=st.sidebar.slider("Updates",10,2000,300)
x0=[st.sidebar.number_input("Start x",-5.,5.,-1.2),st.sidebar.number_input("Start y",-5.,5.,1.)]
grid=np.linspace(*f.domain,80)
with np.errstate(all="ignore"):
    z=np.array([[f.fun(np.array([x,y])) for x in grid] for y in grid])
if not np.isfinite(f.fun(np.array(x0))):
    st.error("Initial objective is not finite."); st.stop()
st.subheader("Numerical diagnostics")
try:
    grad=f.grad(np.array(x0)); hess=finite_hessian(f.fun,x0)
    if np.isfinite(hess).all() and np.isfinite(grad).all():
        b1,b2,b3=st.columns(3)
        b1.metric("Gradient norm",f"{np.linalg.norm(grad):.4g}")
        b2.caption("Hessian (finite differences)"); b2.dataframe(hess)
        b3.json(advise(f.grad,x0,lambda x:hess),expanded=False)
except (ValueError,ArithmeticError): st.warning("Numerical diagnostics unavailable at this point.")
contour=go.Figure(go.Contour(x=grid,y=grid,z=z,colorscale="Greens"))
surface=go.Figure(go.Surface(x=grid,y=grid,z=z,colorscale="Greens",opacity=.75))
loss=go.Figure(); norm=go.Figure()
runs={}
resources=[]
for m in methods:
    r=minimize(f.fun,f.grad,x0,method=m,lr=lr,steps=steps,record_path=True)
    p=r.path
    runs[m]=p
    contour.add_trace(go.Scatter(x=p[:,0],y=p[:,1],mode="lines+markers",name=m))
    surface.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=r.losses,mode="lines",name=m))
    loss.add_trace(go.Scatter(y=r.losses,name=m)); norm.add_trace(go.Scatter(y=r.gradient_norms,name=m))
    st.write(m, r.status, "loss",r.losses[-1])
    resources.append(resource_snapshot())
left,right=st.columns(2)
left.plotly_chart(contour,use_container_width=True); right.plotly_chart(surface,use_container_width=True)
left.plotly_chart(loss.update_layout(title="Objective"),use_container_width=True)
right.plotly_chart(norm.update_layout(title="Gradient norm"),use_container_width=True)
if runs:
    animation=go.Figure()
    for name2,p in runs.items():
        animation.add_trace(go.Scatter(x=p[:1,0],y=p[:1,1],name=name2,mode="lines+markers"))
    indices=np.linspace(0,max(len(v) for v in runs.values())-1,25).astype(int)
    animation.frames=[go.Frame(data=[go.Scatter(x=p[:min(i+1,len(p)),0],y=p[:min(i+1,len(p)),1]) for p in runs.values()],name=str(i)) for i in indices]
    animation.update_layout(title="Animated convergence",updatemenus=[dict(type="buttons",buttons=[
        dict(label="Play",method="animate",args=[None,{"frame":{"duration":120,"redraw":True},"fromcurrent":True}])])])
    st.plotly_chart(animation,use_container_width=True)
    st.subheader("Resource snapshots after each optimizer")
    st.dataframe(resources)
    for key in ("rss_bytes","cpu_percent","gpu_allocated_bytes"):
        if any(r[key] is not None for r in resources):
            st.plotly_chart(go.Figure(go.Bar(x=list(runs),y=[r[key] for r in resources])).update_layout(title=key),use_container_width=True)
    if st.button("Measure hardware"):
        st.json(hardware())
    if st.button("Run learning-rate sensitivity"):
        rates=np.geomspace(max(lr/20,1e-6),min(lr*8,1.),12)
        fig=go.Figure()
        for m in methods:
            fig.add_trace(go.Scatter(x=rates,y=sensitivity(f.fun,f.grad,x0,m,rates,min(steps,150)),mode="lines+markers",name=m))
        st.plotly_chart(fig.update_xaxes(type="log").update_layout(title="Learning-rate sensitivity"),use_container_width=True)
    if st.button("Run repeated experiments and export"):
        rows=repeated(f.fun,f.grad,2,tuple(methods),(lr,),steps=min(steps,500))
        with tempfile.TemporaryDirectory() as directory:
            st.session_state["report_files"]={path.name:path.read_bytes() for path in export_report(rows,directory)}
    for filename,data in st.session_state.get("report_files",{}).items():
        st.download_button("Download "+filename,data,file_name=filename,key=filename)
