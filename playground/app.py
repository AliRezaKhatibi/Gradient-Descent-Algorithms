"""Run with streamlit run playground/app.py."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from optimization_lab import minimize
from optimization_lab.core import METHODS
from optimization_lab.functions import FUNCTIONS

st.set_page_config(page_title="Optimization Lab",layout="wide")
st.title("Gradient Descent & Optimization Lab")
name=st.sidebar.selectbox("Objective",list(FUNCTIONS))
methods=st.sidebar.multiselect("Optimizers",list(METHODS),default=["gd","adam"])
lr=st.sidebar.number_input("Learning rate",min_value=.000001,max_value=1.,value=.005,format="%.6f")
steps=st.sidebar.slider("Updates",10,2000,300)
x0=[st.sidebar.number_input("Start x",-5.,5.,-1.2),st.sidebar.number_input("Start y",-5.,5.,1.)]
f=FUNCTIONS[name]
grid=np.linspace(*f.domain,80)
z=np.array([[f.fun(np.array([x,y])) for x in grid] for y in grid])
contour=go.Figure(go.Contour(x=grid,y=grid,z=z,colorscale="Greens"))
surface=go.Figure(go.Surface(x=grid,y=grid,z=z,colorscale="Greens",opacity=.75))
loss=go.Figure(); norm=go.Figure()
for m in methods:
    r=minimize(f.fun,f.grad,x0,method=m,lr=lr,steps=steps,record_path=True)
    p=r.path
    contour.add_trace(go.Scatter(x=p[:,0],y=p[:,1],mode="lines+markers",name=m))
    surface.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=r.losses,mode="lines",name=m))
    loss.add_trace(go.Scatter(y=r.losses,name=m)); norm.add_trace(go.Scatter(y=r.gradient_norms,name=m))
    st.write(m, r.status, "loss",r.losses[-1])
left,right=st.columns(2)
left.plotly_chart(contour,use_container_width=True); right.plotly_chart(surface,use_container_width=True)
left.plotly_chart(loss.update_layout(title="Objective"),use_container_width=True)
right.plotly_chart(norm.update_layout(title="Gradient norm"),use_container_width=True)
