"""Extended, seeded benchmark suite: distinct families and transformed instances."""
import numpy as np
from .functions import FUNCTIONS, Function


def matyas(x):
    a,b=x
    return .26*(a*a+b*b)-.48*a*b
def matyas_g(x):
    a,b=x
    return np.array([.52*a-.48*b,.52*b-.48*a])
def camel(x):
    a,b=x
    return 2*a*a-1.05*a**4+a**6/6+a*b+b*b
def camel_g(x):
    a,b=x
    return np.array([4*a-4.2*a**3+a**5+b,a+2*b])
def mccormick(x):
    a,b=x
    return np.sin(a+b)+(a-b)**2-1.5*a+2.5*b+1
def mccormick_g(x):
    a,b=x
    c=np.cos(a+b)
    return np.array([c+2*(a-b)-1.5,c-2*(a-b)+2.5])
def griewank(x):
    w=np.sqrt(np.arange(1,x.size+1)); c=np.cos(x/w)
    return np.sum(x*x)/4000-np.prod(c)+1
def griewank_g(x):
    w=np.sqrt(np.arange(1,x.size+1)); c=np.cos(x/w)
    return x/2000+np.sin(x/w)/w*np.array([np.prod(np.delete(c,i)) for i in range(x.size)])
def dixon(x):
    return (x[0]-1)**2+np.sum(np.arange(2,x.size+1)*(2*x[1:]**2-x[:-1])**2)
def dixon_g(x):
    g=np.zeros_like(x); g[0]=2*(x[0]-1)
    a=np.arange(2,x.size+1)*(2*x[1:]**2-x[:-1])
    g[:-1]-=2*a; g[1:]+=8*x[1:]*a
    return g
def easom(x):
    a,b=x
    return -np.cos(a)*np.cos(b)*np.exp(-((a-np.pi)**2+(b-np.pi)**2))
def easom_g(x):
    a,b=x; e=np.exp(-((a-np.pi)**2+(b-np.pi)**2))
    return e*np.array([np.cos(b)*(np.sin(a)+2*(a-np.pi)*np.cos(a)),
                       np.cos(a)*(np.sin(b)+2*(b-np.pi)*np.cos(b))])
def dropwave(x):
    r=np.linalg.norm(x)
    return -(1+np.cos(12*r))/(.5*r*r+2)
def dropwave_g(x):
    r=np.linalg.norm(x); den=.5*r*r+2
    return (12*np.sin(12*r)/r/den+(1+np.cos(12*r))/den**2)*x if r else np.zeros_like(x)


FAMILIES={**FUNCTIONS,
 "matyas":Function(matyas,matyas_g,(-10,10)),
 "three_hump_camel":Function(camel,camel_g,(-5,5)),
 "mccormick":Function(mccormick,mccormick_g,(-1.5,4),-1.9133),
 "griewank":Function(griewank,griewank_g,(-8,8)),
 "dixon_price":Function(dixon,dixon_g,(-2,2)),
 "easom":Function(easom,easom_g,(-5,5),-1.),
 "dropwave":Function(dropwave,dropwave_g,(-5,5),-1.),
 "styblinski_tang":Function(lambda x:.5*np.sum(x**4-16*x*x+5*x),lambda x:2*x**3-16*x+2.5,(-5,5),-78.332),
 "log_cosh":Function(lambda x:np.sum(np.logaddexp(x,-x)-np.log(2)),np.tanh,(-5,5)),
 "double_well":Function(lambda x:np.sum((x*x-1)**2),lambda x:4*x*(x*x-1),(-3,3)),
 "sextic":Function(lambda x:np.sum(x**6+x*x),lambda x:6*x**5+2*x,(-3,3)),
}


def transform(f,angle,shift,scale):
    q=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    a=q@np.diag(scale)
    shift=np.asarray(shift)
    return Function(lambda x:f.fun(a@(x-shift)),lambda x:a.T@f.grad(a@(x-shift)),
                    (-5,5),f.minimum)


SUITE=dict(FAMILIES)
for name,f in FAMILIES.items():
    if name=="saddle": continue
    SUITE[name+"_rotated"]=transform(f,.53,[0.,0.],[1.,1.])
    SUITE[name+"_shifted"]=transform(f,0,[.7,-.4],[1.,1.])
    SUITE[name+"_scaled"]=transform(f,.24,[.2,.1],[.5,2.])
