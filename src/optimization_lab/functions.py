"""Analytic objectives. Each entry provides an explicit gradient and a domain."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Function:
    fun: object
    grad: object
    domain: tuple
    minimum: float = 0.


def sphere(x):
    return np.sum(x*x)


def rosenbrock(x):
    return np.sum(100*(x[1:]-x[:-1]**2)**2+(1-x[:-1])**2)


def rosen_grad(x):
    g = np.zeros_like(x)
    g[:-1] += -400*x[:-1]*(x[1:]-x[:-1]**2)+2*(x[:-1]-1)
    g[1:] += 200*(x[1:]-x[:-1]**2)
    return g


def ackley(x):
    return -20*np.exp(-.2*np.sqrt(np.mean(x*x)))-np.exp(np.mean(np.cos(2*np.pi*x)))+20+np.e


def ackley_grad(x):
    r = np.sqrt(np.mean(x*x))
    first = 4*np.exp(-.2*r)*x/(x.size*r) if r else np.zeros_like(x)
    return first+2*np.pi*np.exp(np.mean(np.cos(2*np.pi*x)))*np.sin(2*np.pi*x)/x.size


def himmelblau(x):
    a,b = x
    return (a*a+b-11)**2+(a+b*b-7)**2


def himmel_grad(x):
    a,b = x
    p,q = a*a+b-11,a+b*b-7
    return np.array([4*a*p+2*q,2*p+4*b*q])


def beale(x):
    a,b=x
    return sum((target-a+a*b**i)**2 for i,target in enumerate((1.5,2.25,2.625),1))


def beale_grad(x):
    a,b=x
    p=q=0.
    for i,target in enumerate((1.5,2.25,2.625),1):
        r=target-a+a*b**i
        p+=2*r*(b**i-1)
        q+=2*r*a*i*b**(i-1)
    return np.array([p,q])


def booth(x):
    a,b=x
    return (a+2*b-7)**2+(2*a+b-5)**2


def booth_grad(x):
    a,b=x
    p,q=a+2*b-7,2*a+b-5
    return np.array([2*p+4*q,4*p+2*q])


def ellipsoid_weights(x):
    return np.geomspace(1,1000,x.size)


def zakharov(x):
    s=np.dot(np.arange(1,x.size+1)*.5,x)
    return sphere(x)+s*s+s**4


def zakharov_grad(x):
    w=np.arange(1,x.size+1)*.5
    s=np.dot(w,x)
    return 2*x+(2*s+4*s**3)*w


FUNCTIONS = {
    "sphere": Function(sphere, lambda x: 2*x, (-5,5)),
    "rosenbrock": Function(rosenbrock, rosen_grad, (-2,2)),
    "rastrigin": Function(lambda x: np.sum(x*x+10*(1-np.cos(2*np.pi*x))),
                          lambda x: 2*x+20*np.pi*np.sin(2*np.pi*x), (-5.12,5.12)),
    "ackley": Function(ackley, ackley_grad, (-5,5)),
    "himmelblau": Function(himmelblau, himmel_grad, (-5,5)),
    "beale": Function(beale, beale_grad, (-4.5,4.5)),
    "booth": Function(booth, booth_grad, (-10,10)),
    "ellipsoid": Function(lambda x: np.dot(ellipsoid_weights(x),x*x),
                          lambda x: 2*ellipsoid_weights(x)*x, (-3,3)),
    "zakharov": Function(zakharov, zakharov_grad, (-2,2)),
    "quartic": Function(lambda x: np.sum(x**4), lambda x: 4*x**3, (-3,3)),
    "saddle": Function(lambda x: x[0]**2-x[1]**2,
                       lambda x: np.array([2*x[0],-2*x[1]]), (-3,3), -np.inf),
}
