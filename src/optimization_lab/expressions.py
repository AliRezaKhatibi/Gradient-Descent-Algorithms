"""Safe restricted mathematical expression parser (no eval or exec)."""
import ast
import math
import numpy as np

_FUN={"sin":np.sin,"cos":np.cos,"exp":np.exp,"log":np.log,"sqrt":np.sqrt,"abs":np.abs,"tanh":np.tanh}
_OPS={ast.Add:lambda a,b:a+b,ast.Sub:lambda a,b:a-b,ast.Mult:lambda a,b:a*b,
      ast.Div:lambda a,b:a/b,ast.Pow:lambda a,b:a**b}


def objective(expression):
    if len(expression)>300: raise ValueError("expression too long")
    tree=ast.parse(expression,mode="eval")
    if len(list(ast.walk(tree)))>100: raise ValueError("expression too complex")
    def compile_node(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float) and math.isfinite(node.value) and abs(node.value)<=1e8:
            return lambda variables:float(node.value)
        if isinstance(node,ast.Name) and node.id in {"x","y","pi","e"}:
            return lambda variables:variables[node.id]
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
            f=compile_node(node.operand)
            return lambda variables: -f(variables) if isinstance(node.op,ast.USub) else f(variables)
        if isinstance(node,ast.BinOp) and type(node.op) in _OPS:
            a,b=compile_node(node.left),compile_node(node.right); op=_OPS[type(node.op)]
            return lambda variables:op(a(variables),b(variables))
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in _FUN and len(node.args)==1 and not node.keywords:
            fn=_FUN[node.func.id]; arg=compile_node(node.args[0])
            return lambda variables:fn(arg(variables))
        raise ValueError("only x, y, constants, arithmetic and approved functions are allowed")
    fn=compile_node(tree.body)
    def f(z):
        x,y=np.asarray(z,dtype=float)
        return float(fn(dict(x=np.float64(x),y=np.float64(y),pi=np.pi,e=np.e)))
    return f


def finite_gradient(fun,x,h=1e-5):
    x=np.asarray(x,dtype=float)
    return np.array([(fun(x+h*d)-fun(x-h*d))/(2*h) for d in np.eye(x.size)])


def finite_hessian(fun,x,h=1e-4):
    x=np.asarray(x,dtype=float); eye=np.eye(x.size)
    matrix=np.array([(finite_gradient(fun,x+h*d,h)-finite_gradient(fun,x-h*d,h))/(2*h) for d in eye])
    return (matrix+matrix.T)/2
