import pickle, sympy as sp
from sympy import Rational as Rt
from pert import solve, eps, p
u=sp.Matrix([Rt(1,3),Rt(2,7),Rt(1,5)]); I3=sp.eye(3)
a1,a2=sp.symbols('a1 a2')
for rel in (1,-1):
    s=solve(tuple(u),tuple(rel*u),-sp.eye(3))
    d=s.applyfunc(lambda e: sp.simplify(sp.expand(e).coeff(eps,2)))
    tot=a1*u.dot(u)*I3+a2*u*u.T
    sol=sp.solve([sp.together(tot[i,j]-d[i,j]) for i in range(3) for j in range(i,3)],[a1,a2],dict=True)
    print('model a rel',rel,{k:sp.factor(v) for k,v in sol[0].items()})
cs={1:[-Rt(27,10),Rt(3,5),9*p*(2*p+1)/10,-27*p/(10*(p+1)),27*p*(p+2)/(10*(p+1)**2),-9*p**2*(2*p**2+5*p-4)/(10*(p+1)**2)],
   -1:[9*(p-1)*(2*p+3)/10,3*(2*p**2-9*p+2)/10,-9*p*(2*p+1)/10,-3*p*(p-1)*(2*p-5)/(10*(p+1)),-9*p*(p-1)*(p+2)*(2*p+3)/(10*(p+1)**2),3*p*(4*p+5)*(p**2+2)/(5*(p+1)**2)]}
for rel in (1,-1):
    c=cs[rel]
    print('rel',rel)
    print(' u||n: perp',sp.factor(c[0]+c[2]),' par',sp.factor(c[0]+c[1]+c[2]+2*c[3]+c[4]+c[5]))
    print(' u perp n: along u',sp.factor(c[0]+c[1]),' along n',sp.factor(c[0]+c[4]),' third',sp.factor(c[0]))
