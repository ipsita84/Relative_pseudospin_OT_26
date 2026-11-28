import sys, pickle, sympy as sp
from sympy import Rational as Rt
from pert import solve, eps, p
rel=int(sys.argv[1])   # u_- = rel * u_+
ns=[(0,0,1),(1,0,0),(Rt(3,5),0,Rt(4,5)),(Rt(2,3),Rt(1,3),Rt(2,3))]
u=sp.Matrix([Rt(1,3),Rt(2,7),Rt(1,5)])
data=[]
for n in ns:
    nv=sp.Matrix(n); Xi=sp.eye(3)-2*nv*nv.T
    s=solve(tuple(u),tuple(rel*u),Xi)
    d=s.applyfunc(lambda e: sp.simplify(sp.expand(e).coeff(eps,2)))
    z=s.applyfunc(lambda e: sp.simplify(sp.expand(e).coeff(eps,0)))
    data.append((nv,d,z)); print('done',n,flush=True)
pickle.dump(data,open(datafile(f'data_{rel}.pkl'),'wb'))
from paths import datafile, FIGDIR
