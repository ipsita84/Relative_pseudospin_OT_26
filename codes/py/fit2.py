import pickle, sympy as sp
from sympy import Rational as Rt
from pert import p
u=sp.Matrix([Rt(1,3),Rt(2,7),Rt(1,5)]); I3=sp.eye(3)
cs=sp.symbols('c1:7')
def basis(n):
    nu=n.dot(u); u2=u.dot(u)
    return [u2*I3, u*u.T, nu**2*I3, nu*(n*u.T+u*n.T), u2*n*n.T, nu**2*n*n.T]
for rel in (1,-1):
    data=pickle.load(open(datafile(f'data_{rel}.pkl'),'rb'))
    eqs=[]
    for n,d,z in data:
        B=basis(n); tot=sum((cs[k]*B[k] for k in range(6)),sp.zeros(3,3))
        for i in range(3):
            for j in range(i,3): eqs.append(sp.together(tot[i,j]-d[i,j]))
    sol=sp.solve(eqs,cs,dict=True)
    print('rel',rel,'solutions',len(sol))
    if sol:
        for k in range(6): print(' c%d ='%(k+1), sp.factor(sol[0][cs[k]]))
    print(' zeroth order n=z:', sp.simplify(data[0][2]))
from paths import datafile, FIGDIR
